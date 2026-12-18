#!/usr/bin/env python3
"""Fail only on advisories a change newly introduces (UD #16905, Fix 1a).

Live ``npm audit`` is non-deterministic (outages UD#11594, UD#16130), so this gate
audits the base and head lockfiles in one run, keys findings by ``(advisory ID,
package)`` and fails only on findings new at head at or above ``--fail-on``.

Run as ``python3 -m scripts.ci.advisory_delta --ecosystem npm --base-sha <sha>``.
Exit 0 pass or skipped, 1 new blocking finding, 2 contract violation.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from scripts.ci.check_pip_audit_waivers import (
    Waiver,
    find_expired_waivers,
    load_waivers,
)

SEVERITIES: tuple[str, ...] = ("info", "low", "moderate", "high", "critical")
DEFAULT_WAIVER_FILE = Path("scripts/config/npm_advisory_waivers.json")
AUDIT_TIMEOUT_S = 300
AUDIT_MAX_RETRIES = 2
AUDIT_RETRY_DELAY_S = 5.0
_TRANSIENT_RE = re.compile(
    r"ETIMEDOUT|ECONNRESET|EAI_AGAIN|ENOTFOUND|ECONNREFUSED|"
    r"\b5\d\d\b|network",
    re.IGNORECASE,
)
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")

Finding = tuple[str, str]  # (advisory id, package)


class AdvisoryDeltaError(ValueError):
    """An input broke the gate's contract; the gate must fail closed."""


def _rank(severity: str) -> int:
    return SEVERITIES.index(severity)


def _advisory_id(via: dict[str, Any]) -> str:
    """Return the GHSA slug from the advisory URL, else the numeric source."""
    url = str(via.get("url") or "")
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    if slug.upper().startswith("GHSA-"):
        return slug
    if via.get("source") not in (None, ""):
        return str(via["source"])
    raise AdvisoryDeltaError(f"advisory without id or url: {via!r}")


def parse_audit_report(raw: object) -> dict[Finding, str]:
    """Map ``(advisory id, package)`` to its highest severity in one report.

    Postconditions: string ``via`` entries point at another package's own entry
    and are skipped. A non-audit report, an ``error`` payload or an unknown
    severity raises instead of passing as "no findings".
    """
    if not isinstance(raw, dict):
        raise AdvisoryDeltaError("audit report must be a JSON object")
    if "error" in raw:
        raise AdvisoryDeltaError(f"npm audit reported an error: {raw['error']!r}")
    vulnerabilities = raw.get("vulnerabilities")
    if not isinstance(vulnerabilities, dict):
        raise AdvisoryDeltaError("audit report has no 'vulnerabilities' object")

    findings: dict[Finding, str] = {}
    for name, entry in vulnerabilities.items():
        if not isinstance(entry, dict):
            raise AdvisoryDeltaError(f"vulnerability entry for {name!r} is invalid")
        for via in entry.get("via") or []:
            if not isinstance(via, dict):
                continue
            severity = str(via.get("severity", "")).lower()
            if severity not in SEVERITIES:
                raise AdvisoryDeltaError(f"unknown severity {severity!r} for {name!r}")
            key = (_advisory_id(via), str(via.get("name") or name))
            known = findings.get(key)
            if known is None or _rank(severity) > _rank(known):
                findings[key] = severity
    return findings


def new_findings(
    base: dict[Finding, str], head: dict[Finding, str]
) -> dict[Finding, str]:
    """Return the findings present at head and absent at base."""
    return {key: sev for key, sev in head.items() if key not in base}


def blocking_findings(
    introduced: dict[Finding, str],
    threshold: str,
    waivers: Sequence[Waiver],
    today: date | None = None,
) -> list[tuple[str, str, str]]:
    """Return sorted ``(id, package, severity)`` rows that must fail the gate.

    A waiver covers one ``(package, advisory id)`` pair until its expiry date.
    """
    if threshold not in SEVERITIES:
        raise AdvisoryDeltaError(f"unknown --fail-on severity {threshold!r}")
    expired = set(find_expired_waivers(list(waivers), today))
    waived = {(w.package.lower(), w.vuln) for w in waivers if w not in expired}
    return sorted(
        (advisory, package, severity)
        for (advisory, package), severity in introduced.items()
        if _rank(severity) >= _rank(threshold)
        and (package.lower(), advisory) not in waived
    )


def _git_show(repo: Path, rev: str, path: str) -> str | None:
    """Return ``path`` at ``rev``, or None when it does not exist there."""
    result = subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def _audit_with_retries(root: Path) -> subprocess.CompletedProcess[str]:
    """Run ``npm audit``; retry transient registry errors, fail closed on timeout."""
    cmd = ["npm", "audit", "--package-lock-only", "--json"]
    for attempt in range(AUDIT_MAX_RETRIES + 1):
        try:
            # Exit status 1 only means "vulnerabilities found"; JSON is the result.
            result = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, check=False,
                timeout=AUDIT_TIMEOUT_S,
            )  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            msg = f"npm audit timed out after {AUDIT_TIMEOUT_S}s"
            raise AdvisoryDeltaError(msg) from exc
        transient = not result.stdout.strip() and _TRANSIENT_RE.search(result.stderr)
        if not transient or attempt == AUDIT_MAX_RETRIES:
            break
        time.sleep(AUDIT_RETRY_DELAY_S * (attempt + 1))
    return result


def _run_npm_audit(package_json: str, lockfile: str) -> dict[Finding, str]:
    """Audit one manifest/lockfile pair in a scratch directory (lock-only)."""
    with tempfile.TemporaryDirectory(prefix="advisory-delta-") as scratch:
        root = Path(scratch)
        (root / "package.json").write_text(package_json, encoding="utf-8")
        (root / "package-lock.json").write_text(lockfile, encoding="utf-8")
        result = _audit_with_retries(root)
    if not result.stdout.strip():
        raise AdvisoryDeltaError(
            f"npm audit produced no JSON (exit {result.returncode}): "
            f"{result.stderr.strip()[-300:]}"
        )
    try:
        return parse_audit_report(json.loads(result.stdout))
    except json.JSONDecodeError as exc:
        raise AdvisoryDeltaError(f"npm audit output is not JSON: {exc}") from exc


def _load_report(path: Path) -> dict[Finding, str]:
    try:
        return parse_audit_report(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvisoryDeltaError(f"cannot read audit report {path}: {exc}") from exc


def _load_waivers(path: Path) -> list[Waiver]:
    if not path.exists():
        return []
    try:
        return load_waivers(path)
    except (OSError, ValueError) as exc:
        raise AdvisoryDeltaError(f"invalid waiver file {path}: {exc}") from exc


def _collect(
    args: argparse.Namespace, repo: Path
) -> tuple[dict[Finding, str], dict[Finding, str]] | None:
    """Return ``(base, head)`` findings, or None when the lockfile is unchanged."""
    if args.base_audit and args.head_audit:
        return _load_report(args.base_audit), _load_report(args.head_audit)
    ui = args.ui_dir.as_posix()
    head_lock = (repo / ui / "package-lock.json").read_text(encoding="utf-8")
    head_manifest = (repo / ui / "package.json").read_text(encoding="utf-8")
    base_lock = _git_show(repo, args.base_sha, f"{ui}/package-lock.json")
    if base_lock == head_lock:
        return None
    base_manifest = _git_show(repo, args.base_sha, f"{ui}/package.json")
    if base_lock is None or base_manifest is None:
        base: dict[Finding, str] = {}  # nothing existed to audit at base
    else:
        base = _run_npm_audit(base_manifest, base_lock)
    return base, _run_npm_audit(head_manifest, head_lock)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--ecosystem", required=True, choices=["npm"])
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--fail-on", default="high", choices=SEVERITIES)
    parser.add_argument("--ui-dir", type=Path, default=Path("ui"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--waiver-file", type=Path, default=None)
    parser.add_argument("--base-audit", type=Path, help="offline audit JSON (tests)")
    parser.add_argument("--head-audit", type=Path, help="offline audit JSON (tests)")
    return parser.parse_args(argv)


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate; see the module docstring for the exit-code contract."""
    args = _parse_args(argv)
    try:
        if not _SHA_RE.fullmatch(args.base_sha.lower()):
            raise AdvisoryDeltaError(f"--base-sha is not a git SHA: {args.base_sha!r}")
        repo = args.repo_root.resolve()
        waiver_file = args.waiver_file or repo / DEFAULT_WAIVER_FILE
        waivers = _load_waivers(waiver_file)
        collected = _collect(args, repo)
        if collected is None:
            _emit("advisory-delta: lockfile unchanged since base; nothing to audit")
            return 0
        base, head = collected
        introduced = new_findings(base, head)
        for waiver in find_expired_waivers(waivers):
            _emit(f"::warning::expired advisory waiver ignored: {waiver.vuln}")
        blocked = blocking_findings(introduced, args.fail_on, waivers)
    except AdvisoryDeltaError as exc:
        _emit(f"::error::advisory-delta contract violation: {exc}")
        return 2
    _emit(
        f"advisory-delta: base={len(base)} head={len(head)} "
        f"new={len(introduced)} blocking(>={args.fail_on})={len(blocked)}"
    )
    for advisory, package, severity in blocked:
        _emit(f"::error::new {severity} advisory {advisory} in {package}")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
