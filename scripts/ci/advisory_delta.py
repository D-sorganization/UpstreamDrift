#!/usr/bin/env python3
"""Fail only on advisories a change newly introduces (UD #16905, Fix 1a).

Live ``npm audit`` is non-deterministic (outages UD#11594, UD#16130), so this gate
audits the base and head lockfiles in one run, keys findings by ``(advisory ID,
package)`` and fails only on findings new at head at or above ``--fail-on`` — a
finding that escalates across ``--fail-on`` between base and head counts as new.

Both sides are read from the commits the event names — ``--base-sha`` and
``--head-sha`` resolved through ``git rev-parse``, never from the working tree.
A not-applicable verdict is emitted only when git *proves* it: an absent
``package.json``/``package-lock.json`` pair, or equal blob ids on both sides. An
unresolvable revision, a failed ``git`` read or half a pair is a contract
violation, never an empty base audit.

Run as ``python3 -m scripts.ci.advisory_delta --ecosystem npm --base-sha <sha>``.
Exit 0 pass or not applicable, 1 new blocking finding, 2 contract violation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NoReturn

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
GIT_TIMEOUT_S = 60
AUDIT_REPORT_VERSION = 2
ABSENT_DIGEST = "absent"
# A real ``npm audit`` report for this workspace carries tens of via nodes; an
# unbounded walk lets a corrupt or hostile document exhaust the runner.
MAX_VIA_NODES = 10_000
PROVENANCE_KEYS = frozenset({"commit", "lockfile_sha256"})
_TRANSIENT_RE = re.compile(
    r"ETIMEDOUT|ECONNRESET|EAI_AGAIN|ENOTFOUND|ECONNREFUSED|"
    r"\b5\d\d\b|network",
    re.IGNORECASE,
)
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_REV_RE = re.compile(r"^(?:[0-9a-fA-F]{7,40}|[A-Za-z0-9._/][A-Za-z0-9._/-]*)$")

Finding = tuple[str, str]  # (advisory id, package)


class AdvisoryDeltaError(ValueError):
    """An input broke the gate's contract; the gate must fail closed."""


@dataclass(frozen=True)
class Blob:
    """One file read out of a commit; ``sha`` is the git blob id."""

    sha: str
    data: bytes

    @property
    def text(self) -> str:
        """Decode the blob as UTF-8, failing closed on invalid bytes."""
        try:
            return self.data.decode(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise AdvisoryDeltaError(f"blob {self.sha} is not UTF-8: {exc}") from exc

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the blob's raw bytes."""
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Pair:
    """The ``package.json``/``package-lock.json`` pair at one commit."""

    manifest: Blob
    lock: Blob

    @property
    def identity(self) -> tuple[str, str]:
        """Blob ids of the pair: equal ids prove byte-identical content."""
        return (self.manifest.sha, self.lock.sha)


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


def _entry_findings(name: str, entry: object, findings: dict[Finding, str]) -> None:
    """Merge one ``vulnerabilities`` entry into ``findings`` in place."""
    if not isinstance(entry, dict):
        raise AdvisoryDeltaError(f"vulnerability entry for {name!r} is invalid")
    vias = entry.get("via")
    if not isinstance(vias, list):
        raise AdvisoryDeltaError(f"vulnerability entry for {name!r} has no 'via' list")
    for via in vias:
        if not isinstance(via, dict):
            continue
        severity = str(via.get("severity", "")).lower()
        if severity not in SEVERITIES:
            raise AdvisoryDeltaError(f"unknown severity {severity!r} for {name!r}")
        key = (_advisory_id(via), str(via.get("name") or name))
        known = findings.get(key)
        if known is None or _rank(severity) > _rank(known):
            findings[key] = severity


def _check_report_header(raw: object) -> dict[str, Any]:
    """Reject an empty, errored or versioned-unknown audit document."""
    if not isinstance(raw, dict):
        raise AdvisoryDeltaError("audit report must be a JSON object")
    if not raw:
        raise AdvisoryDeltaError("audit report is empty")
    if "error" in raw:
        raise AdvisoryDeltaError(f"npm audit reported an error: {raw['error']!r}")
    version = raw.get("auditReportVersion")
    if version is not None and version != AUDIT_REPORT_VERSION:
        raise AdvisoryDeltaError(f"unknown auditReportVersion {version!r}")
    vulnerabilities = raw.get("vulnerabilities")
    if not isinstance(vulnerabilities, dict):
        raise AdvisoryDeltaError("audit report has no 'vulnerabilities' object")
    return vulnerabilities


def _via_node_count(vulnerabilities: dict[str, Any]) -> int:
    """Count the ``via`` nodes a report asks the gate to walk."""
    return sum(
        len(entry["via"])
        for entry in vulnerabilities.values()
        if isinstance(entry, dict) and isinstance(entry.get("via"), list)
    )


def parse_audit_report(raw: object) -> dict[Finding, str]:
    """Map ``(advisory id, package)`` to its highest severity in one report.

    Postconditions: string ``via`` entries point at another package's own entry
    and are skipped. An empty document, a non-audit report, an ``error`` payload,
    an unknown report version, a ``via`` that is not a list, an unknown severity,
    a graph beyond ``MAX_VIA_NODES``, or entries that yield no resolvable advisory
    raise instead of passing as "no findings".
    """
    vulnerabilities = _check_report_header(raw)
    nodes = _via_node_count(vulnerabilities)
    if nodes > MAX_VIA_NODES:
        raise AdvisoryDeltaError(
            f"audit graph node limit exceeded: {nodes} via nodes over {MAX_VIA_NODES}"
        )
    findings: dict[Finding, str] = {}
    for name, entry in vulnerabilities.items():
        _entry_findings(str(name), entry, findings)
    if vulnerabilities and not findings:
        raise AdvisoryDeltaError(
            "audit report lists vulnerabilities but no resolvable advisory"
        )
    return findings


def _reject_non_finite(token: str) -> NoReturn:
    """Refuse ``NaN``/``Infinity``/``-Infinity``, which ``json`` parses as data.

    Left alone they become advisory ids such as ``"nan"``, so a corrupt document
    reads as a finding instead of the contract violation it is.
    """
    msg = f"non-finite JSON token {token!r}"
    raise AdvisoryDeltaError(msg)


def _json_object(text: str, label: str) -> dict[str, Any]:
    try:
        raw = json.loads(text, parse_constant=_reject_non_finite)
    except json.JSONDecodeError as exc:
        raise AdvisoryDeltaError(f"{label} is not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise AdvisoryDeltaError(f"{label} must be a JSON object")
    return raw


def parse_audit_text(text: str) -> dict[Finding, str]:
    """Parse one ``npm audit --json`` document; empty output is not a pass."""
    if not text.strip():
        raise AdvisoryDeltaError("audit report is empty")
    return parse_audit_report(_json_object(text, "audit report"))


def new_findings(
    base: dict[Finding, str], head: dict[Finding, str]
) -> dict[Finding, str]:
    """Return the findings head introduces, absent at base or escalated at head.

    A ``(advisory, package)`` pair already present at base whose severity rank
    rises at head is newly blocking, so it counts as introduced. Keying on
    presence alone let a moderate-to-critical rescoring of an existing advisory
    pass the gate without ever being compared with ``--fail-on``.
    """
    return {
        key: severity
        for key, severity in head.items()
        if key not in base or _rank(severity) > _rank(base[key])
    }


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


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Run one read-only git command; an unexecutable git fails the gate."""
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdvisoryDeltaError(f"cannot run git {' '.join(args[:2])}: {exc}") from exc


def _text(payload: bytes) -> str:
    return payload.decode(encoding="utf-8", errors="replace")


def _diagnostic(result: subprocess.CompletedProcess[bytes]) -> str:
    """Return the last stderr line of a failed git command, or a placeholder."""
    lines = _text(result.stderr).strip().splitlines()
    return lines[-1] if lines else "no diagnostic"


def _qualify_commit(repo: Path, rev: str, label: str) -> str:
    """Resolve an event-bound revision to the full commit id it names.

    Preconditions: ``rev`` is a single git revision token, never an option.
    Postconditions: the return value is a 40-hex id of a commit in ``repo``.
    """
    if not rev or rev != rev.strip() or not _REV_RE.fullmatch(rev):
        raise AdvisoryDeltaError(f"{label} is not a git revision: {rev!r}")
    result = _git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    resolved = _text(result.stdout).strip()
    if result.returncode != 0 or not _COMMIT_RE.fullmatch(resolved):
        raise AdvisoryDeltaError(
            f"{label} {rev!r} does not resolve to a commit in {repo}"
        )
    return resolved


def _blob_at(repo: Path, rev: str, path: str) -> Blob | None:
    """Return ``path`` as a blob at ``rev``, or None when git proves it absent.

    ``ls-tree`` on an already-resolved commit succeeding with no entry is proof
    of absence; a failed listing, an ambiguous pathspec or a non-blob entry is a
    contract violation rather than a silent "not there".
    """
    listing = _git(repo, "ls-tree", "-z", "--full-tree", rev, "--", path)
    if listing.returncode != 0:
        raise AdvisoryDeltaError(
            f"cannot list {path!r} at {rev}: {_diagnostic(listing)}"
        )
    entries = [entry for entry in _text(listing.stdout).split("\0") if entry]
    if not entries:
        return None
    if len(entries) > 1:
        raise AdvisoryDeltaError(
            f"{path!r} at {rev} is ambiguous: {len(entries)} entries"
        )
    meta, _, found = entries[0].partition("\t")
    fields = meta.split()
    if len(fields) != 3 or found != path:
        raise AdvisoryDeltaError(f"{path!r} at {rev} resolved to {entries[0]!r}")
    _mode, kind, sha = fields
    if kind != "blob":
        raise AdvisoryDeltaError(f"{path!r} at {rev} is a {kind}, not a file")
    payload = _git(repo, "cat-file", "blob", sha)
    if payload.returncode != 0:
        raise AdvisoryDeltaError(f"cannot read blob {sha}: {_diagnostic(payload)}")
    return Blob(sha=sha, data=payload.stdout)


def _read_pair(repo: Path, rev: str, ui: str) -> Pair | None:
    """Return the qualified manifest/lockfile pair at ``rev``, or None.

    Both files must be present and usable, or neither: half a pair is a contract
    violation, because which side to audit would be a guess.
    """
    manifest = _blob_at(repo, rev, f"{ui}/package.json")
    lock = _blob_at(repo, rev, f"{ui}/package-lock.json")
    if manifest is None and lock is None:
        return None
    if manifest is None or lock is None:
        missing = "package-lock.json" if manifest is not None else "package.json"
        raise AdvisoryDeltaError(
            f"{ui}/ pair at {rev} is half present: {missing} absent"
        )
    _json_object(manifest.text, f"{ui}/package.json at {rev}")
    lock_doc = _json_object(lock.text, f"{ui}/package-lock.json at {rev}")
    version = lock_doc.get("lockfileVersion")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise AdvisoryDeltaError(
            f"{ui}/package-lock.json at {rev} has no usable lockfileVersion"
        )
    return Pair(manifest=manifest, lock=lock)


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
        except OSError as exc:
            raise AdvisoryDeltaError(f"cannot run npm audit: {exc}") from exc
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
    return parse_audit_text(result.stdout)


def _provenance(
    envelope: dict[str, Any], side: str, rev: str, pair: Pair | None
) -> None:
    """Require provenance that binds this report to ``rev`` and its lockfile."""
    provenance = envelope.get("provenance")
    if not isinstance(provenance, dict):
        raise AdvisoryDeltaError(f"{side} audit report carries no provenance object")
    unknown = sorted(set(envelope) - {"provenance", "report"})
    if unknown:
        raise AdvisoryDeltaError(f"{side} audit report has unknown keys: {unknown}")
    extra = sorted(set(provenance) - PROVENANCE_KEYS)
    if extra:
        raise AdvisoryDeltaError(f"{side} provenance has unknown keys: {extra}")
    if provenance.get("commit") != rev:
        raise AdvisoryDeltaError(
            f"{side} audit report is bound to commit "
            f"{provenance.get('commit')!r}, not {rev}"
        )
    expected = ABSENT_DIGEST if pair is None else pair.lock.digest
    if provenance.get("lockfile_sha256") != expected:
        raise AdvisoryDeltaError(
            f"{side} provenance lockfile_sha256 "
            f"{provenance.get('lockfile_sha256')!r} does not match {expected}"
        )


def _load_precomputed(
    path: Path, side: str, rev: str, pair: Pair | None
) -> dict[Finding, str]:
    """Load one precomputed report whose provenance is bound to ``rev``.

    The envelope is ``{"provenance": {"commit", "lockfile_sha256"}, "report"}``;
    the digest is the lockfile blob read out of ``rev``, so a report computed for
    another commit or another lockfile cannot be replayed through this gate.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdvisoryDeltaError(
            f"cannot read {side} audit report {path}: {exc}"
        ) from exc
    envelope = _json_object(text, f"{side} audit report")
    _provenance(envelope, side, rev, pair)
    report = envelope.get("report")
    findings = (
        parse_audit_text(report)
        if isinstance(report, str)
        else parse_audit_report(report)
    )
    if pair is None and findings:
        raise AdvisoryDeltaError(
            f"{side} audit report claims findings for an absent lockfile"
        )
    return findings


def _load_waivers(path: Path) -> list[Waiver]:
    if not path.exists():
        return []
    try:
        return load_waivers(path)
    except (OSError, ValueError) as exc:
        raise AdvisoryDeltaError(f"invalid waiver file {path}: {exc}") from exc


def _not_applicable(reason: str) -> None:
    _emit(f"advisory-delta: not applicable: {reason}")


def _collect(
    args: argparse.Namespace,
    repo: Path,
    ui: str,
    base_rev: str,
    head_rev: str,
) -> tuple[dict[Finding, str], dict[Finding, str]] | None:
    """Return ``(base, head)`` findings, or None for a proven not-applicable run."""
    base12, head12 = base_rev[:12], head_rev[:12]
    base_pair = _read_pair(repo, base_rev, ui)
    head_pair = _read_pair(repo, head_rev, ui)
    if head_pair is None:
        _not_applicable(
            f"{ui}/package.json and {ui}/package-lock.json are both absent "
            f"at head {head12}"
        )
        return None
    if base_pair is not None and base_pair.identity == head_pair.identity:
        _not_applicable(
            f"{ui}/package.json and {ui}/package-lock.json are byte-identical "
            f"at base {base12} and head {head12}"
        )
        return None
    if args.base_audit is not None or args.head_audit is not None:
        base = _load_precomputed(args.base_audit, "base", base_rev, base_pair)
        head = _load_precomputed(args.head_audit, "head", head_rev, head_pair)
        _emit(f"advisory-delta: report source=precomputed base={base12} head={head12}")
        return base, head
    if base_pair is None:
        _emit(
            f"advisory-delta: {ui} pair absent at base {base12} (proven by git); "
            "every head advisory counts as new"
        )
        return {}, _run_npm_audit(head_pair.manifest.text, head_pair.lock.text)
    return (
        _run_npm_audit(base_pair.manifest.text, base_pair.lock.text),
        _run_npm_audit(head_pair.manifest.text, head_pair.lock.text),
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--ecosystem", required=True, choices=["npm"])
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", default="HEAD")
    parser.add_argument("--fail-on", default="high", choices=SEVERITIES)
    parser.add_argument("--ui-dir", type=Path, default=Path("ui"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--waiver-file", type=Path, default=None)
    parser.add_argument(
        "--base-audit", type=Path, help="precomputed base audit with provenance"
    )
    parser.add_argument(
        "--head-audit", type=Path, help="precomputed head audit with provenance"
    )
    return parser.parse_args(argv)


def _repo_root(path: Path) -> Path:
    root = path.resolve()
    if not (root / ".git").exists():
        raise AdvisoryDeltaError(f"--repo-root {root} is not a git checkout")
    return root


def _ui_dir(path: Path) -> str:
    posix = path.as_posix()
    if path.is_absolute() or ".." in path.parts or posix in ("", "."):
        raise AdvisoryDeltaError(
            f"--ui-dir must be a relative path inside the repo: {posix!r}"
        )
    return posix


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate; see the module docstring for the exit-code contract."""
    args = _parse_args(argv)
    try:
        repo = _repo_root(args.repo_root)
        ui = _ui_dir(args.ui_dir)
        base_rev = _qualify_commit(repo, args.base_sha, "--base-sha")
        head_rev = _qualify_commit(repo, args.head_sha, "--head-sha")
        if (args.base_audit is None) != (args.head_audit is None):
            raise AdvisoryDeltaError(
                "--base-audit and --head-audit must be supplied together"
            )
        waivers = _load_waivers(args.waiver_file or repo / DEFAULT_WAIVER_FILE)
        collected = _collect(args, repo, ui, base_rev, head_rev)
        if collected is None:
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
