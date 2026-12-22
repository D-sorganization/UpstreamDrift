#!/usr/bin/env python3
"""Fail the PR-tier dependency audit on High/Critical OSV advisories (issue #16370).

pip-audit's default PyPI/ESMS feed mirrors only part of the published advisories, so a
scan built on it can call a locked dependency clean while OSV still lists an advisory
for it. This gate reads the OSV-backed pip-audit JSON report (``pip_audit
--vulnerability-service osv --format json``) and fails when an advisory that no
active waiver covers resolves to High or Critical. Severity is the worst the OSV
record asserts: the CVSS v3 base score of each published vector, or the source's
``database_specific.severity`` label. When OSV has no record under the reported id,
the entry's aliases are looked up and the worst severity among them applies (#17054).

Exit codes match ``scripts/security/triage_osv_findings.py`` so a toolchain problem
cannot read as a pass: 0 clean, 1 blocked, 2 the check itself failed. ``OSV_API_BASE``
points the lookup at a mirror.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ci.check_pip_audit_waivers import find_expired_waivers, load_waivers  # noqa: E402
from scripts.security.triage_osv_findings import severity_from_cvss  # noqa: E402

DEFAULT_OSV_API = "https://api.osv.dev/v1/vulns"
SEVERITY_FLOOR_CHOICES = ("low", "medium", "high", "critical")
SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}
LABEL_SEVERITY = {"moderate": "medium", "important": "high", "negligible": "low"}
# CVSS v3.1 metric weights, specification table.
_WEIGHTS = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20},
    "AC": {"L": 0.77, "H": 0.44},
    "UI": {"N": 0.85, "R": 0.62},
    "CIA": {"H": 0.56, "L": 0.22, "N": 0.0},
    "PR": {
        "unchanged": {"N": 0.85, "L": 0.62, "H": 0.27},
        "changed": {"N": 0.85, "L": 0.68, "H": 0.50},
    },
}


class AdvisoryNotFoundError(OSError):
    """OSV answered 404: it serves no record under this id."""


Advisory = tuple[str, str, str, tuple[str, ...], tuple[str, ...]]


def load_advisories(path: Path) -> list[Advisory]:
    """Return ``(package, version, id, fix versions, aliases)`` per reported advisory.

    Postconditions: entries without a package name or advisory id are skipped, so a
    malformed dependency cannot invent a waiver target.
    """
    dependencies = json.loads(path.read_text(encoding="utf-8")).get("dependencies")
    if not isinstance(dependencies, list):
        raise ValueError("pip-audit report needs a dependencies list")
    rows = []
    for dependency in dependencies:
        if not isinstance(dependency, dict) or not dependency.get("name"):
            continue
        for vuln in dependency.get("vulns") or []:
            vuln_id = str(vuln.get("id", "")).strip() if isinstance(vuln, dict) else ""
            if vuln_id:
                fixes = tuple(str(f) for f in (vuln.get("fix_versions") or []))
                aliases = tuple(
                    str(a).strip()
                    for a in (vuln.get("aliases") or [])
                    if str(a).strip()
                )
                row = (
                    str(dependency["name"]).strip(),
                    str(dependency.get("version", "")),
                    vuln_id,
                    fixes,
                    aliases,
                )
                rows.append(row)
    return rows


def cvss_v3_base_score(vector: str) -> float:
    """Return the CVSS v3 base score encoded in ``vector``.

    Preconditions: ``vector`` is a CVSS 3.x string; anything else raises
    ``ValueError`` instead of guessing at a severity.
    """
    version, _, remainder = vector.strip().partition("/")
    if not version.upper().startswith("CVSS:3."):
        raise ValueError(f"unsupported CVSS vector version: {version!r}")
    metrics = dict(pair.split(":", 1) for pair in remainder.split("/") if ":" in pair)
    scope = {"U": "unchanged", "C": "changed"}.get(metrics.get("S", ""))
    if scope is None:
        raise ValueError("CVSS vector is missing a valid scope metric")
    try:
        expl = (
            8.22
            * _WEIGHTS["AV"][metrics["AV"]]
            * _WEIGHTS["AC"][metrics["AC"]]
            * _WEIGHTS["PR"][scope][metrics["PR"]]
            * _WEIGHTS["UI"][metrics["UI"]]
        )
        unaffected = 1.0
        for key in "CIA":
            unaffected *= 1.0 - _WEIGHTS["CIA"][metrics[key]]
    except KeyError as exc:
        raise ValueError(f"CVSS vector has an unsupported metric value: {exc}") from exc
    subscore = 1.0 - unaffected
    impact = (
        6.42 * subscore
        if scope == "unchanged"
        else 7.52 * (subscore - 0.029) - 3.25 * (subscore - 0.02) ** 15
    )
    if impact <= 0.0:
        # CVSS v3.1 spec 2.2.1: an advisory that touches no CIA property scores 0.0,
        # however easy it is to exploit. The changed-scope term also goes negative.
        return 0.0
    total = impact + expl
    if scope == "changed":
        # CVSS v3.1 spec 2.2.1: a changed scope raises the base score by 8 %.
        total *= 1.08
    return math.ceil(min(total, 10.0) * 10) / 10


def severity_from_osv_record(record: dict[str, Any]) -> str:
    """Return the worst severity an OSV record asserts.

    Postconditions: one of :data:`SEVERITY_FLOOR_CHOICES`; a record without usable
    severity data is ``"low"`` so it can never block by accident.
    """
    if not isinstance(record, dict):
        raise TypeError("OSV record must be a mapping")
    ranked = "low"
    vectors = [
        entry["score"]
        for entry in record.get("severity") or []
        if isinstance(entry, dict)
        and "CVSS_V3" in str(entry.get("type", ""))
        and isinstance(entry.get("score"), str)
    ]
    for score in vectors:
        try:
            candidate = severity_from_cvss(cvss_v3_base_score(score))
        except ValueError:
            continue
        if SEVERITY_RANK[candidate] > SEVERITY_RANK[ranked]:
            ranked = candidate
    label = (record.get("database_specific") or {}).get("severity")
    if isinstance(label, str):
        normalised = LABEL_SEVERITY.get(label.strip().lower(), label.strip().lower())
        if (
            normalised in SEVERITY_RANK
            and SEVERITY_RANK[normalised] > SEVERITY_RANK[ranked]
        ):
            ranked = normalised
    return ranked


def fetch_advisory(
    vuln_id: str,
    *,
    api_base: str = DEFAULT_OSV_API,
    timeout: float = 20.0,
    retries: int = 3,
) -> dict[str, Any]:
    """Return the OSV record for one advisory id.

    Postconditions: returns a mapping, or raises ``OSError`` once every attempt failed
    -- an unreachable service must not read as a clean dependency tree. The error is
    :class:`AdvisoryNotFoundError` when the last attempt was answered with a 404.
    """
    url = f"{api_base.rstrip('/')}/{vuln_id.strip()}"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"unsupported OSV API URL: {url!r}")
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    last: Exception | None = None
    for attempt in range(max(retries, 1)):
        conn = conn_cls(parsed.netloc, timeout=timeout)
        try:
            conn.request(
                "GET", target, headers={"User-Agent": "upstreamdrift-ci-severity-gate"}
            )
            response = conn.getresponse()
            if response.status == http.HTTPStatus.NOT_FOUND:
                raise AdvisoryNotFoundError(f"HTTP 404 {response.reason}")
            if response.status >= 400:
                raise OSError(f"HTTP {response.status} {response.reason}")
            record = json.load(response)
            if isinstance(record, dict):
                return record
            raise ValueError(f"OSV record for {vuln_id} is not an object")
        except (OSError, ValueError, http.client.HTTPException) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
        finally:
            conn.close()
    error = (
        AdvisoryNotFoundError if isinstance(last, AdvisoryNotFoundError) else OSError
    )
    raise error(
        f"advisory {vuln_id} could not be resolved after {retries} attempts: {last}"
    )


def resolve_severity(
    vuln_id: str,
    aliases: tuple[str, ...],
    *,
    api_base: str,
    timeout: float,
    retries: int,
) -> str:
    """Return the severity of an advisory, falling back to its aliases on a 404.

    Postconditions: the reported id wins when OSV serves it; otherwise the worst
    severity among the aliases that resolve. Raises ``OSError`` when no id resolves,
    or on any failure other than a 404, since the unread record could be the worst.
    """

    def lookup(advisory_id: str) -> str:
        record = fetch_advisory(
            advisory_id, api_base=api_base, timeout=timeout, retries=retries
        )
        return severity_from_osv_record(record)

    try:
        return lookup(vuln_id)
    except AdvisoryNotFoundError as exc:
        if not aliases:
            raise
        primary_error = exc
    found: list[str] = []
    for alias in aliases:
        try:
            found.append(lookup(alias))
        except AdvisoryNotFoundError:
            continue
    if not found:
        attempted = ", ".join((vuln_id, *aliases))
        raise AdvisoryNotFoundError(
            f"no OSV record for any of {attempted}: {primary_error}"
        )
    return max(found, key=SEVERITY_RANK.__getitem__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit-report", required=True, type=Path)
    parser.add_argument(
        "--waiver-file",
        type=Path,
        default=Path("scripts/config/pip_audit_waivers.json"),
    )
    parser.add_argument("--fail-on", choices=SEVERITY_FLOOR_CHOICES, default="high")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Report advisories at or above the severity floor; exits 0, 1 or 2."""
    try:
        args = parse_args(argv)
        reported = load_advisories(args.audit_report)
        waivers = load_waivers(args.waiver_file)
    except SystemExit as exc:
        return 2 if exc.code else 0
    except (OSError, ValueError) as exc:
        print(f"::error::severity gate cannot read its inputs: {exc}", file=sys.stderr)
        return 2

    expired = set(find_expired_waivers(waivers))
    waived = {(w.package.lower(), w.vuln) for w in waivers if w not in expired}
    unwaived = [a for a in reported if (a[0].lower(), a[2]) not in waived]
    if not unwaived:
        print(f"severity gate: no unwaived advisories in {args.audit_report.name}")
        return 0

    api_base = os.environ.get("OSV_API_BASE", DEFAULT_OSV_API)
    severities: dict[tuple[str, tuple[str, ...]], str] = {}
    try:
        for _, _, vuln_id, _, aliases in unwaived:
            if (vuln_id, aliases) not in severities:
                severities[vuln_id, aliases] = resolve_severity(
                    vuln_id,
                    aliases,
                    api_base=api_base,
                    timeout=args.timeout,
                    retries=args.retries,
                )
    except (OSError, ValueError, TypeError) as exc:
        print(f"::error::severity gate failed: {exc}", file=sys.stderr)
        return 2

    blocked = False
    for package, version, vuln_id, fixes, aliases in unwaived:
        severity = severities[vuln_id, aliases]
        if SEVERITY_RANK[severity] < SEVERITY_RANK[args.fail_on]:
            print(
                f"severity gate: {vuln_id} in {package}=={version} is {severity}, below the floor"
            )
            continue
        blocked = True
        print(
            f"::error::{severity.capitalize()}-severity advisory {vuln_id} affects "
            f"{package}=={version} (fixed in {', '.join(fixes) or 'no released fix'}). "
            "Bump the pin or record an owned, expiring waiver in scripts/config/pip_audit_waivers.json",
            file=sys.stderr,
        )
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
