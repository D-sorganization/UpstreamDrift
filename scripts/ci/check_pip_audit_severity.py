#!/usr/bin/env python3
"""Fail the PR-tier dependency audit on High/Critical OSV advisories (issue #16370).

pip-audit's default PyPI/ESMS feed mirrors only part of the published advisories, so a
scan built on it can call a locked dependency clean while OSV still lists an advisory
for it. This gate reads the OSV-backed pip-audit JSON report (``pip_audit
--vulnerability-service osv --format json``) and fails when an advisory that no
active waiver covers resolves to High or Critical. Severity is the worst the OSV
record asserts: the CVSS v3 or v4 base score of each published vector, or the source's
``database_specific.severity`` label. When OSV has no record under the reported id,
the entry's aliases are looked up and the worst severity among them applies (#17054).

Exit codes match ``scripts/security/triage_osv_findings.py`` so a toolchain problem
cannot read as a pass: 0 clean, 1 blocked, 2 the check itself failed. ``OSV_API_BASE``
points the lookup at a mirror.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import math
import os
import sys
import time
import urllib.parse
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ci.check_pip_audit_waivers import (  # noqa: E402
    find_expired_waivers,
    load_waivers,
    loads_bounded_json,
    validate_bounded_structure,
)
from scripts.security.triage_osv_findings import severity_from_cvss  # noqa: E402

DEFAULT_OSV_API = "https://api.osv.dev/v1/vulns"
SEVERITY_FLOOR_CHOICES = ("low", "medium", "high", "critical")
SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}
LABEL_SEVERITY = {"moderate": "medium", "important": "high", "negligible": "low"}
# CVSS v3.1 metric weights, specification table.
_WEIGHTS: dict[str, Any] = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20},
    "AC": {"L": 0.77, "H": 0.44},
    "UI": {"N": 0.85, "R": 0.62},
    "CIA": {"H": 0.56, "L": 0.22, "N": 0.0},
    "PR": {
        "unchanged": {"N": 0.85, "L": 0.62, "H": 0.27},
        "changed": {"N": 0.85, "L": 0.68, "H": 0.50},
    },
}


MAX_REPORT_BYTES = 1_048_576
RECEIPT_SCHEMA_VERSION = 1


class AdvisoryNotFoundError(OSError):
    """OSV answered 404: it serves no record under this id (advisory_unknown)."""


class SeverityUnknownError(ValueError):
    """OSV record resolved but carries no usable severity (severity_unknown)."""


class ContractError(ValueError):
    """Inputs violate the advisory-resolution contract (#17054)."""


Advisory = tuple[str, str, str, tuple[str, ...], tuple[str, ...]]


def _list_field(entry: dict[str, Any], key: str) -> list[Any]:
    """Return ``entry[key]`` as a list; absent or null is empty.

    Any other type raises :class:`ContractError`, so it cannot read as clean.
    """
    value = entry.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ContractError(f"field {key!r} must be a list")
    return value


def _require_vector(vector: object) -> str:
    """Return the stripped CVSS vector, refusing non-strings and blank strings."""
    if not isinstance(vector, str) or not vector.strip():
        raise ContractError("CVSS vector must be a non-empty string")
    return vector.strip()


def load_advisories(path: Path) -> list[Advisory]:
    """Return ``(package, version, id, fix versions, aliases)`` per reported advisory.

    Postconditions: entries without a package name or advisory id are skipped, so a
    malformed dependency cannot invent a waiver target.
    """
    parsed = loads_bounded_json(
        path.read_text(encoding="utf-8"), ceiling=MAX_REPORT_BYTES
    )
    validate_bounded_structure(parsed)
    if not isinstance(parsed, dict):
        raise ValueError("pip-audit report must contain a JSON object")
    dependencies = parsed.get("dependencies")
    if not isinstance(dependencies, list):
        raise ValueError("pip-audit report needs a dependencies list")
    rows = []
    for dependency in dependencies:
        if not isinstance(dependency, dict) or not dependency.get("name"):
            continue
        for vuln in _list_field(dependency, "vulns"):
            vuln_id = str(vuln.get("id", "")).strip() if isinstance(vuln, dict) else ""
            if vuln_id:
                fixes = tuple(str(f) for f in _list_field(vuln, "fix_versions"))
                aliases = tuple(
                    str(a).strip()
                    for a in _list_field(vuln, "aliases")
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


def cvss_v3_base_score(vector: object) -> float:
    """Return the CVSS v3 base score encoded in ``vector``.

    Preconditions: ``vector`` is a CVSS 3.x string; anything else raises
    ``ValueError`` instead of guessing at a severity.
    """
    version, _, remainder = _require_vector(vector).partition("/")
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


def cvss_v4_base_score(vector: object) -> float:
    """Validate the entire vector and score only its CVSS-B metrics."""
    stripped = _require_vector(vector)
    try:
        from cvss import CVSS4
        from cvss.constants4 import METRICS_MANDATORY
        from cvss.exceptions import CVSS4Error
    except ImportError as exc:
        raise ContractError("cvss package missing; install cvss==3.6") from exc

    try:
        parsed = CVSS4(stripped)
        # Threat and environmental modifiers must never lower the base floor.
        base = "/".join(f"{key}:{parsed.metrics[key]}" for key in METRICS_MANDATORY)
        return float(CVSS4(f"CVSS:4.0/{base}").scores()[0])
    except CVSS4Error as exc:
        raise ValueError("Invalid CVSS v4 vector") from exc


def _severity_and_found(record: dict[str, Any]) -> tuple[str, bool]:
    """Return the worst severity and whether any usable severity was found.

    A wrong-typed severity list or entry, or a CVSS v3/v4 entry with a non-string or
    blank score, raises :class:`ContractError`; the source label cannot replace it.
    """
    ranked = "low"
    found = False
    for entry in _list_field(record, "severity"):
        if not isinstance(entry, dict):
            raise ContractError("OSV severity entry must be an object")
        try:
            if entry.get("type") == "CVSS_V4":
                score = cvss_v4_base_score(entry.get("score"))
            elif entry.get("type") == "CVSS_V3":
                score = cvss_v3_base_score(entry.get("score"))
            else:
                continue
            candidate = severity_from_cvss(score)
        except ContractError:
            raise  # unreadable input or a missing scorer: the check itself failed
        except ValueError:
            continue
        found = True
        if SEVERITY_RANK[candidate] > SEVERITY_RANK[ranked]:
            ranked = candidate
    database_specific = record.get("database_specific")
    label = (
        database_specific.get("severity")
        if isinstance(database_specific, dict)
        else None
    )
    if isinstance(label, str):
        normalised = LABEL_SEVERITY.get(label.strip().lower(), label.strip().lower())
        if normalised in SEVERITY_RANK:
            found = True
            if SEVERITY_RANK[normalised] > SEVERITY_RANK[ranked]:
                ranked = normalised
    return ranked, found


def severity_from_osv_record(record: dict[str, Any]) -> str:
    """Return the worst severity an OSV record asserts.

    Postconditions: one of :data:`SEVERITY_FLOOR_CHOICES`; a record without usable
    severity data is ``"low"`` so it can never block by accident. The severity
    gate itself uses :func:`_severity_and_found` via ``resolve_severity`` and
    fails closed as ``severity_unknown`` when no severity data is usable (#17054).
    """
    if not isinstance(record, dict):
        raise TypeError("OSV record must be a mapping")
    ranked, _found = _severity_and_found(record)
    return ranked


def fetch_advisory(
    vuln_id: str,
    *,
    api_base: str = DEFAULT_OSV_API,
    timeout: float = 20.0,
    retries: int = 3,
) -> dict[str, Any]:
    """Return the OSV record for one advisory id.

    Preconditions: ``vuln_id`` is a non-empty string, ``retries`` is a strict
    non-bool ``int >= 1``, and ``timeout`` is a finite non-bool number ``> 0``;
    violations raise :class:`ContractError` before any request is made.

    Postconditions: returns a mapping, or raises ``OSError`` once every attempt
    failed -- an unreachable service must not read as a clean dependency tree.
    A 404 raises :class:`AdvisoryNotFoundError` immediately (permanent, not
    retried); only transient failures (429/5xx, transport errors) are retried.
    """
    if isinstance(vuln_id, bool) or not isinstance(vuln_id, str) or not vuln_id.strip():
        raise ContractError("advisory id must be a non-empty string")
    if (
        isinstance(api_base, bool)
        or not isinstance(api_base, str)
        or not api_base.strip()
    ):
        raise ContractError("OSV API base must be a non-empty string")
    if type(retries) is not int or retries < 1:
        raise ContractError("retries must be a strict int >= 1")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0.0
    ):
        raise ContractError("timeout must be a finite number > 0")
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
    for attempt in range(retries):
        conn = conn_cls(parsed.netloc, timeout=float(timeout))
        try:
            conn.request(
                "GET", target, headers={"User-Agent": "upstreamdrift-ci-severity-gate"}
            )
            response = conn.getresponse()
            if response.status == http.HTTPStatus.NOT_FOUND:
                raise AdvisoryNotFoundError(
                    f"advisory {vuln_id.strip()}: HTTP 404 {response.reason}"
                )
            if response.status == 429 or response.status >= 500:
                last = OSError(f"HTTP {response.status} {response.reason}")
                if attempt + 1 < retries:
                    time.sleep(2**attempt)
                    continue
                break
            if response.status >= 400:
                raise OSError(f"HTTP {response.status} {response.reason}")
            body = response.read(MAX_REPORT_BYTES + 1)
            if len(body) > MAX_REPORT_BYTES:
                raise ContractError(f"OSV record for {vuln_id} exceeds size ceiling")
            record = loads_bounded_json(body.decode("utf-8"), ceiling=MAX_REPORT_BYTES)
            if isinstance(record, dict):
                validate_bounded_structure(record)
                return record
            raise ValueError(f"OSV record for {vuln_id} is not an object")
        except AdvisoryNotFoundError:
            raise
        except ContractError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            # ValueError from a malformed body is permanent; transport errors retry.
            if isinstance(exc, ValueError) and not isinstance(
                exc, http.client.HTTPException
            ):
                raise
            last = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
        finally:
            conn.close()
    raise OSError(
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
        validate_bounded_structure(record)
        ranked, found = _severity_and_found(record)
        if not found:
            raise SeverityUnknownError(
                f"advisory {advisory_id} resolved without usable severity "
                "(severity_unknown)"
            )
        return ranked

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


def _receipt_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ReceiptFields:
    """Inputs of one advisory-resolution receipt (#17054 §5)."""

    advisory_id: str
    package_name: str
    package_version: str
    resolution_state: str
    failure_class: str
    evaluated_at_utc: str
    alias_ids: tuple[str, ...] = ()
    http_status: int | None = None
    no_fixed_release: bool = False
    waiver_expires_on: str | None = None
    justification_reason: str = ""


def build_receipt(fields: ReceiptFields) -> dict[str, Any]:
    """Build a receipt whose digest a verifier can recompute (#17054 §5).

    Preconditions: ids/names are non-empty strings; ``http_status`` is ``None``
    or a strict non-bool int in ``[100, 599]``.
    """
    for label, value in (
        ("advisory_id", fields.advisory_id),
        ("package_name", fields.package_name),
        ("package_version", fields.package_version),
        ("resolution_state", fields.resolution_state),
        ("failure_class", fields.failure_class),
        ("evaluated_at_utc", fields.evaluated_at_utc),
    ):
        if isinstance(value, bool) or not isinstance(value, str) or not value.strip():
            raise ContractError(f"receipt field must be a non-empty string: {label}")
    if fields.http_status is not None and (
        type(fields.http_status) is not int or not 100 <= fields.http_status <= 599
    ):
        raise ContractError("receipt http_status must be an int in [100, 599]")
    if not isinstance(fields.no_fixed_release, bool):
        raise ContractError("receipt no_fixed_release must be a bool")
    payload: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "spec_ref": "UpstreamDrift#17054",
        "issue_ref": "#17054",
        "advisory_id": fields.advisory_id,
        "alias_ids": list(fields.alias_ids),
        "package_name": fields.package_name,
        "package_version": fields.package_version,
        "resolution_state": fields.resolution_state,
        "failure_class": fields.failure_class,
        "http_status": fields.http_status,
        "no_fixed_release": fields.no_fixed_release,
        "waiver_key": (
            f"{fields.advisory_id}|{fields.package_name}|{fields.waiver_expires_on}"
            if fields.waiver_expires_on
            else ""
        ),
        "waiver_expires_on": fields.waiver_expires_on,
        "evaluated_at_utc": fields.evaluated_at_utc,
        "justification_reason": fields.justification_reason,
        "attempts": 1,
        "waiver_applied": bool(fields.waiver_expires_on),
    }
    payload["receipt_sha256"] = _receipt_digest(payload)
    return payload


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Recompute the receipt digest; a forged field fails verification."""
    if not isinstance(receipt, dict):
        raise ContractError("receipt must be an object")
    validate_bounded_structure(receipt)
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or not claimed:
        raise ContractError("receipt_sha256 missing from receipt")
    payload = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if not hmac.compare_digest(_receipt_digest(payload), claimed):
        raise ContractError("receipt_sha256 mismatch: receipt was forged or altered")
    return True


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
    parser.add_argument(
        "--today",
        default=None,
        help="Injected UTC evaluation date (YYYY-MM-DD) for waiver expiry.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Report advisories at or above the severity floor; exits 0, 1 or 2."""
    try:
        args = parse_args(argv)
        if type(args.retries) is not int or args.retries < 1:
            raise ContractError("--retries must be a strict int >= 1")
        if (
            isinstance(args.timeout, bool)
            or not math.isfinite(float(args.timeout))
            or float(args.timeout) <= 0.0
        ):
            raise ContractError("--timeout must be a finite number > 0")
        if args.today is None:
            today: date | None = None
        else:
            if len(args.today) != 10:
                raise ContractError("--today must be YYYY-MM-DD")
            today = date.fromisoformat(args.today)
        reported = load_advisories(args.audit_report)
        waivers = load_waivers(args.waiver_file)
    except SystemExit as exc:
        return 2 if exc.code else 0
    except (OSError, ValueError) as exc:
        print(f"::error::severity gate cannot read its inputs: {exc}", file=sys.stderr)
        return 2

    expired = set(find_expired_waivers(waivers, today=today))

    def _is_waived(advisory: Advisory) -> bool:
        package_name, version, vuln_id, _fixes, _aliases = advisory
        for waiver in waivers:
            if waiver in expired:
                continue
            if waiver.package.lower() != package_name.lower():
                continue
            if vuln_id not in (waiver.vuln, *getattr(waiver, "aliases", ())):
                continue
            declared_version = getattr(waiver, "package_version", None)
            if declared_version is not None and declared_version != version:
                continue
            return True
        return False

    unwaived = [a for a in reported if not _is_waived(a)]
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
    except AdvisoryNotFoundError as exc:
        print(
            f"::error::severity gate failed: advisory_unknown: {exc}",
            file=sys.stderr,
        )
        return 2
    except SeverityUnknownError as exc:
        print(
            f"::error::severity gate failed: severity_unknown: {exc}",
            file=sys.stderr,
        )
        return 2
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
