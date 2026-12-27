#!/usr/bin/env python3
"""Validate pip-audit waiver metadata and emit ignore flags."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
REQUIRED_FIELDS = ("vuln", "package", "reason", "tracked_in", "expires_on")
MAX_WAIVER_BYTES = 1_048_576
MAX_STRUCTURE_DEPTH = 64
_EXPIRY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ADVISORY_ID_RE = re.compile(
    r"^(?:"
    r"CVE-[0-9]{4}-[0-9]{4,}"
    r"|GHSA-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
    r"|PYSEC-[0-9]{4}-[0-9]+"
    r"|RUSTSEC-[0-9]{4}-[0-9]{4,}"
    r"|OSV-[0-9]{4}-[0-9]+"
    r")$"
)
_ISSUE_REF_RE = re.compile(r"^#[1-9][0-9]*$")
_PACKAGE_SEPARATOR_RE = re.compile(r"[-_.]+")


def _canonical_package_name(name: str) -> str:
    """Return the PEP 503 canonical form of a distribution name.

    ``my-pkg``, ``My_Pkg`` and ``my.pkg`` are one distribution, so waiver
    identity must not treat their spellings as distinct packages.
    """
    return _PACKAGE_SEPARATOR_RE.sub("-", name.strip()).lower()


class WaiverContractError(ValueError):
    """Waiver payload violates the advisory-resolution contract (#17054)."""


def validate_bounded_structure(value: object) -> None:
    """Refuse cyclic or over-nested structures before traversal can recurse.

    Preconditions: ``value`` is any JSON-like object graph.
    Postconditions: raises :class:`WaiverContractError` (never ``RecursionError``)
    when a cycle is reachable or nesting exceeds ``MAX_STRUCTURE_DEPTH``.
    """
    # Iterative walk: (node, depth, iterator-state) via an explicit stack of
    # (node, depth, entered-container-id) plus exit markers to leave the path.
    stack: list[tuple[Any, int, bool]] = [(value, 0, False)]
    on_path: set[int] = set()
    while stack:
        node, depth, is_exit = stack.pop()
        if is_exit:
            on_path.discard(id(node))
            continue
        if depth > MAX_STRUCTURE_DEPTH:
            raise WaiverContractError("structure nested too deeply (depth limit)")
        if isinstance(node, dict):
            if id(node) in on_path:
                raise WaiverContractError("cyclic structure detected")
            on_path.add(id(node))
            stack.append((node, depth, True))
            for child in node.values():
                stack.append((child, depth + 1, False))
        elif isinstance(node, (list, tuple, set, frozenset)):
            if id(node) in on_path:
                raise WaiverContractError("cyclic structure detected")
            on_path.add(id(node))
            stack.append((node, depth, True))
            for child in node:
                stack.append((child, depth + 1, False))


def _reject_json_constant(value: str) -> Any:
    raise WaiverContractError(f"invalid JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated decoded keys before a later value can replace the first."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise WaiverContractError(f"duplicate JSON key: {key[:80]!r}")
        result[key] = value
    return result


def loads_bounded_json(text: str, *, ceiling: int) -> Any:
    """Parse bounded JSON with unique object keys and finite constants."""
    if len(text.encode("utf-8")) > ceiling:
        raise WaiverContractError("JSON payload exceeds size ceiling")
    return json.loads(
        text, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object
    )


def _is_wildcard_token(value: str) -> bool:
    lowered = value.strip().lower()
    return not lowered or lowered == "all" or "*" in lowered or "?" in lowered


def _require_exact_string(item: dict[str, Any], field_name: str) -> str:
    raw = item[field_name]
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise WaiverContractError(f"waiver field must be a string: {field_name}")
    return raw.strip()


def _require_key_string(item: dict[str, Any], field_name: str) -> str:
    value = _require_exact_string(item, field_name)
    if _is_wildcard_token(value):
        raise WaiverContractError(f"wildcard waiver field refused: {field_name}")
    if not value:
        raise WaiverContractError(f"waiver field is required: {field_name}")
    return value


def _validate_advisory_id(value: str, field_name: str) -> str:
    if not _ADVISORY_ID_RE.fullmatch(value):
        raise WaiverContractError(f"unknown advisory id in {field_name}: {value!r}")
    return value


@dataclass(frozen=True)
class Waiver:
    """Structured representation of one pip-audit waiver."""

    vuln: str
    package: str
    reason: str
    tracked_in: str
    expires_on: date
    aliases: tuple[str, ...] = field(default_factory=tuple)
    package_version: str | None = None


def _load_manifest(path: Path) -> dict[str, object]:
    """Read and validate the top-level waiver manifest object."""
    if not path.exists():
        raise FileNotFoundError(f"pip-audit waiver file not found: {path}")
    text = path.read_text(encoding="utf-8") or "{}"
    raw = loads_bounded_json(text, ceiling=MAX_WAIVER_BYTES)
    validate_bounded_structure(raw)
    if not isinstance(raw, dict):
        raise ValueError("waiver file must contain a JSON object")
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported schema_version: {schema_version}")
    return raw


def _parse_expiry(raw_value: object) -> date:
    if isinstance(raw_value, bool) or not isinstance(raw_value, str):
        raise WaiverContractError("expires_on must be an ISO date string")
    text = raw_value.strip()
    if not _EXPIRY_RE.match(text):
        raise WaiverContractError("expires_on must be an ISO date")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise WaiverContractError("expires_on must be an ISO date") from exc


def _parse_aliases(item: dict[str, Any]) -> tuple[str, ...]:
    raw = item.get("aliases", [])
    if raw is None:
        raise WaiverContractError("waiver aliases must be a list of strings")
    if not isinstance(raw, list):
        raise WaiverContractError("waiver aliases must be a list of strings")
    aliases: list[str] = []
    for alias in raw:
        if isinstance(alias, bool) or not isinstance(alias, str):
            raise WaiverContractError("waiver aliases must be a list of strings")
        cleaned = alias.strip()
        if _is_wildcard_token(cleaned):
            raise WaiverContractError("wildcard waiver field refused: aliases")
        aliases.append(_validate_advisory_id(cleaned, "aliases"))
    return tuple(aliases)


def _parse_waiver(item: object) -> Waiver:
    """Parse and validate one waiver entry."""
    if not isinstance(item, dict):
        raise ValueError("each waiver entry must be a mapping")
    missing_fields = [field for field in REQUIRED_FIELDS if field not in item]
    if missing_fields:
        raise WaiverContractError(f"missing waiver field: {missing_fields[0]}")
    package_version = (
        _require_key_string(item, "package_version")
        if "package_version" in item
        else None
    )
    waiver = Waiver(
        vuln=_validate_advisory_id(_require_key_string(item, "vuln"), "vuln"),
        package=_require_key_string(item, "package"),
        reason=_require_exact_string(item, "reason"),
        tracked_in=_require_exact_string(item, "tracked_in"),
        expires_on=_parse_expiry(item["expires_on"]),
        aliases=_parse_aliases(item),
        package_version=package_version,
    )
    _validate_waiver_metadata(waiver)
    return waiver


def _validate_waiver_metadata(waiver: Waiver) -> None:
    """Validate required waiver metadata after parsing."""
    for field_name in ("vuln", "package", "reason", "tracked_in"):
        if not getattr(waiver, field_name):
            raise WaiverContractError(f"waiver field is required: {field_name}")
    if not _ISSUE_REF_RE.fullmatch(waiver.tracked_in):
        raise WaiverContractError(
            "tracked_in must reference a GitHub issue (#<number>)"
        )


def load_waivers(path: Path) -> list[Waiver]:
    """Load waiver definitions from JSON.

    Preconditions:
        path points to a JSON object with a top-level ``waivers`` list.

    Postconditions:
        Every returned waiver has non-empty issue metadata and an expiry date.
    """
    raw = _load_manifest(path)
    items = raw.get("waivers", [])
    if not isinstance(items, list):
        raise ValueError("waivers must be a list")

    parsed = [_parse_waiver(item) for item in items]
    seen: set[tuple[str, str]] = set()
    for waiver in parsed:
        pkg_key = _canonical_package_name(waiver.package)
        entries = [
            (waiver.vuln, "vuln"),
            *((alias, "aliases") for alias in waiver.aliases),
        ]
        for identifier, field_name in entries:
            key = (identifier.lower(), pkg_key)
            if key in seen:
                raise WaiverContractError(
                    f"duplicate waiver field {field_name} for {identifier} in {waiver.package}"
                )
            seen.add(key)
    return parsed


def _coerce_today(today: date | datetime | None) -> date:
    if today is None:
        # UTC, so every runner lapses a waiver at the same instant (#17056).
        return datetime.now(timezone.utc).date()
    if isinstance(today, bool):
        raise WaiverContractError("today must be a date or UTC datetime")
    if isinstance(today, datetime):
        offset = today.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise WaiverContractError("today datetime must be UTC")
        return today.date()
    if isinstance(today, date):
        return today
    raise WaiverContractError("today must be a date or UTC datetime")


def find_expired_waivers(
    waivers: list[Waiver], today: date | datetime | None = None
) -> list[Waiver]:
    """Return waivers whose expiry date has passed (expiry day itself is live)."""
    if isinstance(waivers, bool) or not isinstance(waivers, (list, tuple)):
        raise WaiverContractError("waivers must be a list")
    current = _coerce_today(today)
    return [waiver for waiver in waivers if waiver.expires_on < current]


def _version_scopes(waivers: Sequence[Waiver]) -> dict[str, dict[str, str | None]]:
    """Index all authorized packages for each version-restricted ignore flag."""
    scopes: dict[str, dict[str, str | None]] = {
        w.vuln.lower(): {} for w in waivers if w.package_version is not None
    }
    for waiver in waivers:
        packages = scopes.get(waiver.vuln.lower())
        if packages is not None:
            packages[_canonical_package_name(waiver.package)] = waiver.package_version
    return scopes


def _check_finding_scope(
    scopes: dict[str, dict[str, str | None]],
    package: str,
    version: object,
    vuln_id: str,
    aliases: object,
) -> None:
    """An ID-only flag must cover every occurrence, including report aliases."""
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise WaiverContractError("invalid aliases in versioned audit report")
    for identifier in (vuln_id, *aliases):
        packages = scopes.get(identifier.strip().lower())
        if packages is None:
            continue
        expected = packages.get(package)
        if package not in packages or (expected is not None and version != expected):
            raise WaiverContractError(
                f"package or version outside waiver scope for {identifier} in {package}"
            )


def _report_dependencies(path: Path) -> list[Any]:
    """Read a bounded pip-audit report and validate its top-level shape."""
    raw = loads_bounded_json(
        path.read_text(encoding="utf-8") or "{}", ceiling=MAX_WAIVER_BYTES
    )
    validate_bounded_structure(raw)
    if not isinstance(raw, dict):
        raise ValueError("pip-audit report must contain a JSON object")
    dependencies = raw.get("dependencies", [])
    if not isinstance(dependencies, list):
        raise ValueError("pip-audit report dependencies must be a list")

    return dependencies


def load_reported_vulns(
    path: Path, *, waivers: Sequence[Waiver] = ()
) -> set[tuple[str, str]]:
    """Return package/advisory pairs after checking any declared version scopes."""
    scopes = _version_scopes(waivers)
    reported: set[tuple[str, str]] = set()
    for dependency in _report_dependencies(path):
        if not isinstance(dependency, dict):
            continue
        name = dependency.get("name")
        package = _canonical_package_name(name) if isinstance(name, str) else ""
        vulns = dependency.get("vulns", [])
        if not isinstance(vulns, list):
            continue
        for vuln in vulns:
            if not isinstance(vuln, dict):
                continue
            vuln_id = str(vuln.get("id", "")).strip()
            if scopes:
                _check_finding_scope(
                    scopes,
                    package,
                    dependency.get("version"),
                    vuln_id,
                    vuln.get("aliases", []),
                )
            if package and vuln_id:
                reported.add((package, vuln_id))
    return reported


def find_stale_waivers(
    waivers: list[Waiver], reported_vulns: set[tuple[str, str]]
) -> list[Waiver]:
    """Return waivers that no longer match pip-audit findings."""
    reported_keys = {
        (_canonical_package_name(package), vuln.lower())
        for package, vuln in reported_vulns
    }
    return [
        waiver
        for waiver in waivers
        if (_canonical_package_name(waiver.package), waiver.vuln.lower())
        not in reported_keys
    ]


def build_ignore_flags(waivers: list[Waiver]) -> list[str]:
    """Build CLI flags for pip-audit."""
    flags: list[str] = []
    for waiver in waivers:
        flags.extend(["--ignore-vuln", waiver.vuln])
    return flags


def _parse_today(raw_value: str) -> date:
    """Parse ``--today`` with the same strict format as ``expires_on``."""
    try:
        return _parse_expiry(raw_value)
    except WaiverContractError as exc:
        raise argparse.ArgumentTypeError("--today must be YYYY-MM-DD") from exc


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--waiver-file",
        type=Path,
        default=Path("scripts/config/pip_audit_waivers.json"),
        help="Path to the pip-audit waiver manifest.",
    )
    parser.add_argument(
        "--audit-report",
        type=Path,
        help="Optional pip-audit JSON report used to reject stale waivers.",
    )
    parser.add_argument(
        "--today",
        type=_parse_today,
        help="Injected UTC evaluation date (YYYY-MM-DD) for waiver expiry.",
    )
    return parser.parse_args()


def main() -> int:
    """Validate waivers and print ignore flags for shell consumption."""
    args = parse_args()
    try:
        waivers = load_waivers(args.waiver_file)
    except (OSError, ValueError) as exc:
        print(f"Invalid pip-audit waiver input: {exc}", file=sys.stderr)
        return 1
    expired = find_expired_waivers(waivers, today=args.today)
    if expired:
        for waiver in expired:
            print(
                f"Expired pip-audit waiver: {waiver.vuln} for {waiver.package} "
                f"(expired {waiver.expires_on.isoformat()})",
                file=sys.stderr,
            )
        return 1

    if args.audit_report is None and any(
        w.package_version is not None for w in waivers
    ):
        print("A versioned waiver requires --audit-report", file=sys.stderr)
        return 1
    if args.audit_report is not None:
        try:
            reported = load_reported_vulns(args.audit_report, waivers=waivers)
        except (OSError, ValueError) as exc:
            print(f"Invalid pip-audit waiver input: {exc}", file=sys.stderr)
            return 1
        stale = find_stale_waivers(waivers, reported)
        if stale:
            for waiver in stale:
                print(
                    f"Stale pip-audit waiver: {waiver.vuln} for {waiver.package} "
                    "is not present in the current audit report",
                    file=sys.stderr,
                )
            return 1

    for flag in build_ignore_flags(waivers):
        print(flag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
