#!/usr/bin/env python3
"""Validate cargo-audit waiver metadata and emit ``--ignore`` flags.

This is the Rust-side twin of :mod:`scripts.ci.check_pip_audit_waivers`: the
manifest schema, the issue-tracking requirement and the expiry/staleness rules
are imported from there rather than restated, so one waiver policy governs both
advisory gates (#16376).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.ci.check_pip_audit_waivers import (
    Waiver,
    find_expired_waivers,
    find_stale_waivers,
    load_waivers,
)

__all__ = [
    "Waiver",
    "build_ignore_flags",
    "find_expired_waivers",
    "find_stale_waivers",
    "load_reported_vulns",
    "load_waivers",
    "main",
    "parse_args",
]


def load_reported_vulns(path: Path) -> set[tuple[str, str]]:
    """Load ``(crate, advisory_id)`` pairs from a ``cargo audit --json`` report.

    Preconditions:
        ``path`` holds the JSON emitted by ``cargo audit --json``.

    Postconditions:
        Entries lacking an advisory id or a crate name are dropped rather than
        guessed at, so a truncated report cannot silently widen the baseline.
    """
    raw = json.loads(path.read_text(encoding="utf-8") or "{}")
    if not isinstance(raw, dict):
        raise ValueError("cargo-audit report must contain a JSON object")
    section = raw.get("vulnerabilities") or {}
    if not isinstance(section, dict):
        raise ValueError("cargo-audit report vulnerabilities must be an object")
    entries = section.get("list") or []
    if not isinstance(entries, list):
        raise ValueError("cargo-audit report vulnerabilities.list must be a list")

    reported: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        advisory = entry.get("advisory")
        package = entry.get("package")
        if not isinstance(advisory, dict) or not isinstance(package, dict):
            continue
        vuln = str(advisory.get("id", "")).strip()
        crate = str(package.get("name", "")).strip()
        if vuln and crate:
            reported.add((crate.lower(), vuln))
    return reported


def build_ignore_flags(waivers: list[Waiver]) -> list[str]:
    """Build CLI flags for ``cargo audit``.

    Postconditions:
        Only exact advisory ids are emitted; ``cargo audit`` has no wildcard
        form, so a malformed id fails the audit loudly instead of widening it.
    """
    flags: list[str] = []
    for waiver in waivers:
        flags.extend(["--ignore", waiver.vuln])
    return flags


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--waiver-file",
        type=Path,
        default=Path("scripts/config/cargo_audit_waivers.json"),
        help="Path to the cargo-audit waiver manifest.",
    )
    parser.add_argument(
        "--audit-report",
        type=Path,
        help="Optional cargo-audit JSON report used to reject stale waivers.",
    )
    return parser.parse_args()


def main() -> int:
    """Validate waivers and print ignore flags for shell consumption."""
    args = parse_args()
    waivers = load_waivers(args.waiver_file)

    expired = find_expired_waivers(waivers)
    if expired:
        for waiver in expired:
            print(
                f"Expired cargo-audit waiver: {waiver.vuln} for {waiver.package} "
                f"(expired {waiver.expires_on.isoformat()})",
                file=sys.stderr,
            )
        return 1

    if args.audit_report is not None:
        stale = find_stale_waivers(waivers, load_reported_vulns(args.audit_report))
        if stale:
            for waiver in stale:
                print(
                    f"Stale cargo-audit waiver: {waiver.vuln} for {waiver.package} "
                    "is not present in the current audit report",
                    file=sys.stderr,
                )
            return 1

    for flag in build_ignore_flags(waivers):
        print(flag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
