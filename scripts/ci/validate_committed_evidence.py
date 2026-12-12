#!/usr/bin/env python3
"""CI entry: fail when committed evidence violates #14935 invariants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.shared.python.evidence_integrity import (  # noqa: E402
    CaptureEvidenceIntegrityError,
    validate_capture_evidence_tree,
    validate_waiver_registry,
)
from src.shared.python.motion_matching.evidence_validator import (  # noqa: E402
    validate_committed_evidence,
)

WAIVER_REGISTRY = Path("scripts") / "config" / "evidence_validation_waivers.json"


def _capture_evidence_failures(repo_root: Path) -> list[str]:
    """Fail-closed capture evidence and waiver registry scan (Top-25 C #24)."""
    try:
        failures = validate_capture_evidence_tree(repo_root)
        failures.extend(validate_waiver_registry(repo_root / WAIVER_REGISTRY))
    except CaptureEvidenceIntegrityError as exc:
        return [f"{type(exc).__name__}: {exc}"]
    return failures


def main() -> int:
    """Validate committed evidence and return a process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root (default: auto-detected)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable report",
    )
    args = parser.parse_args()

    report = validate_committed_evidence(args.repo_root)
    capture_failures = _capture_evidence_failures(args.repo_root)
    if args.json:
        print(
            json.dumps(
                {
                    "failed": report.failed or bool(capture_failures),
                    "issues": [issue.__dict__ for issue in report.issues],
                    "waived": [issue.__dict__ for issue in report.waived],
                    "capture_evidence": capture_failures,
                },
                indent=2,
            )
        )
    else:
        for issue in report.issues:
            print(f"FAIL [{issue.rule}] {issue.path}: {issue.message}")
        for issue in report.waived:
            print(
                f"WAIVED [{issue.rule}] {issue.path} ({issue.waiver_id}): "
                f"{issue.message}"
            )
        for failure in capture_failures:
            print(f"FAIL [capture_evidence] {failure}")
    return 1 if report.failed or capture_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
