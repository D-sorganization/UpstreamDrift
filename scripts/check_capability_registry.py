#!/usr/bin/env python3
"""Validate the capability registry under docs/tracking/capabilities/ (issue #18333).

Fails closed: every violation is printed with a stable code and the process
exits 1. There is no status field; status is computed by CI (#18332, #18334).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability_registry.validator import validate_registry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Validate the registry at ``--repo-root`` and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    findings = validate_registry(args.repo_root)
    for finding in findings:
        sys.stderr.write(f"{finding}\n")
    if findings:
        sys.stderr.write(
            f"capability registry check failed: {len(findings)} finding(s)\n"
        )
        return 1
    sys.stdout.write("capability registry check passed\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
