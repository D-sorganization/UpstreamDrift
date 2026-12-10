#!/usr/bin/env python3
"""Count detect-secrets findings, failing closed on an unreadable report (#15765).

``detect-secrets scan`` exits zero even when it records findings, so a
non-zero scanner status is a crash. The report itself is the only evidence of
a clean scan, which makes an unreadable report a crash too: printing ``0``
would turn a broken guard into a green job.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXIT_UNREADABLE = 2


def count_secrets(payload: object) -> int:
    """Return the number of potential secrets recorded in ``payload``.

    Preconditions: ``payload`` is the decoded detect-secrets JSON report.
    Postcondition: returns a non-negative count.
    Raises: TypeError when the report is outside the documented shape.
    """
    if not isinstance(payload, dict):
        raise TypeError("detect-secrets report must be a JSON object")
    if "results" not in payload:
        raise TypeError("detect-secrets report must contain a 'results' key")
    results = payload["results"]
    if not isinstance(results, dict):
        raise TypeError("detect-secrets 'results' must be a JSON object")
    total = 0
    for path, findings in results.items():
        if not isinstance(findings, list):
            raise TypeError(f"detect-secrets findings for {path!r} must be a list")
        total += len(findings)
    return total


def load_report(path: Path) -> object:
    """Return the decoded report at ``path``.

    Preconditions: ``path`` names the scanner's JSON report.
    Postcondition: raises OSError or ValueError when the report is unreadable.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Print the finding count, or exit non-zero when the report is untrusted."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: count_detect_secrets.py <report.json>", file=sys.stderr)
        return EXIT_UNREADABLE
    path = Path(args[0])
    try:
        count = count_secrets(load_report(path))
    except (OSError, ValueError, TypeError) as error:
        print(
            f"::error::detect-secrets report {path} is unreadable: {error}",
            file=sys.stderr,
        )
        return EXIT_UNREADABLE
    print(count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
