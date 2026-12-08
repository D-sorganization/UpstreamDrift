#!/usr/bin/env python3
"""Scan git targets for allowlisted secrets without a giant command line (#16409).

``detect-secrets`` 1.5.0 raises ``ValueError: not enough values to unpack``
when it scans a zero-byte file: ``_get_lines_from_file`` yields ``[]`` and
``_scan_for_allowlisted_secrets_in_lines`` evaluates ``zip(*[])``. The crash
surfaced on a ``merge_group`` whole-tree scan and evicted #16409 from the
merge queue, so this driver drops empty and missing targets first.

The library is called in-process rather than through ``detect-secrets scan``:
the Windows self-hosted runner caps a process command line at 32 KiB, which
the full tracked-path list overflows (#16409).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

EXIT_UNREADABLE = 2
GIT_TIMEOUT_SECONDS = 120


def scannable(paths: Iterable[str]) -> list[str]:
    """Return the paths that exist and hold at least one byte.

    Preconditions: every element is a path string.
    Postcondition: preserves order; zero-byte and missing files are dropped.
    Raises OSError: if a target's metadata cannot be read, so the caller can
    fail closed rather than silently skipping a potentially-secret file.
    """
    kept: list[str] = []
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("scan target must be a string")
        candidate = Path(path)
        if candidate.is_file() and candidate.stat().st_size > 0:
            kept.append(path)
    return kept


def git_targets(*args: str) -> list[str]:
    """Return NUL-separated path output from ``git`` as a list."""
    completed = subprocess.run(
        ["git", *args],
        capture_output=True,
        check=False,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise OSError(completed.stderr.decode("utf-8", "replace").strip())
    return [
        part.decode("utf-8", "replace")
        for part in completed.stdout.split(b"\0")
        if part
    ]


def targets_from_git(diff_base: str | None) -> list[str]:
    """Return review-diff paths, or every tracked path when no base is given."""
    if diff_base:
        return git_targets(
            "diff", "--name-only", "--diff-filter=ACMRT", "-z", diff_base, "HEAD"
        )
    return git_targets("ls-files", "-z", "--cached")


def scan(targets: Iterable[str]) -> dict[str, object]:
    """Return the detect-secrets report for allowlisted lines in ``targets``.

    Preconditions: every target is an existing, non-empty file.
    Postcondition: findings for every allowlisted line are preserved.
    Raises: whatever detect-secrets raises when the scan cannot complete.
    """
    from detect_secrets.core import baseline
    from detect_secrets.core.scan import scan_for_allowlisted_secrets_in_file
    from detect_secrets.core.secrets_collection import SecretsCollection
    from detect_secrets.settings import default_settings

    secrets = SecretsCollection()
    # `detect-secrets scan` initializes the plugin settings in its CLI; without
    # this context the scan fails closed with "No plugins to scan with!".
    with default_settings():
        for target in targets:
            for secret in scan_for_allowlisted_secrets_in_file(target):
                secrets[secret.filename].add(secret)
    return baseline.format_for_output(secrets)


def main(argv: list[str] | None = None) -> int:
    """Write the scanner report, failing closed on any scan error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--diff-base", default=None)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)

    try:
        candidates = args.paths or targets_from_git(args.diff_base)
        report = scan(scannable(candidates))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"::error::detect-secrets driver failed: {error}", file=sys.stderr)
        return EXIT_UNREADABLE

    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
