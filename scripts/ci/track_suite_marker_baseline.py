#!/usr/bin/env python3
"""Track the report-only unmarked-test baseline and flip collection errors.

``tests/conftest.py`` reports unmarked tests as
``[suite-markers:report-only] N collected test(s) carry no suite marker ...``
during collection. This script consumes that line from captured
``pytest --collect-only`` output, records the count for baseline tracking,
and -- when the hard-fail flip is armed (``--hard-fail-collection-errors`` or
``UD_HARD_FAIL_COLLECTION_ERRORS=1``, issue #16611) -- returns exit code 1
when pytest itself reported collection errors. Unmarked tests alone never
fail under report-only mode; net-new unmarked tests are already hard-failed
by ``scripts/ci/check_suite_marker_ratchet.py``.

Usage::

    python -m pytest --collect-only -q tests/unit > collect.txt 2>&1; \
        code=$?; \
        python scripts/ci/track_suite_marker_baseline.py \
            --collect-output collect.txt --pytest-exit-code $code \
            --hard-fail-collection-errors

Exit codes:
    0 - collection clean (or errors reported only, flip not armed)
    1 - collection errors and the hard-fail flip is armed
    2 - invalid arguments or missing/invalid report-only line
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.support.suite_markers import (
    BASELINE_PATH,
    collection_errors_hard_fail,
    load_baseline_nodeids,
)

REPORT_ONLY_MODE = "report-only"
_REPORT_ONLY_RE = re.compile(
    r"\[suite-markers:report-only\]\s+(?P<count>\d+)\s+collected test\(s\)"
)


@dataclasses.dataclass(frozen=True)
class BaselineVerdict:
    """Outcome of classifying one collected run for baseline tracking."""

    mode: str
    unmarked_count: int
    baseline_count: int | None
    collection_exit_code: int
    hard_fail: bool
    should_fail: bool
    reason: str


def parse_report_only_count(output: str) -> int:
    """Return the unmarked count from a ``[suite-markers:report-only]`` line.

    Precondition: *output* is captured pytest collection output.
    Raises ``ValueError`` when no report-only line is present (for example
    collection produced no unmarked tests, or enforcement was enabled).
    """
    if not output.strip():
        raise ValueError("empty collection output carries no report-only line")
    match = _REPORT_ONLY_RE.search(output)
    if match is None:
        raise ValueError(
            "no [suite-markers:report-only] line in collection output; "
            "expected report-only mode with at least one unmarked test"
        )
    return int(match.group("count"))


def load_baseline_count(path: Path = BASELINE_PATH) -> int:
    """Return the number of nodeids in the committed suite-marker baseline."""
    return len(load_baseline_nodeids(path))


def classify_collection(
    *,
    exit_code: int,
    unmarked_count: int,
    hard_fail: bool,
    baseline_count: int | None = None,
) -> BaselineVerdict:
    """Classify one collection run under report-only baseline tracking.

    Preconditions: ``exit_code >= 0``, ``unmarked_count >= 0`` and, when
    given, ``baseline_count >= 0``. Postcondition: ``should_fail`` is true
    only when collection errored *and* the hard-fail flip is armed; unmarked
    tests alone never fail in report-only mode.
    """
    if exit_code < 0:
        raise ValueError(f"exit_code must be >= 0, got {exit_code}")
    if unmarked_count < 0:
        raise ValueError(f"unmarked_count must be >= 0, got {unmarked_count}")
    if baseline_count is not None and baseline_count < 0:
        raise ValueError(f"baseline_count must be >= 0, got {baseline_count}")

    if exit_code == 0:
        reason = "collection clean; unmarked tests tracked against baseline"
        if hard_fail:
            reason = (
                "collection clean; unmarked tests tracked against baseline "
                "(hard-fail flip armed)"
            )
        should_fail = False
    elif hard_fail:
        reason = (
            f"collection errors (pytest exit {exit_code}) hard-fail under "
            "[suite-markers:report-only] tracking"
        )
        should_fail = True
    else:
        reason = (
            f"collection errors (pytest exit {exit_code}) reported only "
            "under [suite-markers:report-only]; hard-fail flip not armed"
        )
        should_fail = False

    return BaselineVerdict(
        mode=REPORT_ONLY_MODE,
        unmarked_count=unmarked_count,
        baseline_count=baseline_count,
        collection_exit_code=exit_code,
        hard_fail=hard_fail,
        should_fail=should_fail,
        reason=reason,
    )


def render_summary(verdict: BaselineVerdict) -> str:
    """Render the one-line baseline-tracking summary for logs/step summaries."""
    parts = [
        f"[suite-markers:{verdict.mode}]",
        f"unmarked={verdict.unmarked_count}",
    ]
    if verdict.baseline_count is not None:
        drift = verdict.unmarked_count - verdict.baseline_count
        parts.append(f"baseline={verdict.baseline_count}")
        parts.append(f"drift={drift:+d}")
    parts.append(
        f"hard_fail_collection_errors={'true' if verdict.hard_fail else 'false'}"
    )
    parts.append(f"collection_exit_code={verdict.collection_exit_code}")
    parts.append(f"verdict={'fail' if verdict.should_fail else 'pass'}")
    parts.append(f"reason={verdict.reason}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    """Entry point: classify captured collection output; see module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect-output",
        type=Path,
        required=True,
        help="File holding captured `pytest --collect-only` output.",
    )
    parser.add_argument(
        "--pytest-exit-code",
        type=int,
        required=True,
        help="Exit code recorded for the pytest collection run.",
    )
    parser.add_argument(
        "--hard-fail-collection-errors",
        action="store_true",
        help=(
            "Arm the hard-fail flip: collection errors fail this script. "
            "Also enabled by UD_HARD_FAIL_COLLECTION_ERRORS=1."
        ),
    )
    parser.add_argument(
        "--baseline-path",
        type=Path,
        default=None,
        help="Optional suite-marker baseline JSON to report drift against.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to write the verdict as JSON.",
    )
    args = parser.parse_args(argv)

    hard_fail = bool(args.hard_fail_collection_errors) or collection_errors_hard_fail()
    try:
        output = args.collect_output.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        sys.stderr.write(f"Suite-marker baseline tracking FAILED: {exc}\n")
        return 2
    try:
        unmarked_count = parse_report_only_count(output)
    except ValueError:
        # conftest only prints the report-only line when the count is
        # non-zero, so a clean collection may legitimately omit it. A
        # failed collection without the line still hard-fails when armed.
        if args.pytest_exit_code == 0 or hard_fail:
            unmarked_count = 0
        else:
            sys.stderr.write(
                "Suite-marker baseline tracking FAILED: no "
                "[suite-markers:report-only] line and the hard-fail flip "
                "is not armed\n"
            )
            return 2
    try:
        baseline_count = (
            load_baseline_count(args.baseline_path)
            if args.baseline_path is not None
            else None
        )
        verdict = classify_collection(
            exit_code=args.pytest_exit_code,
            unmarked_count=unmarked_count,
            hard_fail=hard_fail,
            baseline_count=baseline_count,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Suite-marker baseline tracking FAILED: {exc}\n")
        return 2

    print(render_summary(verdict))
    if args.json_output is not None:
        args.json_output.write_text(
            json.dumps(dataclasses.asdict(verdict), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 1 if verdict.should_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
