#!/usr/bin/env python3
"""Decide whether a heavy coverage shard produced a *qualifying* outcome (#16701).

The weekly heavy run was masking two independent failures:

* ``python -m pytest ... || true`` turned a shard that aborted inside
  ``mujoco.Renderer`` (shell exit 134, no JUnit, no coverage data) into a green
  step, and the only visible symptom was a misleading
  ``No files were found with the provided path`` from the upload step;
* ``--continue-on-collection-errors`` let a shard whose modules never imported
  (the 67 ``PyQt6.QtTest`` / ``PyQt6.QtSvg`` collection errors) report success.

Four outcomes are nonqualifying, each reported under its own code so a red lane
names its cause:

``collection_failed``     a module failed to import/collect
``process_crashed``       the interpreter died (signal, interrupt, or no JUnit)
``no_tests_selected``     the session ran but selected zero test cases
``incomplete_coverage``   coverage data or a declared source root is missing

Plain test failures are nonqualifying too (``test_failure``); the exit status of
pytest is never discarded here.

Exit codes: ``0`` qualifying, ``1`` nonqualifying, ``2`` the guard itself could
not be run (bad arguments / unreadable input).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

COLLECTION_FAILED = "collection_failed"
PROCESS_CRASHED = "process_crashed"
NO_TESTS_SELECTED = "no_tests_selected"
INCOMPLETE_COVERAGE = "incomplete_coverage"
TEST_FAILURE = "test_failure"

# pytest's documented exit codes. 2/3/4 mean the session never reached a normal
# end (interrupted / internal error / usage error), 5 means nothing was
# collected, and >=128 is death by signal (128 + signum; SIGABRT = 134, which is
# what a MuJoCo Renderer abort produces).
_INTERRUPTED = 2
_INTERNAL_ERROR = 3
_USAGE_ERROR = 4
_NO_TESTS_COLLECTED = 5
_SIGNAL_EXIT_FLOOR = 128
_CRASH_EXIT_CODES = frozenset({_INTERRUPTED, _INTERNAL_ERROR, _USAGE_ERROR})

# faulthandler preamble for an aborting native library, and the shell wrapper's
# own report. Either one is proof the interpreter did not exit on its own.
_CRASH_MARKERS = ("Fatal Python error:", "core dumped")
_COLLECTION_FAILURE_TEXT = "collection failure"


@dataclass(frozen=True)
class JunitCounts:
    """Aggregated case counts from a pytest JUnit XML report."""

    tests: int = 0
    errors: int = 0
    failures: int = 0
    skipped: int = 0
    collection_errors: int = 0


@dataclass(frozen=True)
class Outcome:
    """A qualifying/nonqualifying decision with the reasons that produced it."""

    qualifying: bool
    reasons: tuple[str, ...] = ()
    tests: int = 0
    collection_errors: int = 0
    details: tuple[str, ...] = field(default_factory=tuple)


def _int_attr(node: ET.Element, name: str) -> int:
    raw = node.get(name)
    if raw is None:
        return 0
    try:
        return int(raw)
    except ValueError:
        return 0


def read_junit_counts(junit_path: Path) -> JunitCounts:
    """Sum case counts across every ``testsuite`` element in the report.

    pytest writes ``tests``/``errors``/``failures`` attributes only when a
    session finished normally, so the attributes are cross-checked against the
    ``testcase`` elements and the larger figure wins: a report truncated by a
    crash then reports zero cases instead of a plausible-looking total.
    """
    root = ET.parse(junit_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    cases = list(root.iter("testcase"))
    collection_errors = 0
    for case in cases:
        error = case.find("error")
        if error is None:
            continue
        if _COLLECTION_FAILURE_TEXT in f"{error.get('message', '')} {error.text or ''}":
            collection_errors += 1
    if not suites:
        return JunitCounts(tests=len(cases), collection_errors=collection_errors)
    return JunitCounts(
        tests=max(sum(_int_attr(s, "tests") for s in suites), len(cases)),
        errors=max(sum(_int_attr(s, "errors") for s in suites), collection_errors),
        failures=sum(_int_attr(s, "failures") for s in suites),
        skipped=sum(_int_attr(s, "skipped") for s in suites),
        collection_errors=collection_errors,
    )


def _looks_like_crash(log_text: str | None) -> bool:
    if not log_text:
        return False
    return any(marker in log_text for marker in _CRASH_MARKERS)


def _is_signal_exit(code: int) -> bool:
    """True for a death-by-signal exit status in either reporting convention.

    bash yields ``128 + signum`` (134 for the MuJoCo Renderer SIGABRT) while
    :meth:`subprocess.run` reports the bare negative signal (``-6``), so both
    spellings have to be recognised.
    """
    return code < 0 or code >= _SIGNAL_EXIT_FLOOR


def classify_shard(
    *,
    junit_path: Path | None,
    pytest_exit_code: int,
    coverage_file: Path | None = None,
    log_text: str | None = None,
    min_tests: int = 1,
) -> Outcome:
    """Return the qualifying decision for one shard run.

    ``min_tests`` is the floor of selected cases a shard must reach to count; the
    default of ``1`` is what makes "collected nothing" loud instead of green.
    """
    reasons: list[str] = []
    details: list[str] = []

    junit_present = junit_path is not None and junit_path.is_file()
    counts = JunitCounts()
    if junit_present:
        assert junit_path is not None
        try:
            counts = read_junit_counts(junit_path)
        except ET.ParseError as exc:
            reasons.append(PROCESS_CRASHED)
            details.append(f"JUnit report is not parseable: {exc}")

    if _is_signal_exit(pytest_exit_code):
        reasons.append(PROCESS_CRASHED)
        signum = (
            -pytest_exit_code
            if pytest_exit_code < 0
            else pytest_exit_code - _SIGNAL_EXIT_FLOOR
        )
        details.append(
            f"pytest died on signal {signum} "
            "(a MuJoCo Renderer abort exits 134 / SIGABRT)"
        )
    elif pytest_exit_code in _CRASH_EXIT_CODES:
        reasons.append(PROCESS_CRASHED)
        details.append(
            f"pytest exit code {pytest_exit_code} means no normal session end"
        )
    elif not junit_present:
        reasons.append(PROCESS_CRASHED)
        details.append(
            "no JUnit report was written, so nothing can be claimed about the run"
        )
    elif _looks_like_crash(log_text):
        reasons.append(PROCESS_CRASHED)
        details.append("crash marker found in the captured output")

    if junit_present and counts.collection_errors:
        reasons.append(COLLECTION_FAILED)
        details.append(
            f"{counts.collection_errors} module(s) failed to collect "
            "(check for a missing PyQt6.QtTest / PyQt6.QtSvg headless GUI stack)"
        )
    if junit_present and counts.errors and not counts.collection_errors:
        reasons.append(COLLECTION_FAILED)
        details.append(f"{counts.errors} error(s) reported outside the test call phase")
    if pytest_exit_code == _NO_TESTS_COLLECTED or (
        junit_present and counts.tests < min_tests
    ):
        reasons.append(NO_TESTS_SELECTED)
        details.append(
            f"selected {counts.tests} test case(s), minimum qualifying is {min_tests}"
        )
    if junit_present and counts.failures:
        reasons.append(TEST_FAILURE)
        details.append(f"{counts.failures} test(s) failed")

    if coverage_file is not None and (
        not coverage_file.is_file() or coverage_file.stat().st_size == 0
    ):
        reasons.append(INCOMPLETE_COVERAGE)
        details.append(
            f"coverage data file {coverage_file.name} is missing or empty; "
            "pytest-cov cannot save data after an interrupted session"
        )

    if pytest_exit_code != 0 and not reasons:
        reasons.append(TEST_FAILURE)
        details.append(f"pytest exit code {pytest_exit_code} is nonzero")

    unique = tuple(dict.fromkeys(reasons))
    return Outcome(
        qualifying=pytest_exit_code == 0 and not unique,
        reasons=unique,
        tests=counts.tests,
        collection_errors=counts.collection_errors,
        details=tuple(details),
    )


def classify_combined_coverage(
    *, coverage_json_path: Path, required_roots: Sequence[str]
) -> Outcome:
    """Reject a combined report that lost a whole declared source root."""
    details: list[str] = []
    if not coverage_json_path.is_file():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"{coverage_json_path.name} was not produced by `coverage json`",),
        )
    payload = json.loads(coverage_json_path.read_text(encoding="utf-8"))
    measured = {str(name).replace("\\", "/") for name in payload.get("files", {})}
    missing = [
        root
        for root in required_roots
        if not any(
            path == root or path.startswith(f"{root.rstrip('/')}/") for path in measured
        )
    ]
    total = payload.get("totals", {}).get("percent_covered")
    if missing:
        details.append(
            "no measured file under: "
            + ", ".join(missing)
            + (f" (combined coverage {total:.2f}%)" if isinstance(total, float) else "")
        )
        return Outcome(
            qualifying=False, reasons=(INCOMPLETE_COVERAGE,), details=tuple(details)
        )
    return Outcome(
        qualifying=True,
        details=(
            f"{len(measured)} measured file(s) across {len(required_roots)} root(s)",
        ),
    )


def _report(label: str, outcome: Outcome) -> None:
    if outcome.qualifying:
        head = (
            f"{label}: qualifying ({outcome.tests} test case(s))"
            if outcome.tests
            else f"{label}: qualifying"
        )
        print(head + (f" — {outcome.details[0]}" if outcome.details else ""))
        return
    print(
        f"::error::{label} is NONQUALIFYING ({', '.join(outcome.reasons)})",
        file=sys.stderr,
    )
    for detail in outcome.details:
        print(f"  - {detail}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Return the exit status the workflow asserts on.

    Preconditions: ``argv`` is None (use ``sys.argv[1:]``) or a list of strings.
    Postcondition: ``0`` qualifying, ``1`` nonqualifying, ``2`` unusable input.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="shard")
    parser.add_argument("--junit", type=Path, default=None, help="pytest JUnit XML")
    parser.add_argument("--pytest-exit-code", type=int, default=None)
    parser.add_argument("--coverage-file", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--min-tests", type=int, default=1)
    parser.add_argument("--coverage-json", type=Path, default=None)
    parser.add_argument(
        "--required-root",
        action="append",
        default=[],
        help="Source root that must appear in the combined coverage report",
    )
    args = parser.parse_args(argv)

    if args.coverage_json is not None:
        if not args.required_root:
            print(
                "::error::--coverage-json needs at least one --required-root",
                file=sys.stderr,
            )
            return 2
        outcome = classify_combined_coverage(
            coverage_json_path=args.coverage_json,
            required_roots=tuple(args.required_root),
        )
        _report(args.label, outcome)
        return 0 if outcome.qualifying else 1

    if args.junit is None or args.pytest_exit_code is None:
        print(
            "::error::shard mode needs --junit and --pytest-exit-code "
            "(or use --coverage-json for the combine gate)",
            file=sys.stderr,
        )
        return 2

    log_text = (
        args.log_file.read_text(encoding="utf-8", errors="replace")
        if args.log_file is not None and args.log_file.is_file()
        else None
    )
    outcome = classify_shard(
        junit_path=args.junit if args.junit.is_file() else None,
        pytest_exit_code=args.pytest_exit_code,
        coverage_file=args.coverage_file,
        log_text=log_text,
        min_tests=args.min_tests,
    )
    _report(args.label, outcome)
    return 0 if outcome.qualifying else 1


if __name__ == "__main__":
    raise SystemExit(main())
