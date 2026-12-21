#!/usr/bin/env python3
"""Decide whether a heavy coverage shard produced a *qualifying* outcome (#16701).

The weekly heavy run was masking two independent failures:

* ``python -m pytest ... || true`` turned a shard that aborted inside
  ``mujoco.Renderer`` (shell exit 134, no JUnit, no coverage data) into a green
  step, and the only visible symptom was a misleading
  ``No files were found with the provided path`` from the upload step;
* ``--continue-on-collection-errors`` let a shard whose modules never imported
  (the 67 ``PyQt6.QtTest`` / ``PyQt6.QtSvg`` collection errors) report success.

Five outcomes are nonqualifying, each reported under its own code so a red lane
names its cause:

``collection_failed``     a module failed to import/collect
``process_crashed``       the interpreter died (signal, interrupt, or no JUnit)
``no_tests_selected``     no case *executed* — selected-but-skipped work does not
                          count, so an all-skipped shard fails here
``incomplete_coverage``   coverage data, a declared source root, or a named shard
                          data file is missing or empty
``missing_evidence``      a node the caller declared as required proof never
                          executed (e.g. the pinned ``mujoco.Renderer`` case)

Plain test failures are nonqualifying too (``test_failure``); the exit status of
pytest is never discarded here.

A shard therefore *qualifies* only when the session ended normally, at least
``--min-tests`` cases actually executed rather than skipped, every
``--require-executed`` pattern matched an executed case, no case failed or
errored, and the coverage data file is present and non-empty. Anything less
fails closed.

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
MISSING_EVIDENCE = "missing_evidence"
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
    executed_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Outcome:
    """A qualifying/nonqualifying decision with the reasons that produced it."""

    qualifying: bool
    reasons: tuple[str, ...] = ()
    tests: int = 0
    skipped: int = 0
    executed: int = 0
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


def _case_id(case: ET.Element) -> str:
    """``classname::name`` of a ``testcase`` element."""
    return f"{case.get('classname', '')}::{case.get('name', '')}"


def read_junit_counts(junit_path: Path) -> JunitCounts:
    """Sum case counts across every ``testsuite`` element in the report.

    pytest writes ``tests``/``errors``/``failures`` attributes only when a
    session finished normally, so the attributes are cross-checked against the
    ``testcase`` elements and the larger figure wins: a report truncated by a
    crash then reports zero cases instead of a plausible-looking total.

    ``executed_ids`` lists the cases that reached the call phase — a
    ``<skipped>`` child is not execution — and is the only positive evidence a
    shard can offer that a named node really ran.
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
    skipped_cases = [case for case in cases if case.find("skipped") is not None]
    executed_ids = tuple(
        _case_id(case) for case in cases if case.find("skipped") is None
    )
    if not suites:
        return JunitCounts(
            tests=len(cases),
            skipped=len(skipped_cases),
            collection_errors=collection_errors,
            executed_ids=executed_ids,
        )
    return JunitCounts(
        tests=max(sum(_int_attr(s, "tests") for s in suites), len(cases)),
        errors=max(sum(_int_attr(s, "errors") for s in suites), collection_errors),
        failures=sum(_int_attr(s, "failures") for s in suites),
        skipped=max(sum(_int_attr(s, "skipped") for s in suites), len(skipped_cases)),
        collection_errors=collection_errors,
        executed_ids=executed_ids,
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


def _data_is_missing_or_empty(path: Path) -> bool:
    """One predicate for "this coverage artefact cannot be trusted"."""
    return not path.is_file() or path.stat().st_size == 0


def _crash_findings(
    pytest_exit_code: int, junit_present: bool, log_text: str | None
) -> tuple[str | None, str]:
    """The crash reason for a session, or None when the exit shape is normal."""
    if _is_signal_exit(pytest_exit_code):
        signum = (
            -pytest_exit_code
            if pytest_exit_code < 0
            else pytest_exit_code - _SIGNAL_EXIT_FLOOR
        )
        return (
            PROCESS_CRASHED,
            f"pytest died on signal {signum} "
            "(a MuJoCo Renderer abort exits 134 / SIGABRT)",
        )
    if pytest_exit_code in _CRASH_EXIT_CODES:
        return (
            PROCESS_CRASHED,
            f"pytest exit code {pytest_exit_code} means no normal session end",
        )
    if not junit_present:
        return (
            PROCESS_CRASHED,
            "no JUnit report was written, so nothing can be claimed about the run",
        )
    if _looks_like_crash(log_text):
        return PROCESS_CRASHED, "crash marker found in the captured output"
    return None, ""


def _selection_findings(
    counts: JunitCounts,
    *,
    junit_present: bool,
    pytest_exit_code: int,
    min_tests: int,
    require_executed: Sequence[str],
) -> tuple[list[str], list[str], int]:
    """The ``no_tests_selected`` / ``missing_evidence`` findings and the count.

    Skipped cases are subtracted before the floor is applied: pytest exits ``0``
    for a session in which everything skipped, and that is not a shard that
    measured anything.
    """
    reasons: list[str] = []
    details: list[str] = []
    executed = max(counts.tests - counts.skipped, 0) if junit_present else 0
    if pytest_exit_code == _NO_TESTS_COLLECTED or (
        junit_present and executed < min_tests
    ):
        reasons.append(NO_TESTS_SELECTED)
        details.append(
            f"executed {executed} of {counts.tests} selected case(s) "
            f"({counts.skipped} skipped), minimum qualifying is {min_tests} executed"
        )
    if junit_present:
        unmet = [
            pattern
            for pattern in require_executed
            if not any(pattern in case_id for case_id in counts.executed_ids)
        ]
        if unmet:
            reasons.append(MISSING_EVIDENCE)
            details.append(
                "no executed case matches: "
                + ", ".join(unmet)
                + f" ({len(counts.executed_ids)} case(s) executed, "
                f"{counts.skipped} skipped)"
            )
    return reasons, details, executed


def classify_shard(
    *,
    junit_path: Path | None,
    pytest_exit_code: int,
    coverage_file: Path | None = None,
    log_text: str | None = None,
    min_tests: int = 1,
    require_executed: Sequence[str] = (),
) -> Outcome:
    """Return the qualifying decision for one shard run.

    ``min_tests`` is the floor of *executed* cases a shard must reach to count —
    selected-but-skipped cases are subtracted, because a shard that skipped the
    work it exists to measure proved nothing. ``require_executed`` names node
    patterns (substring of ``classname::name``) that must appear among the
    executed cases; an unmet pattern is ``missing_evidence``, never a pass.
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

    crash, crash_detail = _crash_findings(pytest_exit_code, junit_present, log_text)
    if crash is not None:
        reasons.append(crash)
        details.append(crash_detail)

    if junit_present and counts.collection_errors:
        reasons.append(COLLECTION_FAILED)
        details.append(
            f"{counts.collection_errors} module(s) failed to collect "
            "(check for a missing PyQt6.QtTest / PyQt6.QtSvg headless GUI stack)"
        )
    if junit_present and counts.errors and not counts.collection_errors:
        reasons.append(COLLECTION_FAILED)
        details.append(f"{counts.errors} error(s) reported outside the test call phase")
    selection_reasons, selection_details, executed = _selection_findings(
        counts,
        junit_present=junit_present,
        pytest_exit_code=pytest_exit_code,
        min_tests=min_tests,
        require_executed=require_executed,
    )
    reasons.extend(selection_reasons)
    details.extend(selection_details)
    if junit_present and counts.failures:
        reasons.append(TEST_FAILURE)
        details.append(f"{counts.failures} test(s) failed")

    if coverage_file is not None and _data_is_missing_or_empty(coverage_file):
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
        skipped=counts.skipped,
        executed=executed,
        collection_errors=counts.collection_errors,
        details=tuple(details),
    )


def classify_coverage_shard_files(
    *, shard_dir: Path, required_files: Sequence[str]
) -> Outcome:
    """Require every named shard data file before anything is combined.

    A directory-level presence test cannot see a partial input set: ``coverage
    combine`` merges whatever arrived and the report looks complete. Each file
    must exist and be non-empty, so a shard that died before saving coverage is
    refused here rather than silently shrinking the denominator.
    """
    if not shard_dir.is_dir():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"shard directory {shard_dir} does not exist",),
        )
    absent = [
        name for name in required_files if _data_is_missing_or_empty(shard_dir / name)
    ]
    if absent:
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(
                f"{len(required_files) - len(absent)}/{len(required_files)} declared "
                f"shard data file(s) present under {shard_dir}; missing or empty: "
                + ", ".join(absent),
            ),
        )
    return Outcome(
        qualifying=True,
        details=(
            f"all {len(required_files)} declared shard data file(s) present under "
            f"{shard_dir}",
        ),
    )


def _root_measured(path: str, root: str) -> bool:
    """Whether a report key lies under ``root``, relative or absolute.

    ``coverage json`` keys files by the name pytest-cov stored, which is absolute
    on a runner, so a ``startswith("src/api")`` test reported every declared root as
    unmeasured on a report that had just measured 120,030 statements across exactly
    those roots (#16701). Anchoring with a leading ``/`` keeps ``src/api`` from
    matching a sibling such as ``src/apidocs``.
    """
    if not root:
        return False
    anchored = f"{root.rstrip('/')}/"
    if path == root or path.startswith(anchored):
        return True
    return f"/{anchored}" in f"/{path}"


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
        if not any(_root_measured(path, root) for path in measured)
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
            f"{label}: qualifying ({outcome.executed} executed of {outcome.tests} "
            f"selected, {outcome.skipped} skipped)"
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
    parser.add_argument(
        "--require-executed",
        action="append",
        default=[],
        help="Node pattern that must appear among the executed cases "
        "(repeatable); unmet means missing_evidence",
    )
    parser.add_argument("--coverage-json", type=Path, default=None)
    parser.add_argument(
        "--required-root",
        action="append",
        default=[],
        help="Source root that must appear in the combined coverage report",
    )
    parser.add_argument(
        "--coverage-dir",
        type=Path,
        default=None,
        help="Directory holding the downloaded shard data files",
    )
    parser.add_argument(
        "--required-coverage-name",
        action="append",
        default=[],
        help="Shard data file that must exist under --coverage-dir (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.coverage_dir is not None:
        if not args.required_coverage_name:
            print(
                "::error::--coverage-dir needs at least one --required-coverage-name",
                file=sys.stderr,
            )
            return 2
        outcome = classify_coverage_shard_files(
            shard_dir=args.coverage_dir,
            required_files=tuple(args.required_coverage_name),
        )
        _report(args.label, outcome)
        return 0 if outcome.qualifying else 1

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
        require_executed=tuple(args.require_executed),
    )
    _report(args.label, outcome)
    return 0 if outcome.qualifying else 1


if __name__ == "__main__":
    raise SystemExit(main())
