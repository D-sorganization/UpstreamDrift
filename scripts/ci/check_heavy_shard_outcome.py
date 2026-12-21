#!/usr/bin/env python3
"""Decide whether a heavy coverage shard produced a *qualifying* outcome (#16701).

The weekly heavy run was masking two independent failures:

* ``python -m pytest ... || true`` turned a shard that aborted inside
  ``mujoco.Renderer`` (shell exit 134, no JUnit, no coverage data) into a green
  step, and the only visible symptom was a misleading
  ``No files were found with the provided path`` from the upload step;
* ``--continue-on-collection-errors`` let a shard whose modules never imported
  (the 67 ``PyQt6.QtTest`` / ``PyQt6.QtSvg`` collection errors) report success.

Six outcomes are nonqualifying, each reported under its own code so a red lane
names its cause:

``collection_failed``     a module failed to import/collect
``process_crashed``       the interpreter died (signal, interrupt, or no JUnit)
``no_tests_selected``     no case *executed* — selected-but-skipped work does not
                          count, so an all-skipped shard fails here
``incomplete_coverage``   coverage data, a declared source root, a contracted shard
                          member, or the bound checkout root is missing or empty
``missing_evidence``      a node the caller declared as required proof has no
                          *passing* case row (``classname::name``, exact)
``unreadable_artifact``   a shard archive that exists but cannot be opened as
                          coverage data, or opens and carries no measured rows

Plain test failures are nonqualifying too (``test_failure``); the exit status of
pytest is never discarded here.

A shard therefore *qualifies* only when the session ended normally, at least
``--min-tests`` cases actually executed rather than skipped, every
``--require-node`` identity matched a passing case row, no case failed or errored,
and the coverage data file is present and non-empty. Anything less fails closed.

The combine gate adds two more contracts. Shard artifacts are read only from a
fresh staging directory whose expected member set is declared up front
(``--staging-dir`` / ``--expected-shard`` / ``--expect-empty``), and every path
decision is bound to an existing checkout root (``--checkout-root``), so neither
the root matching nor the coverage denominator can shift with the working
directory (#16701).

Exit codes: ``0`` qualifying, ``1`` nonqualifying, ``2`` the guard itself could
not be run (bad arguments / unreadable input).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import defusedxml.ElementTree as ET
from xml.etree.ElementTree import Element  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - typing only; parsing is defused

COLLECTION_FAILED = "collection_failed"
PROCESS_CRASHED = "process_crashed"
NO_TESTS_SELECTED = "no_tests_selected"
INCOMPLETE_COVERAGE = "incomplete_coverage"
MISSING_EVIDENCE = "missing_evidence"
UNREADABLE_ARTIFACT = "unreadable_artifact"
AGGREGATE_BELOW_FLOOR = "aggregate_below_floor"
TEST_FAILURE = "test_failure"

# The one naming rule a shard job and the combine gate share: a shard called
# ``api`` produces these three artefacts, and the combine gate refuses the input set
# unless all three arrived (#16701).
SHARD_COVERAGE_DIR = ".coverage_shards"
DEFAULT_ARTIFACT_PREFIX = "coverage-shard-"


def shard_data_member(shard: str) -> str:
    """Path of the coverage data file a shard writes, inside its own artifact."""
    return f"{SHARD_COVERAGE_DIR}/.coverage.{shard}"


def shard_members(shard: str) -> tuple[str, ...]:
    """The exact member set one shard artifact is contracted to carry."""
    return (
        shard_data_member(shard),
        f"coverage_junit_{shard}.xml",
        f"coverage_output_{shard}.log",
    )


def _combined_data_name(shard: str) -> str:
    """Name the verified data file is staged under for ``coverage combine``."""
    return f".coverage.{shard}"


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
    passed_ids: tuple[str, ...] = ()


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


@dataclass(frozen=True)
class AggregateFloor:
    """The aggregate coverage floor, read from the file that declares it."""

    percent: float
    source: str


def _case_children(case: Element) -> frozenset[str]:
    """Result kinds recorded on a ``testcase`` element."""
    return frozenset(child.tag for child in case)


def _case_identity(case: Element) -> str:
    """The canonical JUnit identity of a case: ``classname::name``.

    This is the identity, not a pattern: an executed case that merely *contains* the
    required text does not satisfy it, so the required set cannot drift as the suite
    grows (#16701).
    """
    return f"{case.get('classname', '')}::{case.get('name', '')}"


def _int_attr(node: Element, name: str) -> int:
    raw = node.get(name)
    if raw is None:
        return 0
    try:
        return int(raw)
    except ValueError:
        return 0


# A case row with one of these children did not pass, so it proves nothing as
# required evidence (#16701).
_NON_PASSING_RESULTS = frozenset({"skipped", "failure", "error"})


def read_junit_counts(junit_path: Path) -> JunitCounts:
    """Sum case counts across every ``testsuite`` element in the report.

    pytest writes ``tests``/``errors``/``failures`` attributes only when a
    session finished normally, so the attributes are cross-checked against the
    ``testcase`` elements and the larger figure wins: a report truncated by a
    crash then reports zero cases instead of a plausible-looking total.

    ``executed_ids`` lists the cases that reached the call phase — a
    ``<skipped>`` child is not execution. ``passed_ids`` is stricter: a case counts
    as evidence only when it carries no ``skipped``, ``failure`` or ``error`` child,
    so a required renderer node cannot be satisfied by a row that ran and lost
    (#16701).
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
    skipped_cases = [case for case in cases if "skipped" in _case_children(case)]
    executed_ids = tuple(
        _case_identity(case) for case in cases if "skipped" not in _case_children(case)
    )
    passed_ids = tuple(
        _case_identity(case)
        for case in cases
        if not _case_children(case) & _NON_PASSING_RESULTS
    )
    failure_cases = sum(1 for case in cases if "failure" in _case_children(case))
    error_cases = sum(1 for case in cases if "error" in _case_children(case))
    if not suites:
        return JunitCounts(
            tests=len(cases),
            errors=error_cases,
            failures=failure_cases,
            skipped=len(skipped_cases),
            collection_errors=collection_errors,
            executed_ids=executed_ids,
            passed_ids=passed_ids,
        )
    return JunitCounts(
        tests=max(sum(_int_attr(s, "tests") for s in suites), len(cases)),
        errors=max(sum(_int_attr(s, "errors") for s in suites), error_cases),
        failures=max(sum(_int_attr(s, "failures") for s in suites), failure_cases),
        skipped=max(sum(_int_attr(s, "skipped") for s in suites), len(skipped_cases)),
        collection_errors=collection_errors,
        executed_ids=executed_ids,
        passed_ids=passed_ids,
    )


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Validate an integer input, rejecting bool and non-finite floats.

    ``bool`` is an ``int`` subclass, so ``True`` would otherwise pass as exit
    code 1; NaN/inf arrive as floats and fail the type check outright.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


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
    require_nodes: Sequence[str],
) -> tuple[list[str], list[str], int]:
    """The ``no_tests_selected`` / ``missing_evidence`` findings and the count.

    Skipped cases are subtracted before the floor is applied: pytest exits ``0``
    for a session in which everything skipped, and that is not a shard that
    measured anything. A required node is satisfied only by an exact
    ``classname::name`` row that passed.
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
        unmet = [node for node in require_nodes if node not in counts.passed_ids]
        if unmet:
            reasons.append(MISSING_EVIDENCE)
            details.append(
                "no passing case row for: "
                + ", ".join(unmet)
                + f" ({len(counts.passed_ids)} passing case(s) of "
                f"{len(counts.executed_ids)} executed, {counts.skipped} skipped)"
            )
    return reasons, details, executed


def classify_shard(
    *,
    junit_path: Path | None,
    pytest_exit_code: int,
    coverage_file: Path | None = None,
    log_text: str | None = None,
    min_tests: int = 1,
    require_nodes: Sequence[str] = (),
) -> Outcome:
    """Return the qualifying decision for one shard run.

    ``min_tests`` is the floor of *executed* cases a shard must reach to count —
    selected-but-skipped cases are subtracted, because a shard that skipped the
    work it exists to measure proved nothing. ``require_nodes`` names canonical
    ``classname::name`` identities that must appear among the *passing* case rows;
    an unmet identity is ``missing_evidence``, never a pass.
    """
    pytest_exit_code = _require_int("pytest_exit_code", pytest_exit_code)
    if not -128 <= pytest_exit_code <= 255:
        raise ValueError(f"pytest_exit_code out of range: {pytest_exit_code}")
    min_tests = _require_int("min_tests", min_tests, minimum=0)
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
        require_nodes=require_nodes,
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


def _contribution(data_file: Path) -> tuple[int, int, str]:
    """Read (measured files, hit rows, verdict) out of one shard's coverage archive.

    Presence and size cannot tell a shard that measured 40 000 statements from one
    that wrote an empty or truncated database, yet both combine into a report that
    looks complete. Opening the archive read-only and counting rows is the only
    per-shard proof that it contributed anything (#16701).

    ``coverage`` stores its data as SQLite with a ``file`` table; the hit table is
    ``line_bits`` on coverage 7.18 and ``line`` on older releases, so whichever is
    present is counted.
    """
    try:
        conn = sqlite3.connect(f"file:{data_file}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return 0, 0, f"cannot be opened ({exc})"
    try:
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        except sqlite3.DatabaseError as exc:
            return 0, 0, f"is not a coverage database ({exc})"
        if "file" not in tables:
            return 0, 0, "has no 'file' table, so it was never written by coverage"
        measured = conn.execute("SELECT COUNT(*) FROM file").fetchone()[0]
        hits = 0
        # One fixed literal per allowlisted hit table: no name — this tuple's or a
        # hostile one inside the database — is ever interpolated into SQL, so an
        # unknown table is skipped rather than executed (#16701, Bandit B608).
        for table, count_query in (
            ("line_bits", "SELECT COUNT(*) FROM line_bits"),
            ("line", "SELECT COUNT(*) FROM line"),
            ("arc", "SELECT COUNT(*) FROM arc"),
        ):
            if table in tables:
                hits += conn.execute(count_query).fetchone()[0]
        return measured, hits, ""
    finally:
        conn.close()


def _expect_empty_outcome(staging_dir: Path) -> Outcome:
    """Freshness verdict for --expect-empty, checked before any download."""
    if not staging_dir.exists():
        return Outcome(
            qualifying=True,
            details=(f"{staging_dir.name} does not exist yet: nothing to contaminate",),
        )
    if not staging_dir.is_dir():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"{staging_dir} exists and is not a directory",),
        )
    leftover = sorted(p.name for p in staging_dir.iterdir())
    if leftover:
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(
                f"{staging_dir.name} is not fresh, refusing to combine over it: "
                + ", ".join(leftover[:10]),
            ),
        )
    return Outcome(qualifying=True, details=(f"{staging_dir.name} is empty and fresh",))


def _staging_arrival_outcome(
    staging_dir: Path, shards: Sequence[str], artifact_prefix: str
) -> Outcome | None:
    """None when the arrived artifact dirs are exactly the declared shards."""
    if not shards:
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=("no shard was declared, so nothing could be required",),
        )
    if not staging_dir.is_dir():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"staging directory {staging_dir} does not exist",),
        )
    try:
        arrived = sorted(p.name for p in staging_dir.iterdir())
    except OSError as exc:
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"staging directory {staging_dir} is not readable: {exc}",),
        )
    expected_dirs = [f"{artifact_prefix}{shard}" for shard in shards]
    unexpected = [name for name in arrived if name not in expected_dirs]
    absent = [name for name in expected_dirs if name not in arrived]
    if not unexpected and not absent:
        return None
    notes: list[str] = []
    if absent:
        notes.append("no artifact directory: " + ", ".join(absent))
    if unexpected:
        notes.append("unexpected artifact directory: " + ", ".join(unexpected))
    return Outcome(
        qualifying=False,
        reasons=(INCOMPLETE_COVERAGE,),
        details=("; ".join(notes),),
    )


def _verify_staged_shard(
    root: Path, shard: str, artifact_prefix: str
) -> tuple[str, str | None, tuple[Path, str] | None]:
    """Return (detail, reason, staged) for one shard artifact directory."""
    members = shard_members(shard)
    missing = [m for m in members if _data_is_missing_or_empty(root / m)]
    label = f"{artifact_prefix}{shard}"
    if missing:
        return (
            f"{label}: {len(members) - len(missing)}/{len(members)} contracted "
            f"member(s) arrived; missing or empty: " + ", ".join(missing),
            INCOMPLETE_COVERAGE,
            None,
        )
    data_file = root / shard_data_member(shard)
    measured, hits, error = _contribution(data_file)
    if error:
        return (
            f"{label}: {shard_data_member(shard)} {error}",
            UNREADABLE_ARTIFACT,
            None,
        )
    if measured < 1 or hits < 1:
        return (
            f"{label}: .coverage.{shard} carries no measured rows "
            f"({measured} file row(s), {hits} hit row(s))",
            UNREADABLE_ARTIFACT,
            None,
        )
    detail = (
        f"{label}: {len(members)}/{len(members)} member(s), "
        f".coverage.{shard} contributed {measured} measured file(s) and "
        f"{hits} hit row(s)"
    )
    return detail, None, (data_file, _combined_data_name(shard))


def _stage_verified_shards(
    combine_dir: Path, staged: list[tuple[Path, str]]
) -> str | None:
    """Copy verified files into a fresh combine dir; return refusal detail."""
    if combine_dir.exists() and any(combine_dir.iterdir()):
        return (
            f"combine directory {combine_dir} is not fresh; refusing to mix "
            "verified shards with unknown data"
        )
    combine_dir.mkdir(parents=True, exist_ok=True)
    for source, name in staged:
        shutil.copyfile(source, combine_dir / name)
    return None


def classify_staged_shards(
    *,
    staging_dir: Path,
    shards: Sequence[str],
    artifact_prefix: str = DEFAULT_ARTIFACT_PREFIX,
    expect_empty: bool = False,
    combine_dir: Path | None = None,
) -> Outcome:
    """Verify the combine input set from its declared shape, then stage it.

    Preconditions: ``staging_dir`` is the directory the shard artifacts were
    downloaded into, one subdirectory per artifact; ``shards`` is the *exact* set of
    shards the run must contain, so the expectation exists before a byte is read.

    Postconditions: with ``expect_empty`` the call only asserts the directory is
    absent or empty — that is the freshness contract checked BEFORE the download,
    because combining over a directory that already holds data merges rows from a run
    this job never produced. Otherwise each shard must be present as a readable,
    non-empty directory carrying every contracted member, and its coverage archive
    must open and carry at least one measured file and one hit row; a
    ``combine_dir`` is populated only after all shards pass, so ``coverage combine``
    can never see an unverified file.

    Failure modes: absent/unreadable shard directory, absent shard, unexpected
    artifact directory, missing or empty member → ``incomplete_coverage``; an archive
    that is not coverage data or measures nothing → ``unreadable_artifact``.
    """
    if expect_empty:
        return _expect_empty_outcome(staging_dir)
    arrival = _staging_arrival_outcome(staging_dir, shards, artifact_prefix)
    if arrival is not None:
        return arrival
    details: list[str] = []
    reasons: list[str] = []
    staged: list[tuple[Path, str]] = []
    for shard in shards:
        root = staging_dir / f"{artifact_prefix}{shard}"
        detail, reason, verified = _verify_staged_shard(root, shard, artifact_prefix)
        details.append(detail)
        if reason is not None:
            reasons.append(reason)
        if verified is not None:
            staged.append(verified)
    if reasons:
        return Outcome(qualifying=False, reasons=tuple(reasons), details=tuple(details))
    if combine_dir is not None:
        refusal = _stage_verified_shards(combine_dir, staged)
        if refusal is not None:
            return Outcome(
                qualifying=False,
                reasons=(INCOMPLETE_COVERAGE,),
                details=(refusal,),
            )
        details.append(
            f"staged {len(staged)} verified data file(s) into {combine_dir.name}/"
        )
    return Outcome(qualifying=True, details=tuple(details))


def _lies_under(path: str, root: str) -> bool:
    """Whether a checkout-relative report key sits under root at a segment boundary.

    Anchoring on a segment keeps 'src/api' from matching a sibling such as
    'src/apidocs'. The keys reaching this predicate are already bound to the checkout
    root, so no absolute-path leniency belongs here (#16701).
    """
    if not root:
        return False
    anchored = root.rstrip("/")
    return path == anchored or path.startswith(anchored + "/")


def read_pyproject_fail_under(pyproject_path: Path) -> AggregateFloor:
    """Read the aggregate coverage floor from the file that declares it.

    The number comes from ``pyproject.toml`` rather than a literal in the gate, so the
    report always names the floor its denominator was agreed against (#16701).
    """
    text = pyproject_path.read_text(encoding="utf-8")
    match = re.search(r"^\s*fail_under\s*=\s*([0-9]+(?:\.[0-9]+)?)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"no fail_under declared in {pyproject_path}")
    return AggregateFloor(float(match.group(1)), str(pyproject_path))


def _bound_key(raw: str, checkout_root: Path) -> str | None:
    """The report key made relative to ``checkout_root``, or None if it is foreign.

    ``coverage json`` keys files by the name pytest-cov stored: absolute on a runner,
    relative when the report was written from the checkout. Both spellings resolve to
    one tree here, and a key that resolves outside ``checkout_root`` is refused rather
    than matched — otherwise a sibling checkout satisfies the root test while the
    denominator quietly belongs to that other tree (#16701).
    """
    candidate = Path(str(raw).replace("\\", "/"))
    try:
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (checkout_root / candidate).resolve()
        )
        return resolved.relative_to(checkout_root).as_posix()
    except (ValueError, OSError):
        return None


def _aggregate_findings(
    *,
    total: object,
    statements: object,
    pyproject_path: Path | None,
    aggregate_policy: dict[str, object] | None,
) -> tuple[list[str], list[str]]:
    """Aggregate receipt detail and reasons for the combined report."""
    if pyproject_path is None:
        return [], []
    floor = read_pyproject_fail_under(pyproject_path)
    numeric = (
        total
        if isinstance(total, (int, float)) and not isinstance(total, bool)
        else None
    )
    measured = f"{numeric:.2f}%" if numeric is not None else "unknown"
    enforced = bool((aggregate_policy or {}).get("enforced", False))
    declared_in = str(
        (aggregate_policy or {}).get("declared_in", "combined_report_aggregate")
    )
    state = (
        "ENFORCED here"
        if enforced
        else "NOT ENFORCED on this denominator by design; policy: "
        + declared_in
        + "; enforced in "
        + str((aggregate_policy or {}).get("enforced_where", "the full-suite lane"))
    )
    detail = (
        f"aggregate coverage {measured} over {statements} statement(s) against "
        f"{floor.source} fail_under = {floor.percent:g}: {state}"
    )
    reasons = (
        [AGGREGATE_BELOW_FLOOR]
        if enforced and numeric is not None and numeric < floor.percent
        else []
    )
    return [detail], reasons


def classify_combined_coverage(
    *,
    coverage_json_path: Path,
    required_roots: Sequence[str],
    checkout_root: Path,
    pyproject_path: Path | None = None,
    aggregate_policy: dict[str, object] | None = None,
) -> Outcome:
    """Reject a combined report that lost a root, or belongs to another tree.

    Every path decision is made after resolving the key against ``checkout_root``,
    which is verified to exist and to contain each declared root, so the gate cannot
    be pointed at an arbitrary working directory. When ``pyproject_path`` is given the
    report also carries the aggregate receipt — the measured total, the declared
    ``fail_under``, its source and its enforcement state — and
    ``aggregate_policy['enforced']`` decides whether that floor reddens the job.
    """
    if not coverage_json_path.is_file():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"{coverage_json_path.name} was not produced by `coverage json`",),
        )
    root = Path(checkout_root)
    if not root.is_dir():
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(f"checkout root {root} is not a directory",),
        )
    resolved_root = root.resolve()
    absent = [r for r in required_roots if not (resolved_root / r).is_dir()]
    if absent:
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE,),
            details=(
                f"declared root(s) {', '.join(absent)} does not exist under the bound "
                f"checkout root {resolved_root}, so this is not the tree the report "
                "was measured on",
            ),
        )

    payload = json.loads(coverage_json_path.read_text(encoding="utf-8"))
    raw_keys = {str(name) for name in payload.get("files", {})}
    bound = sorted(
        key
        for key in (_bound_key(raw, resolved_root) for raw in raw_keys)
        if key is not None
    )
    unbound = sorted(raw for raw in raw_keys if _bound_key(raw, resolved_root) is None)
    details: list[str] = []
    reasons: list[str] = []
    totals = payload.get("totals", {})
    total = totals.get("percent_covered") if isinstance(totals, dict) else None
    statements = totals.get("num_statements") if isinstance(totals, dict) else None
    agg_details, agg_reasons = _aggregate_findings(
        total=total,
        statements=statements,
        pyproject_path=pyproject_path,
        aggregate_policy=aggregate_policy,
    )
    details.extend(agg_details)
    reasons.extend(agg_reasons)
    if unbound:
        details.append(
            f"{len(unbound)} unbound measured file(s) lie outside the checkout root "
            f"{resolved_root}; first: {unbound[0]}"
        )
        return Outcome(
            qualifying=False,
            reasons=(INCOMPLETE_COVERAGE, *reasons),
            details=tuple(details),
        )
    if reasons:
        return Outcome(qualifying=False, reasons=tuple(reasons), details=tuple(details))
    missing = [
        root_name
        for root_name in required_roots
        if not any(_lies_under(path, root_name) for path in bound)
    ]
    if missing:
        details.append(
            "no measured file under: "
            + ", ".join(missing)
            + (f" (combined coverage {total:.2f}%)" if isinstance(total, float) else "")
        )
        return Outcome(
            qualifying=False, reasons=(INCOMPLETE_COVERAGE,), details=tuple(details)
        )
    details.append(
        f"{len(bound)} measured file(s) across {len(required_roots)} root(s), all "
        f"bound to {resolved_root}"
    )
    return Outcome(qualifying=True, details=tuple(details))


def _report(label: str, outcome: Outcome) -> None:
    """Print the verdict, and every detail the receipt needs.

    A qualifying outcome still prints all of its details: the combine gate's
    per-shard contribution counts and the aggregate line are the evidence the PR
    body quotes, and a green step that says nothing cannot be re-checked (#16701).
    """
    if outcome.qualifying:
        head = (
            f"{label}: qualifying ({outcome.executed} executed of {outcome.tests} "
            f"selected, {outcome.skipped} skipped)"
            if outcome.tests
            else f"{label}: qualifying"
        )
        print(head)
        for detail in outcome.details:
            print(f"  - {detail}")
        return
    print(
        f"::error::{label} is NONQUALIFYING ({', '.join(outcome.reasons)})",
        file=sys.stderr,
    )
    for detail in outcome.details:
        print(f"  - {detail}", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    """CLI surface for the three gate modes (shard, staging, combined)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="shard")
    parser.add_argument("--junit", type=Path, default=None, help="pytest JUnit XML")
    parser.add_argument("--pytest-exit-code", type=int, default=None)
    parser.add_argument("--coverage-file", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--min-tests", type=int, default=1)
    parser.add_argument(
        "--require-node",
        action="append",
        default=[],
        help="Canonical 'classname::name' identity that must have a passing case row "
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
        "--checkout-root",
        type=Path,
        default=None,
        help="Checkout the report is bound to; required with --coverage-json",
    )
    parser.add_argument(
        "--pyproject-fail-under",
        type=Path,
        default=None,
        help="File declaring the aggregate fail_under floor, reported with its "
        "source and enforcement state",
    )
    parser.add_argument(
        "--aggregate-policy",
        type=Path,
        default=None,
        help="Budget config whose combined_report_aggregate record states whether the "
        "aggregate floor is enforced on this report",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Fresh directory the shard artifacts were downloaded into",
    )
    parser.add_argument(
        "--expected-shard",
        action="append",
        default=[],
        help="Shard whose exact member set must be in the staging dir (repeatable)",
    )
    parser.add_argument(
        "--artifact-prefix",
        default=DEFAULT_ARTIFACT_PREFIX,
        help="Prefix of each shard artifact directory",
    )
    parser.add_argument(
        "--combine-dir",
        type=Path,
        default=None,
        help="Empty directory to stage the verified shard data files into",
    )
    parser.add_argument(
        "--expect-empty",
        action="store_true",
        help="Only assert that --staging-dir is absent or empty (before the download)",
    )
    return parser


def _run_combined_mode(args: argparse.Namespace) -> int:
    """Combined-coverage mode; 2 when its required inputs are missing."""
    if not args.required_root:
        print(
            "::error::--coverage-json needs at least one --required-root",
            file=sys.stderr,
        )
        return 2
    if args.checkout_root is None:
        print(
            "::error::--coverage-json needs --checkout-root, otherwise the root "
            "matching and the denominator follow the working directory (#16701)",
            file=sys.stderr,
        )
        return 2
    policy: dict[str, object] | None = None
    if args.aggregate_policy is not None:
        budget = json.loads(args.aggregate_policy.read_text(encoding="utf-8"))
        record = budget.get("combined_report_aggregate")
        policy = record if isinstance(record, dict) else {}
        policy.setdefault("declared_in", str(args.aggregate_policy))
    outcome = classify_combined_coverage(
        coverage_json_path=args.coverage_json,
        required_roots=tuple(args.required_root),
        checkout_root=args.checkout_root,
        pyproject_path=args.pyproject_fail_under,
        aggregate_policy=policy,
    )
    _report(args.label, outcome)
    return 0 if outcome.qualifying else 1


def _run_shard_mode(args: argparse.Namespace) -> int:
    """Single-shard mode from --junit / --pytest-exit-code."""
    if args.junit is None or args.pytest_exit_code is None:
        print(
            "::error::shard mode needs --junit and --pytest-exit-code "
            "(or --staging-dir / --coverage-json for the combine gate)",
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
        require_nodes=tuple(args.require_node),
    )
    _report(args.label, outcome)
    return 0 if outcome.qualifying else 1


def main(argv: list[str] | None = None) -> int:
    """Return the exit status the workflow asserts on.

    Preconditions: ``argv`` is None (use ``sys.argv[1:]``) or a list of strings.
    Postcondition: ``0`` qualifying, ``1`` nonqualifying, ``2`` unusable input.
    """
    args = _build_parser().parse_args(argv)
    if args.staging_dir is not None:
        outcome = classify_staged_shards(
            staging_dir=args.staging_dir,
            shards=tuple(args.expected_shard),
            artifact_prefix=args.artifact_prefix,
            expect_empty=args.expect_empty,
            combine_dir=args.combine_dir,
        )
        _report(args.label, outcome)
        return 0 if outcome.qualifying else 1
    if args.coverage_json is not None:
        return _run_combined_mode(args)
    return _run_shard_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
