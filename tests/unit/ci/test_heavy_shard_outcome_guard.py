"""Heavy-shard qualifying-outcome guard (#16701).

The Dec 20 2026 weekly heavy run (50568960667) was red for two reasons that the
workflow could not report, and green for one it should never have been:

* the coverage shards ran ``python -m pytest ... || true``, so a shard whose
  ``requires_gl`` tests aborted the interpreter inside ``mujoco.Renderer``
  (exit 134, no JUnit, no coverage file) was recorded as a passing step;
* ``Combine Coverage and Ratchet Gate`` was therefore *skipped*, i.e. the
  coverage ratchet silently stopped being evaluated while the run still showed
  three green shards;
* ``--continue-on-collection-errors`` let a shard that collected nothing report
  success at all.

Every check here is a static/fixture check: it never runs the heavy suites, so
it is cheap enough for the standard lane and it fails against main's masking.

Deliberately not asserted: per-shard parity between the report's case set and a
manifest of nodes collected under ``pytest --collect-only`` (#17011). The only
manifest that exists before a shard runs is the nine-identity ``requires_gl`` set,
and ``--require-node`` already reddens the worker when one of those rows is absent
from the report, so parity would re-state a check that is already there. The matrix
shards have no such manifest, and a fixed collected-*count* floor cannot stand in
for one: the row count moves with the installed optional engines — the GL worker's
own report (run 50777975578) is 9 pinned cases plus 19 optional-engine module rows,
per ``_renderer_junit``. A parity check that a shard cannot satisfy by installing
one more engine needs a tree-derived manifest, which is a separate change from
tightening the assertions in this module.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from types import ModuleType
from typing import Sequence

import defusedxml.ElementTree as ET
import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "heavy-tests-opt-in.yml"
GUARD_SCRIPT = ROOT / "scripts" / "ci" / "check_heavy_shard_outcome.py"
PYPROJECT = ROOT / "pyproject.toml"

# The outcomes that must never qualify, and the code each one emits.
COLLECTION_FAILED = "collection_failed"
PROCESS_CRASHED = "process_crashed"
NO_TESTS_SELECTED = "no_tests_selected"
INCOMPLETE_COVERAGE = "incomplete_coverage"
MISSING_EVIDENCE = "missing_evidence"
UNREADABLE_ARTIFACT = "unreadable_artifact"
AGGREGATE_BELOW_FLOOR = "aggregate_below_floor"

# The four matrix shards plus the isolated GL renderer worker. The combine gate
# derives each shard's *exact* member set from these names, so the expectation is
# known before a single artefact byte is read (#16701).
SHARD_NAMES = ("api", "shared", "engines", "deploy", "glrender")

# The data file each shard is contracted to leave behind, as it appears inside its
# own artefact directory.
SHARD_DATA_NAMES = tuple(f".coverage_shards/.coverage.{name}" for name in SHARD_NAMES)

# (shard, member) for every contracted member of every shard: the exact input set the
# combine gate declares before it reads anything.
SHARD_MEMBER_PAIRS = tuple(
    (name, member)
    for name in SHARD_NAMES
    for member in (
        f".coverage_shards/.coverage.{name}",
        f"coverage_junit_{name}.xml",
        f"coverage_output_{name}.log",
    )
)

# Where the combine job extracts artefacts, and the fresh directory it hands to
# ``coverage combine``. Neither is the checkout root: merging downloads into ``.``
# lets a shard overwrite tracked files and leaves ``coverage`` searching a tree that
# also holds the repository itself (#16701).
STAGING_DIRNAME = "coverage_staging"
COMBINE_DIRNAME = "coverage_combine"
ARTIFACT_PREFIX = "coverage-shard-"

# The declared source roots whose presence in the combined report is required.
REQUIRED_ROOTS = ("src/api", "src/shared/python", "src/engines", "src/deployment")

RATCHET_SCRIPT = ROOT / "scripts" / "ci" / "package_coverage_ratchet.py"
BUDGET_JSON = ROOT / "scripts" / "config" / "mypy_exclusion_budget.json"


def _load_guard() -> ModuleType:
    """Load the guard script by path.

    Never put ``scripts/`` on ``sys.path``: it holds ``opensim`` and
    ``motion_capture`` packages that would shadow the real ones for every later
    test in this process.
    """
    spec = importlib.util.spec_from_file_location("_heavy_shard_guard", GUARD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # @dataclass resolves stringised annotations through
    # ``sys.modules[cls.__module__]``, so the module has to be registered before
    # it is executed.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(job_id: str) -> list[dict]:
    return _doc()["jobs"][job_id]["steps"]


def _step(name: str, job_id: str) -> dict:
    return next(s for s in _steps(job_id) if s.get("name") == name)


def _run_block(name: str, job_id: str) -> str:
    return str(_step(name, job_id).get("run", ""))


def _job(job_id: str) -> dict:
    return _doc()["jobs"][job_id]


# ---------------------------------------------------------------------------
# The guard itself, driven by real pytest runs on tiny fixture trees.
# ---------------------------------------------------------------------------


def _invoke_pytest(tmp_path: Path, source: str, *args: str) -> tuple[int, Path, Path]:
    """Run pytest on a throwaway module; return (exit, junit path, cov path)."""
    (tmp_path / "test_subject.py").write_text(source, encoding="utf-8")
    junit = tmp_path / "junit.xml"
    cov = tmp_path / ".coverage"
    result = pytester_run(
        tmp_path,
        [
            "-q",
            f"--junit-xml={junit}",
            f"--cov={tmp_path}",
            f"--cov-report=json:{tmp_path / 'coverage.json'}",
            *args,
        ],
    )
    return result.returncode, junit, cov


def pytester_run(tmp_path: Path, args: list[str]):
    import subprocess

    # The merge_group "Run Core Test Suite" step exports
    # COVERAGE_FILE="$RUNNER_TEMP/.coverage" into every step's environment
    # (ci-standard.yml), and coverage prefers that variable over the data file a
    # nested run would otherwise write to its cwd — the shard fixtures then
    # found no .coverage beside them. Pin the child's COVERAGE_FILE to the same
    # per-test directory the assertions read, so the nested run is isolated from
    # any ambient coverage destination (#16701).
    env = dict(os.environ)
    env["COVERAGE_FILE"] = str(tmp_path / ".coverage")
    return subprocess.run(
        [sys.executable, "-m", "pytest", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )


def _outcome(guard: ModuleType, tmp_path: Path, exit_code: int, **kwargs):
    junit = tmp_path / "junit.xml"
    return guard.classify_shard(
        junit_path=junit if junit.exists() else None,
        pytest_exit_code=exit_code,
        coverage_file=kwargs.pop("coverage_file", tmp_path / ".coverage"),
        log_text=kwargs.pop("log_text", None),
        **kwargs,
    )


def test_guard_module_exists_and_is_importable() -> None:
    assert GUARD_SCRIPT.is_file(), f"missing guard script: {GUARD_SCRIPT}"
    guard = _load_guard()
    assert callable(guard.classify_shard)
    assert callable(guard.main)


def test_healthy_shard_qualifies(tmp_path: Path) -> None:
    """A shard that collects, runs and writes coverage must qualify."""
    guard = _load_guard()
    exit_code, junit, cov = _invoke_pytest(tmp_path, "def test_a():\n    assert True\n")
    assert exit_code == 0
    outcome = _outcome(guard, tmp_path, exit_code)
    assert outcome.qualifying, outcome.reasons
    assert outcome.tests == 1


def test_failed_collection_is_nonqualifying(tmp_path: Path) -> None:
    """The 67 pytestqt/PyQt6.QtTest + QtSvg errors must never be green."""
    guard = _load_guard()
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path,
        "import absent_qt_binding_zzz\n\n\ndef test_a():\n    pass\n",
        "--continue-on-collection-errors",
    )
    outcome = _outcome(guard, tmp_path, exit_code)
    assert not outcome.qualifying
    assert COLLECTION_FAILED in outcome.reasons
    assert outcome.collection_errors >= 1


def test_renderer_abort_is_nonqualifying(tmp_path: Path) -> None:
    """A MuJoCo Renderer SIGABRT leaves no JUnit and exit 134.

    This is the exact shape of the Dec 20 engines shard: ``Fatal Python error:
    Aborted`` from ``mujoco/rendering/classic/renderer.py`` line 92, shell exit
    134, and no ``.coverage.engines`` file at all.
    """
    guard = _load_guard()
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path,
        "import os, signal\n\n\ndef test_abort():\n    os.kill(os.getpid(), signal.SIGABRT)\n",
    )
    # subprocess reports a bare negative signal (-6); bash reports 128 + signum
    # (134). The guard has to accept both spellings.
    # POSIX subprocess reports -6 and bash 134; Windows terminates with 22.
    # Any hard death outside pytest's documented 0-5 codes proves the fixture died.
    assert exit_code not in (0, 1, 2, 3, 4, 5), "fixture must actually abort"
    outcome = _outcome(
        guard,
        tmp_path,
        exit_code,
        log_text="Fatal Python error: Aborted\n  File "
        '"/site-packages/mujoco/rendering/classic/renderer.py", line 92 in __init__\n',
    )
    assert not outcome.qualifying
    assert PROCESS_CRASHED in outcome.reasons


def test_zero_selected_tests_is_nonqualifying(tmp_path: Path) -> None:
    """pytest exit 5 (nothing deselected in) must not pass as success."""
    guard = _load_guard()
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path,
        "import pytest\n\n\n@pytest.mark.requires_gl\ndef test_a():\n    pass\n",
        "-m",
        "requires_gl and not requires_gl",
    )
    outcome = _outcome(guard, tmp_path, exit_code)
    assert not outcome.qualifying
    assert NO_TESTS_SELECTED in outcome.reasons
    assert outcome.tests == 0


def test_missing_coverage_data_is_nonqualifying(tmp_path: Path) -> None:
    """pytest-cov skips saving on an interrupt, so no data file means no coverage."""
    guard = _load_guard()
    exit_code, _junit, cov = _invoke_pytest(
        tmp_path, "def test_a():\n    assert True\n"
    )
    cov.unlink(missing_ok=True)
    outcome = _outcome(guard, tmp_path, exit_code)
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons


def _write_forged_junit(tmp_path: Path, *, result_tag: str | None) -> Path:
    child = f'<{result_tag} message="boom"/>' if result_tag else ""
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
        f'<testcase classname="m" name="test_a">{child}</testcase>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    return junit


def test_forged_failure_element_is_nonqualifying(tmp_path: Path) -> None:
    """A <failure> element contradicting testsuite failures=0 must not qualify."""
    guard = _load_guard()
    junit = _write_forged_junit(tmp_path, result_tag="failure")
    cov = tmp_path / ".coverage"
    cov.write_bytes(b"coverage-data")
    outcome = guard.classify_shard(
        junit_path=junit, pytest_exit_code=0, coverage_file=cov
    )
    assert not outcome.qualifying
    assert "test_failure" in outcome.reasons


def test_forged_error_element_is_nonqualifying(tmp_path: Path) -> None:
    """A non-collection <error> element contradicting errors=0 must not qualify."""
    guard = _load_guard()
    junit = _write_forged_junit(tmp_path, result_tag="error")
    cov = tmp_path / ".coverage"
    cov.write_bytes(b"coverage-data")
    outcome = guard.classify_shard(
        junit_path=junit, pytest_exit_code=0, coverage_file=cov
    )
    assert not outcome.qualifying
    assert COLLECTION_FAILED in outcome.reasons


@pytest.mark.parametrize(
    "bad_exit_code", [True, 1.5, float("nan"), float("inf"), "0", None]
)
def test_classify_shard_rejects_non_integer_exit_code(
    tmp_path: Path, bad_exit_code: object
) -> None:
    guard = _load_guard()
    with pytest.raises((TypeError, ValueError)):
        guard.classify_shard(
            junit_path=None,
            pytest_exit_code=bad_exit_code,  # type: ignore[arg-type]
            coverage_file=None,
        )


@pytest.mark.parametrize("bad_min", [True, -1, 1.5, float("nan")])
def test_classify_shard_rejects_invalid_min_tests(
    tmp_path: Path, bad_min: object
) -> None:
    guard = _load_guard()
    with pytest.raises((TypeError, ValueError)):
        guard.classify_shard(
            junit_path=None,
            pytest_exit_code=0,
            coverage_file=None,
            min_tests=bad_min,  # type: ignore[arg-type]
        )


def _checkout(tmp_path: Path, roots: tuple[str, ...] = REQUIRED_ROOTS) -> Path:
    """A directory that really is the checkout the gate binds to.

    The root is verified on disk before a report is trusted: binding the matching
    and the denominator to it is what stops a run from another working directory
    measuring a different tree (#16701).
    """
    root = tmp_path / "checkout"
    for rel in roots:
        (root / rel).mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        "[tool.coverage.report]\nfail_under = 75\n", encoding="utf-8"
    )
    return root


def _report(tmp_path: Path, files: tuple[str, ...], root: Path | None = None) -> Path:
    """Write a ``coverage json`` report keyed exactly as ``coverage`` keys it."""
    payload: dict[str, object] = {
        "meta": {},
        "files": {str(f): {} for f in files},
        "totals": {"percent_covered": 41.6, "num_statements": 120030},
    }
    if root is not None:
        payload["files"] = {f"{root}/{f}": {} for f in files}
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_combined_coverage_missing_root_is_nonqualifying(tmp_path: Path) -> None:
    """The combine gate must reject coverage that lost a whole source root."""
    guard = _load_guard()
    root = _checkout(tmp_path)
    report = _report(tmp_path, ("src/engines/a.py",), root)
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons


def test_combined_coverage_with_all_roots_qualifies(tmp_path: Path) -> None:
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), root)
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
    )
    assert result.qualifying, result.reasons


def test_combined_coverage_relative_keys_are_bound_to_the_checkout_root(
    tmp_path: Path,
) -> None:
    """Relative report keys resolve *against* the bound root, never against cwd."""
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"))
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
    )
    assert result.qualifying, result.reasons


def test_combined_coverage_rejects_a_report_from_another_tree(tmp_path: Path) -> None:
    """The wrong-root case: keys from a different checkout must not match.

    Without binding, ``/home/runner/work/Other/Other/src/api/a.py`` satisfies a
    ``src/api`` requirement, so the gate passes on a tree this job never built
    while the denominator silently belongs to somebody else (#16701).
    """
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    other = tmp_path / "other_checkout"
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), other)
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons
    assert any("unbound" in d.lower() for d in result.details), result.details


def test_combined_coverage_mixed_report_does_not_dilute_the_denominator(
    tmp_path: Path,
) -> None:
    """One foreign file in the report is a defect, not a rounding error."""
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    foreign = str(tmp_path / "elsewhere" / "src" / "api" / "z.py")
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"))
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["files"][foreign] = {}
    report.write_text(json.dumps(payload), encoding="utf-8")
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons


def test_combined_coverage_requires_the_root_on_disk(tmp_path: Path) -> None:
    """A bound root must actually contain the declared roots.

    Running the gate from a directory that is not this checkout (an empty temp
    dir, a stale workspace) has to be refused rather than answered with
    ``no measured file under: ...``, which reads like a coverage gap (#16701).
    """
    guard = _load_guard()
    empty = tmp_path / "not_a_checkout"
    empty.mkdir()
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), empty)
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=empty,
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons
    assert any("src/api" in d and "does not exist" in d for d in result.details), (
        result.details
    )


def test_combined_coverage_reports_the_aggregate_against_the_source_floor(
    tmp_path: Path,
) -> None:
    """The aggregate is stated, with its floor's source and its enforcement state.

    The shards run ``--cov-fail-under=0``, so unless the combine gate names the
    declared floor, where it comes from and whether it is enforced, a green
    combine job reads as "75 % passed", which is the mask this issue is about.
    """
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), root)
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
        pyproject_path=root / "pyproject.toml",
    )
    assert result.qualifying, result.reasons
    aggregate = "\n".join(result.details)
    assert "41.60" in aggregate, aggregate
    assert "75" in aggregate, "the declared floor is not named"
    assert "fail_under" in aggregate, "the floor's source is not named"
    assert "not enforced" in aggregate.lower(), "the enforcement state is not stated"


def test_combined_coverage_aggregate_floor_source_must_declare_a_floor(
    tmp_path: Path,
) -> None:
    """An unreadable or floor-less pyproject is a gate error, not a silent skip."""
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    (root / "pyproject.toml").write_text("[tool.black]\n", encoding="utf-8")
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), root)
    with pytest.raises(ValueError, match="fail_under"):
        guard.classify_combined_coverage(
            coverage_json_path=report,
            required_roots=("src/api", "src/engines"),
            checkout_root=root,
            pyproject_path=root / "pyproject.toml",
        )


def _runner_report(tmp_path: Path, files: tuple[str, ...]) -> Path:
    """A ``coverage json`` report in the shape CI actually writes (absolute keys).

    Measured on run 50774347278's five-shard artifact set: ``coverage combine`` +
    ``coverage json`` key every file as
    ``/home/runner/work/UpstreamDrift/UpstreamDrift/src/...``, and the root gate
    answered ``no measured file under: src/api, src/shared/python, src/engines,
    src/deployment`` for a report in which the ratchet had just measured 120 030
    statements across exactly those roots.
    """
    root = _checkout(tmp_path)
    path = tmp_path / "coverage.json"
    payload: dict[str, object] = {
        "meta": {},
        "files": {f"{root}/{f}": {} for f in files},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _runner_root(tmp_path: Path) -> Path:
    """The checkout root ``_runner_report`` keyed its files to."""
    return _checkout(tmp_path)


@pytest.mark.parametrize(
    "root", ["src/api", "src/shared/python", "src/engines", "src/deployment"]
)
def test_absolute_report_still_sees_every_root(tmp_path: Path, root: str) -> None:
    guard = _load_guard()
    report = _runner_report(
        tmp_path,
        (
            "src/api/routes/a.py",
            "src/shared/python/data_io/b.py",
            "src/engines/c.py",
            "src/deployment/d.py",
        ),
    )
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=(
            "src/api",
            "src/shared/python",
            "src/engines",
            "src/deployment",
        ),
        checkout_root=_runner_root(tmp_path),
    )
    assert result.qualifying, f"{root}: {result.details}"


def test_absolute_report_missing_one_root_is_nonqualifying(tmp_path: Path) -> None:
    guard = _load_guard()
    report = _runner_report(
        tmp_path, ("src/api/routes/a.py", "src/shared/python/data_io/b.py")
    )
    result = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=(
            "src/api",
            "src/shared/python",
            "src/engines",
            "src/deployment",
        ),
        checkout_root=_runner_root(tmp_path),
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons
    assert "src/engines" in result.details[0]


# ---------------------------------------------------------------------------
# Workflow contract: exit status must reach GitHub.
# ---------------------------------------------------------------------------


def _statements(job_id: str) -> list[str]:
    """Full shell statements of a job, with backslash continuations joined."""
    joined = ""
    for step in _steps(job_id):
        joined += str(step.get("run", "")) + "\n"
    return [line.strip() for line in joined.replace("\\\n", " ").splitlines()]


def test_coverage_shard_pytest_is_not_exit_status_masked() -> None:
    """``|| true`` on the shard pytest call is the bug this issue is about.

    The masking sits on the *continuation* line of the pytest call (main
    :492-493), so the statements are joined before they are inspected.
    """
    pytest_statements = [
        line
        for line in _statements("coverage-shard")
        if "-m pytest" in line or line.startswith("pytest ")
    ]
    assert pytest_statements, "coverage-shard no longer runs pytest"
    for statement in pytest_statements:
        assert "|| true" not in statement, (
            "coverage-shard masks the pytest exit status; a shard that aborted "
            f"inside mujoco.Renderer (exit 134) reported success: {statement!r}"
        )


def _pytest_statements(job_id: str) -> list[str]:
    """Statements that invoke pytest, not those merely naming a pytest package."""
    return [line for line in _statements(job_id) if "-m pytest" in line]


def test_coverage_shard_asserts_every_nonqualifying_outcome(tmp_path: Path) -> None:
    block = _run_block("Measure and save coverage shard", "coverage-shard")
    assert "check_heavy_shard_outcome.py" in block
    assert "--pytest-exit-code" in block
    assert "--junit" in block or "--junit-xml" in block
    assert "--coverage-file" in block


def test_coverage_shard_records_junit(tmp_path: Path) -> None:
    block = _run_block("Measure and save coverage shard", "coverage-shard")
    assert "--junit-xml=" in block, "shard must emit JUnit so the guard can classify it"


def test_guard_still_runs_when_pytest_exits_nonzero() -> None:
    """``shell: bash`` is ``bash --noprofile --norc -e -o pipefail`` on GitHub.

    Without ``set +e`` a failing pytest aborts the step before the guard runs, so
    the lane goes red with no categorized cause — the same unattributed-failure
    shape this issue is about.
    """
    for job_id, step_name in (
        ("coverage-shard", "Measure and save coverage shard"),
        ("gl-render-coverage", "Run pinned renderer tests on a headless GL worker"),
    ):
        block = _run_block(step_name, job_id)
        assert "set +e" in block, f"{job_id}/{step_name} aborts before the guard runs"
        assert (
            block.index("set +e")
            < block.index("-m pytest")
            < block.index("check_heavy_shard_outcome.py")
        ), f"{job_id}/{step_name} must disable errexit, run pytest, then guard"
        assert "pytest_status=${PIPESTATUS[0]}" in block, (
            f"{job_id}/{step_name} must capture pytest's own status through tee, "
            "not the tee exit status"
        )


def test_shard_thresholds_are_owned_by_the_combine_gate() -> None:
    """pyproject's ``fail_under = 75`` is a *combined*-report gate, not a shard gate.

    Measured on run 50763266312: the deploy shard's own total is 36.5 %, so
    pytest's coverage threshold — not any test — was the only reason the step
    failed, and the guard faithfully reported ``test_failure`` for it. Per shard
    the threshold must be silenced so the real cause is what reddens a lane.

    What replaces it is deliberately not "75 % on the union": the union's denominator
    is four ``--cov`` roots with the capability and slow marker classes excluded, and
    run 50785520464 measured 22.0 % over 439 002 statements there, so 75 % is
    unreachable by construction rather than unmeasured. ``coverage-combine-ratchet``
    enforces the per-package floors in the budget config and *reports* the aggregate
    together with its policy state.
    """
    for job_id in ("coverage-shard", "gl-render-coverage"):
        statements = _pytest_statements(job_id)
        assert statements, f"{job_id} runs no pytest"
        for statement in statements:
            assert "--cov-fail-under=0" in statement, (
                f"{job_id} lets the combined 75 % threshold redden a single shard, "
                "masking the real outcome"
            )


def test_report_writer_does_not_decide_the_budget() -> None:
    """``coverage json`` applies pyproject's ``fail_under`` itself and exits 2.

    Measured on run 50785520464 at 14a9cb360: the combine step died immediately after
    ``Wrote JSON report`` on ``Coverage failure: total of 22.0 is less than
    fail-under=75.0``, so the ratchet never printed a floor, the root gate never bound
    a tree, and the aggregate receipt never appeared — while the step's exit code (2)
    was the guard's "could not be run" code rather than any judgement. A serialisation
    command must not silently own the budget; the gate does, and it names what it
    enforced (#16701).
    """
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    statements = [
        line.strip() for line in block.splitlines() if not line.strip().startswith("#")
    ]
    joined = "; ".join(statements)
    json_calls = re.findall(r"coverage json\b[^|;\n]*", joined)
    assert json_calls, "the combine step writes no JSON report"
    for call in json_calls:
        assert "--fail-under=0" in call, (
            f"`coverage json` can redden this step on a threshold it was never asked "
            f"to judge: {call!r}"
        )
    combine_calls = re.findall(r"coverage combine\b[^|;\n]*", joined)
    assert combine_calls, "the combine step never combines the shard files"
    assert not any("--keep" in call for call in combine_calls), (
        "--keep leaves the fragments beside the combined data file, so the next "
        "coverage command combines them a second time"
    )


def test_aggregate_receipt_names_its_floor_source_and_state() -> None:
    """The printed aggregate must be traceable, not a bare percentage."""
    block = _run_block(
        "Assert every declared source root is covered", "coverage-combine-ratchet"
    ).replace("\\\n", " ")
    assert "--pyproject-fail-under pyproject.toml" in block
    assert "--aggregate-policy scripts/config/mypy_exclusion_budget.json" in block, (
        "the aggregate enforcement state is not read from the policy record"
    )


def test_coverage_shard_keeps_the_repo_default_timeout() -> None:
    """A global ``--timeout`` bump hides a hang; the budget belongs to the node.

    Measured on run 50766100923: the only node that needed more than pyproject's
    ``timeout = 60`` is
    ``tests/unit/engines/mujoco/test_motion_optimization.py::TestSwingOptimizer::test_optimize_trajectory_differential_evolution``
    (faulthandler stack dumped at 09:14:44 after the last progress line at
    09:09:40, i.e. >300 s inside ``mujoco.mj_step``), and it is marked
    ``@pytest.mark.slow()`` — so it is not part of the shard's node set at all
    once the selector stops replacing pyproject's marker filter. The weekly run on
    main (50568960667) contains zero ``Timeout`` dumps with the 60 s default: the
    same five ``requires_gl`` nodes ran inside the engines shard under it and died
    by ``Fatal Python error: Aborted``, not by timeout. The bump was chasing a
    node the selector should never have selected.
    """
    for job_id in ("coverage-shard", "gl-render-coverage"):
        for statement in _pytest_statements(job_id):
            assert "--timeout=" not in statement, (
                f"{job_id} raises the timeout globally instead of keeping the slow "
                f"node out of the shard: {statement!r}"
            )


def test_shard_selector_preserves_pyproject_marker_exclusions() -> None:
    """A command-line ``-m`` *replaces* addopts' ``-m``, it does not refine it.

    ``-m "not requires_gl"`` silently dropped ``not slow``/``not live_simulation``/
    ``not e2e``/``not requires_network``/``not requires_mocap_fixtures``, which is
    what pulled the >300 s ``slow`` optimizer node into the engines coverage shard
    on run 50766100923 and what broke the node-ID parity this PR claims.
    """
    expressions = {
        "coverage-shard": _marker_expression(
            _run_block("Measure and save coverage shard", "coverage-shard")
        ),
        "gl-render-coverage": _marker_expression(
            _run_block(
                "Run pinned renderer tests on a headless GL worker",
                "gl-render-coverage",
            )
        ),
    }
    addopts = _pyproject_addopts()
    default_exclusions = [
        marker
        for marker in (
            "slow",
            "live_simulation",
            "e2e",
            "requires_network",
            "requires_mocap_fixtures",
        )
        if f"not {marker}" in addopts
    ]
    assert default_exclusions, "pyproject declares no default marker filter to preserve"
    for job_id, expression in expressions.items():
        for marker in default_exclusions:
            assert f"not {marker}" in expression, (
                f"{job_id} drops the repo default exclusion of '{marker}' because its "
                f"-m overrides pyproject addopts: {expression!r}"
            )


def _pyproject_addopts() -> str:
    match = re.search(
        r"^addopts\s*=\s*(.+)$", PYPROJECT.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert match, "pyproject has no pytest addopts line"
    return match.group(1)


def _env_value(key: str) -> str:
    """Resolve a workflow env key from the job first, then the workflow."""
    for job_id in ("coverage-shard", "gl-render-coverage"):
        value = (_job(job_id).get("env") or {}).get(key)
        if value is not None:
            return str(value)
    value = (_doc().get("env") or {}).get(key)
    assert value is not None, (
        f"env key {key} is defined on neither a job nor the workflow"
    )
    return str(value)


def _marker_expression(step_block: str) -> str:
    """Expand the ``-m`` argument of a pytest call to its marker expression."""
    match = re.search(r'-m\s+"([^"]*)"', step_block)
    assert match, f"no quoted -m selector in: {step_block!r}"
    return re.sub(
        r"\$\{\{\s*env\.([A-Z_]+)\s*\}\}",
        lambda m: _env_value(m.group(1)),
        match.group(1),
    )


def test_shard_and_gl_worker_union_matches_main_selector() -> None:
    """Static parity: the two selectors partition pyproject's default set.

    ``<base> and not requires_gl`` union ``<base> and requires_gl`` is exactly
    ``<base>``, so the split can neither gain nor lose a marker class.
    """
    shard = _marker_expression(
        _run_block("Measure and save coverage shard", "coverage-shard")
    )
    gl = _marker_expression(
        _run_block(
            "Run pinned renderer tests on a headless GL worker", "gl-render-coverage"
        )
    )
    assert shard.endswith("and not requires_gl"), shard
    assert gl.endswith("and requires_gl"), gl
    assert (
        shard.rsplit(" and not requires_gl", 1)[0]
        == gl.rsplit(" and requires_gl", 1)[0]
    ), f"shard and GL workers use different base expressions: {shard!r} vs {gl!r}"


def test_shard_and_gl_worker_together_cover_every_node_id() -> None:
    """Excluding ``requires_gl`` from the shards is only legal if the GL worker
    picks exactly those tests back up."""
    shard_block = _run_block("Measure and save coverage shard", "coverage-shard")
    assert "not requires_gl" in shard_block, "shards must not run the pinned renderer"
    gl_job = next(
        (
            jid
            for jid in _doc()["jobs"]
            if "gl" in jid.lower() and "render" in jid.lower()
        ),
        None,
    )
    assert gl_job is not None, "no headless GL renderer worker job in the workflow"
    gl_block = " ".join(
        str(step.get("run", "")) for step in _steps(gl_job) if step.get("run")
    )
    assert _marker_expression(gl_block).endswith("and requires_gl"), (
        f"GL worker does not select the requires_gl partition: {gl_block!r}"
    )
    shard_paths = _job("coverage-shard")["strategy"]["matrix"]["include"]
    for entry in shard_paths:
        assert str(entry["tests"]) in gl_block, (
            f"GL worker drops the shard test path {entry['tests']!r}: the split "
            "silently loses those node IDs (#16701)."
        )


def test_gl_renderer_worker_is_required_and_headless() -> None:
    gl_job = _job("gl-render-coverage")
    assert gl_job.get("continue-on-error") is not True
    block = " ".join(str(step.get("run", "")) for step in _steps("gl-render-coverage"))
    assert "xvfb-run" in block, "GL worker must provide a headless GL display"
    assert "check_heavy_shard_outcome.py" in block


def test_combine_gate_fails_loudly_instead_of_skipping() -> None:
    """A skipped ratchet is not a passing ratchet.

    main's ``needs.coverage-shard.result == 'success'`` in the job ``if`` made
    the ratchet vanish whenever a shard was red; the Dec 20 run shows it as
    ``skipped`` with nobody asking why.
    """
    combine = _job("coverage-combine-ratchet")
    condition = str(combine.get("if", ""))
    assert "always()" in condition, (
        "combine gate is skipped when a shard fails, so the coverage ratchet "
        "silently stops running: keep always() and assert inside a step."
    )
    assert "needs.coverage-shard.result == 'success'" not in condition, (
        "the ratchet must not be gated on shard success; it must run and fail."
    )
    first_step = " ".join(
        str(step.get("run", "")) for step in _steps("coverage-combine-ratchet")
    )
    assert "gl-render-coverage" in str(combine.get("needs", ""))
    assert "check_heavy_shard_outcome.py" in first_step


def test_declared_headless_gui_stack_is_installed() -> None:
    """Cause A: PyQt6.QtTest/QtSvg were absent, so 67 modules failed collection.

    ``gui-test`` is the extra the repo declares for exactly this stack; without
    it ``tests/conftest.py`` falls back to a MagicMock ``PyQt6`` that is not a
    package, so ``from PyQt6.QtTest import QTest`` cannot even be imported.
    """
    for job_id in ("run-heavy-tests", "coverage-shard", "gl-render-coverage"):
        block = " ".join(str(step.get("run", "")) for step in _steps(job_id))
        assert "gui-test" in block, f"{job_id} does not install the declared GUI stack"


def test_engine_selections_and_schedule_preserved() -> None:
    engines = [
        entry["engine"]
        for entry in _job("run-heavy-tests")["strategy"]["matrix"]["include"]
    ]
    assert engines == ["pinocchio", "drake", "jaxsim", "mujoco"]
    # YAML 1.1 parses the ``on:`` key as boolean True.
    triggers = _doc().get("on") or _doc().get(True)
    assert isinstance(triggers, dict), "workflow triggers are missing entirely"
    assert "0 2 * * 0" in str(triggers.get("schedule"))
    header = WORKFLOW.read_text(encoding="utf-8").splitlines()[:12]
    assert any("live_simulation" in line for line in header)


def test_no_exit_masking_anywhere_in_shard_or_gl_jobs() -> None:
    for job_id in ("coverage-shard", "gl-render-coverage"):
        statements = _pytest_statements(job_id)
        assert statements, f"{job_id} runs no pytest"
        for statement in statements:
            assert "|| true" not in statement, (
                f"{job_id} masks a pytest exit status: {statement!r}"
            )


def test_guard_cli_exit_codes(tmp_path: Path) -> None:
    """The workflow consumes the guard through its CLI exit status."""
    guard = _load_guard()
    exit_code, junit, cov = _invoke_pytest(tmp_path, "def test_a():\n    assert True\n")
    ok = [
        "--junit",
        str(junit),
        "--pytest-exit-code",
        str(exit_code),
        "--coverage-file",
        str(cov),
    ]
    assert guard.main(ok) == 0
    assert guard.main([*ok, "--pytest-exit-code", "134"]) == 1
    empty = tmp_path / "empty.xml"
    empty.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" errors="0" '
        'failures="0" skipped="0" tests="0" time="0" /></testsuites>',
        encoding="utf-8",
    )
    assert (
        guard.main(
            [
                "--junit",
                str(empty),
                "--pytest-exit-code",
                "5",
                "--coverage-file",
                str(cov),
            ]
        )
        == 1
    )


def test_guard_handles_missing_junit_after_crash(tmp_path: Path) -> None:
    guard = _load_guard()
    outcome = guard.classify_shard(
        junit_path=None,
        pytest_exit_code=134,
        # The Dec 20 engines shard left .coverage.engines un-written, so the
        # path exists as an expectation but not on disk.
        coverage_file=tmp_path / ".coverage.engines",
        log_text="Fatal Python error: Aborted",
    )
    assert not outcome.qualifying
    assert PROCESS_CRASHED in outcome.reasons
    assert INCOMPLETE_COVERAGE in outcome.reasons


def test_workflow_yaml_is_parseable() -> None:
    """Guard against producing a workflow GitHub refuses to load."""
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert {
        "pick-runner",
        "run-heavy-tests",
        "coverage-shard",
        "gl-render-coverage",
    } <= set(document["jobs"])


def test_every_guard_function_is_documented() -> None:
    """Every public module-level function carries a docstring.

    ``scripts/ci/run_code_quality_check.py`` audits this script as product
    Python on a pull request, and an undocumented ``main`` reddened
    code-quality without any behavioural signal. The predicate mirrors
    ``src/tools/code_quality_check._requires_docstring``: private helpers are
    outside the gate. Parsing the file keeps the check importable in the unit
    lane, where ``src.tools`` pulls the pinned Tools packages.
    """
    tree = ast.parse(GUARD_SCRIPT.read_text(encoding="utf-8"))
    undocumented = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith(("_", "test_"))
        and not ast.get_docstring(node)
    ]
    assert undocumented == [], f"undocumented functions: {undocumented}"


# ---------------------------------------------------------------------------
# Executed work, not selected work: skipped cases must not read as a pass.
# ---------------------------------------------------------------------------


def test_all_skipped_shard_is_nonqualifying(tmp_path: Path) -> None:
    """A shard that skipped everything executed nothing (#16701).

    pytest exits ``0`` when every selected case skips, and a JUnit report written
    by such a session still carries ``tests="1" skipped="1"``, so comparing the
    raw ``tests`` attribute against ``min_tests`` turns a shard that never ran
    the pinned work into a green pass.
    """
    guard = _load_guard()
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path,
        "import pytest\n\n\n@pytest.mark.skip(reason='no GL context')\n"
        "def test_a():\n    pass\n",
    )
    assert exit_code == 0, "the fixture must skip cleanly rather than fail"
    outcome = _outcome(guard, tmp_path, exit_code)
    assert not outcome.qualifying, (
        "an all-skipped shard qualified: skipped cases are still counted as work"
    )
    assert NO_TESTS_SELECTED in outcome.reasons
    assert outcome.skipped == 1
    assert outcome.executed == 0


def test_executed_evidence_qualifies(tmp_path: Path) -> None:
    """The positive-evidence requirement is satisfiable by a node that ran."""
    guard = _load_guard()
    exit_code, junit, _cov = _invoke_pytest(
        tmp_path, "def test_pinned_renderer_node():\n    assert True\n"
    )
    outcome = _outcome(
        guard, tmp_path, exit_code, require_nodes=(_passing_identity(junit),)
    )
    assert outcome.qualifying, outcome.reasons


def _passing_identity(junit_path: Path) -> str:
    """The canonical ``classname::name`` identity of the first passing case row."""
    for case in ET.parse(junit_path).getroot().iter("testcase"):
        children = {child.tag for child in case}
        if not children & {"skipped", "failure", "error"}:
            return f"{case.get('classname', '')}::{case.get('name', '')}"
    raise AssertionError("fixture wrote no passing case row")


def test_partial_evidence_shard_is_nonqualifying(tmp_path: Path) -> None:
    """A skipped stand-in for the pinned renderer is not proof that it ran.

    The shard still executed another test, so every count-based check passes;
    only a positive statement about the required node turns this red. Without it
    an all-skipped ``requires_gl`` worker looks like a green GL lane.
    """
    guard = _load_guard()
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path,
        "import pytest\n\n\n"
        "@pytest.mark.skip(reason='skipped stand-in')\n"
        "def test_pinned_renderer_node():\n    pass\n\n\n"
        "def test_other():\n    assert True\n",
    )
    assert exit_code == 0
    without_evidence = _outcome(guard, tmp_path, exit_code)
    assert without_evidence.qualifying, (
        "the shard ran a test, so it must qualify on counts alone"
    )
    with_evidence = _outcome(
        guard,
        tmp_path,
        exit_code,
        require_nodes=("test_subject::test_pinned_renderer_node",),
    )
    assert not with_evidence.qualifying
    assert MISSING_EVIDENCE in with_evidence.reasons
    assert with_evidence.executed == 1


def test_pytester_run_pins_coverage_file_under_tmp_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ambient COVERAGE_FILE must not capture the nested runs' archives.

    The merge_group "Run Core Test Suite" step exports
    ``COVERAGE_FILE="$RUNNER_TEMP/.coverage"`` (ci-standard.yml), and at head
    cec0360fd that leaked into every nested pytest these fixtures launch:
    coverage wrote its archive to the runner temp path, and the shard fixtures
    asserted "coverage wrote no data file" (#16701).
    """
    leak = tmp_path / "runner-temp"
    leak.mkdir()
    monkeypatch.setenv("COVERAGE_FILE", str(leak / ".coverage"))
    exit_code, _junit, cov = _invoke_pytest(
        tmp_path, "def test_a():\n    assert True\n"
    )
    assert exit_code == 0
    assert cov.is_file() and cov.stat().st_size > 0, (
        "the child wrote its coverage archive outside the per-test directory"
    )
    stray = [p.name for p in leak.iterdir() if p.name.startswith(".coverage")]
    assert not stray, f"nested run leaked a coverage file into {leak}: {stray}"


@pytest.mark.parametrize("child", ["failure", "error"])
def test_a_non_passing_case_row_is_not_required_evidence(
    tmp_path: Path, child: str
) -> None:
    """Identity alone is not enough: the row has to be a *passing* case.

    Matching ``classname::name`` against every row would let a renderer node that
    failed its assertion satisfy the pinned-evidence requirement — the opposite of
    what the GL worker exists to prove (#16701).
    """
    guard = _load_guard()
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" '
        f'errors="{1 if child == "error" else 0}" '
        f'failures="{1 if child == "failure" else 0}" skipped="0" tests="1" time="1">'
        '<testcase classname="tests.unit.engines.mujoco.test_force_glyphs" '
        'name="test_offscreen_pixel_test_renders_arrow_colour" time="0.1">'
        f'<{child} message="boom">boom</{child}></testcase>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    outcome = guard.classify_shard(
        junit_path=junit,
        pytest_exit_code=1,
        require_nodes=(
            "tests.unit.engines.mujoco.test_force_glyphs::"
            "test_offscreen_pixel_test_renders_arrow_colour",
        ),
    )
    assert not outcome.qualifying
    assert MISSING_EVIDENCE in outcome.reasons


def test_a_substring_of_an_identity_is_not_an_identity(tmp_path: Path) -> None:
    """A prefix pattern matches by accident; an exact identity cannot.

    ``test_sim_widget_viewport`` matches the real node and any future node with the
    same prefix, so the required set silently changes meaning as the suite grows.
    """
    guard = _load_guard()
    outcome = guard.classify_shard(
        junit_path=_renderer_junit(tmp_path),
        pytest_exit_code=0,
        require_nodes=("test_sim_widget_viewport",),
    )
    assert not outcome.qualifying
    assert MISSING_EVIDENCE in outcome.reasons


def test_gl_worker_demands_executed_renderer_proof() -> None:
    """An all-skipped GL worker is a failure, not a green GL lane.

    ``mujoco.Renderer`` can only be proven to have run from the JUnit case list,
    so the shard call has to name the evidence it requires.
    """
    block = _run_block(
        "Run pinned renderer tests on a headless GL worker", "gl-render-coverage"
    )
    assert "--require-node" in block, (
        "the GL worker accepts a shard in which every renderer case was skipped"
    )
    assert "--require-executed" not in block, (
        "substring patterns are still the evidence mechanism"
    )


def _required_renderer_nodes() -> list[str]:
    block = _run_block(
        "Run pinned renderer tests on a headless GL worker", "gl-render-coverage"
    ).replace("\\\n", " ")
    return re.findall(r"--require-node\s+([^\s\\]+)", block)


def _renderer_junit(tmp_path: Path) -> Path:
    """A JUnit report shaped exactly like the GL worker's real output.

    Mirrors run 50777975578's ``coverage_junit_glrender.xml``: its nine pinned
    ``requires_gl`` renderer cases, plus the five #17077 moved to the worker, are
    passing rows, and the optional-engine modules
    appear as ``<skipped>`` rows whose ``classname`` is empty. Ids are
    ``dotted.module::test_name`` — never a ``.py`` path — which is why a ``.py``
    suffixed pattern can never match.
    """
    passing = (
        (
            "tests.unit.engines.mujoco.test_force_glyphs",
            "test_rendered_arrow_reaches_the_same_height_as_a_capsule",
        ),
        (
            "tests.unit.engines.mujoco.test_force_glyphs",
            "test_offscreen_pixel_test_renders_arrow_colour",
        ),
        (
            "tests.unit.engines.mujoco.test_force_glyphs_initgeom_11675",
            "test_render_with_arrows_and_arcs_does_not_crash",
        ),
        (
            "tests.unit.engines.mujoco.test_footage_composite",
            "test_mujoco_camera_from_pinhole_synthetic_reprojection",
        ),
        (
            "tests.unit.engines.mujoco.test_footage_composite",
            "test_alpha_composite_background_untouched",
        ),
        (
            "tests.unit.engines.mujoco.test_footage_composite",
            "test_distortion_policy_mesh_and_arrows_agree",
        ),
        (
            "tests.unit.engines.mujoco.test_footage_composite",
            "test_composite_with_registration_loads_and_glyphs",
        ),
        (
            "tests.unit.engines.physics_engines.mujoco.mujoco_humanoid_golf."
            "test_renderer_lifecycle_12884",
            "test_released_renderer_does_not_blank_the_live_one",
        ),
        (
            "tests.unit.engines.physics_engines.mujoco.mujoco_humanoid_golf."
            "test_renderer_lifecycle_12884",
            "test_sim_widget_viewport_survives_a_second_model_load",
        ),
        (
            "tests.unit.engines.mujoco.test_ke_globe_overlay",
            "test_ke_globe_overlay_renders_on_synthetic_swing",
        ),
        (
            "tests.unit.engines.mujoco.humanoid_golf.test_recorded_video_export",
            "test_recorded_swing_exports_a_decodable_mp4",
        ),
        (
            "tests.unit.engines.mujoco.humanoid_golf.test_recorded_video_export",
            "test_export_video_action_writes_the_chosen_file",
        ),
        (
            "tests.unit.engines.mujoco.humanoid_golf.test_recorded_video_export",
            "test_export_renders_from_the_given_camera",
        ),
        (
            "tests.unit.engines.mujoco.humanoid_golf.test_recorded_video_export",
            "test_export_without_a_camera_keeps_the_default_view",
        ),
    )
    rows = "".join(
        f'<testcase classname="{cls}" name="{name}" time="0.1"/>'
        for cls, name in passing
    )
    skipped = "".join(
        '<testcase classname="" name="tests.unit.engines.'
        f'{module}" time="0"><skipped message="missing engine"/></testcase>'
        for module in (
            "drake.test_drake_model",
            "opensim.test_opensim_fk",
            "pinocchio.test_pinocchio_force_torque",
            "test_jaxsim_parameter_gradients",
        )
    )
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" errors="0" '
        f'failures="0" skipped="4" tests="{len(passing) + 4}" time="1">'
        f"{rows}{skipped}</testsuite></testsuites>",
        encoding="utf-8",
    )
    return junit


def test_required_renderer_identities_are_satisfiable(tmp_path: Path) -> None:
    """The workflow's own identities must match a real renderer report.

    An identity that can never match turns the GL worker permanently red:
    fail-closed but useless as a receipt.
    """
    guard = _load_guard()
    nodes = _required_renderer_nodes()
    assert nodes, "the GL worker names no required renderer node"
    identity = re.compile(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+::[A-Za-z0-9_]+$")
    for node in nodes:
        assert identity.match(node), (
            f"--require-node {node!r} is not a canonical JUnit case identity: a "
            "dotted module path, then '::', then the case name"
        )
    outcome = guard.classify_shard(
        junit_path=_renderer_junit(tmp_path),
        pytest_exit_code=0,
        coverage_file=None,
        require_nodes=tuple(nodes),
    )
    assert outcome.qualifying, f"{outcome.reasons}: {outcome.details}"


def test_unmet_identity_fails_closed_on_a_real_report(tmp_path: Path) -> None:
    """Any identity the shard cannot point a passing case row at fails."""
    guard = _load_guard()
    outcome = guard.classify_shard(
        junit_path=_renderer_junit(tmp_path),
        pytest_exit_code=0,
        coverage_file=None,
        require_nodes=("tests.unit.engines.mujoco.test_never_collected::test_absent",),
    )
    assert not outcome.qualifying
    assert MISSING_EVIDENCE in outcome.reasons


def test_required_renderer_nodes_exist_in_the_repo() -> None:
    """Each identity is a real ``requires_gl`` node, not an invented string.

    A gate is only as strong as its tie to the code it measures: bind every
    required identity to a module in the tree, to a top-level test function defined
    there, and to the ``requires_gl`` marker the GL worker selects on. A drifted
    name would otherwise keep the lane green while proving nothing (#16701).
    """
    for node in _required_renderer_nodes():
        module_path, _, case_name = node.partition("::")
        assert case_name, f"{node!r} is not a canonical identity"
        relative = module_path.replace(".", "/") + ".py"
        source = ROOT / relative
        assert source.is_file(), f"{node} names no module in the tree: {relative}"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        defined = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
        assert case_name in defined, f"{node} is not defined in {relative}"
        decorators = {
            _marker_name(decorator) for decorator in defined[case_name].decorator_list
        }
        assert "requires_gl" in decorators, (
            f"{relative}::{case_name} is not marked requires_gl, so the GL worker's "
            f"selection never runs it; markers found: {sorted(decorators)}"
        )


def _marker_name(decorator: ast.expr) -> str:
    """The marker name of a ``@pytest.mark.<name>`` decorator, else ``""``.

    ``@pytest.mark.requires_gl`` parses as ``Attribute(attr='requires_gl',
    value=Attribute(attr='mark', ...))``, so the outermost ``attr`` — collected first —
    is the marker name.
    """
    names: list[str] = []
    cursor: ast.AST = decorator
    while isinstance(cursor, (ast.Attribute, ast.Call)):
        if isinstance(cursor, ast.Call):
            cursor = cursor.func
            continue
        names.append(cursor.attr)
        cursor = cursor.value
    return names[0] if names else ""


# ---------------------------------------------------------------------------
# The combine input set: a fresh staging directory, an exact member set per shard,
# and a row count per shard — not "a file existed somewhere".
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def coverage_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A genuine ``coverage`` data file, written by coverage itself.

    Hand-writing the schema would freeze coverage 7.18's table names
    (``coverage_schema``, ``file``, ``line_bits``, ``arc``) into the test; asking
    coverage to produce the artefact keeps the fixture honest about what the gate
    has to open (#16701).
    """
    probe = tmp_path_factory.mktemp("covprobe")
    (probe / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (probe / "test_mod.py").write_text(
        "import mod\n\n\ndef test_a():\n    assert mod.f() == 1\n", encoding="utf-8"
    )
    result = pytester_run(probe, ["-q", "--cov=mod", "--cov-report="])
    assert result.returncode == 0, result.stdout + result.stderr
    data = probe / ".coverage"
    assert data.is_file() and data.stat().st_size > 0, "coverage wrote no data file"
    return data


def _write_db(dest: Path, source: Path, *, hollow: bool) -> None:
    """Copy a real coverage data file, optionally stripping every measured row."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if not hollow:
        return
    conn = sqlite3.connect(dest)
    try:
        # Literal statements, one per allowlisted table (Bandit B608): a name is
        # never interpolated into SQL, and one missing from this coverage build
        # stays an OperationalError that is skipped, exactly as before.
        for delete_statement in (
            "DELETE FROM line_bits",
            "DELETE FROM arc",
            "DELETE FROM context",
            "DELETE FROM file",
        ):
            try:
                conn.execute(delete_statement)
            except sqlite3.OperationalError:
                continue
        conn.commit()
    finally:
        conn.close()


def _populate_staging(
    tmp_path: Path,
    source_db: Path,
    shards: Sequence[str] = SHARD_NAMES,
    *,
    drop: tuple[tuple[str, str], ...] = (),
    hollow: Sequence[str] = (),
    corrupt: Sequence[str] = (),
    extra: str | None = None,
    leftover: str | None = None,
) -> Path:
    """Lay out the staging directory the way ``download-artifact`` leaves it.

    Each artefact keeps its own subdirectory and its own ``.coverage_shards/``
    prefix, which is precisely what the combine gate must resolve its exact
    expected member set against before it opens anything.
    """
    stage = tmp_path / STAGING_DIRNAME
    guard = _load_guard()
    for shard in shards:
        root = stage / f"{ARTIFACT_PREFIX}{shard}"
        for member in guard.shard_members(shard):
            if (shard, member) in drop:
                continue
            target = root / member
            if member == guard.shard_data_member(shard):
                if shard in corrupt:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("coverage-data", encoding="utf-8")
                else:
                    _write_db(target, source_db, hollow=shard in hollow)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    '<?xml version="1.0"?><testsuite name="pytest" tests="1"/>\n'
                    if member.endswith(".xml")
                    else "1 passed in 0.01s\n",
                    encoding="utf-8",
                )
    if extra is not None:
        (stage / extra).mkdir(parents=True, exist_ok=True)
        (stage / extra / "stray.txt").write_text("x", encoding="utf-8")
    if leftover is not None:
        stage.mkdir(parents=True, exist_ok=True)
        (stage / leftover).write_text("x", encoding="utf-8")
    return stage


def test_staged_shards_qualify_with_a_row_proof_per_shard(
    tmp_path: Path, coverage_db: Path
) -> None:
    """Every shard must show rows, not just a file name.

    The receipt this produces is what the PR body quotes: one line per shard with
    the measured-file and hit-row counts read out of that shard's own archive.
    """
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db)
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert outcome.qualifying, f"{outcome.reasons}: {outcome.details}"
    joined = "\n".join(outcome.details)
    for shard in SHARD_NAMES:
        assert f"{ARTIFACT_PREFIX}{shard}" in joined, joined
        assert "1 measured file(s)" in joined, joined


def test_contribution_counts_only_the_allowlisted_hit_tables(tmp_path: Path) -> None:
    """The three pinned hit tables are counted by literal; nothing else executes.

    Bandit flagged the f-string that built these COUNT queries (B608). The names
    were already a fixed tuple, so the literals change no behaviour — the assertion
    below pins the sum over ``line_bits``, ``line`` and ``arc`` rows only.

    The fourth table is the part that is easy to over-read. Its name,
    ``drop table x``, is not valid SQL unless quoted, but nothing ever hands it to
    the parser: the counted name always comes from the literal tuple, and the
    database's own table list is read only for a membership test
    (``if table in tables``), so a name read out of ``sqlite_master`` is never
    composed into SQL. The decoy therefore guards a hypothetical future
    regression — a loop that starts iterating ``tables`` and builds statements
    from those names — and not the reverted f-string, which interpolated a name
    that was already a literal.
    ``test_contribution_never_interpolates_a_table_name`` is what keeps that reading
    true (#16701, #17011).
    """
    guard = _load_guard()
    db = tmp_path / ".coverage.pinned"
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TABLE file (id INTEGER PRIMARY KEY, path TEXT)")
        conn.execute("INSERT INTO file (path) VALUES ('mod.py')")
        conn.execute("CREATE TABLE line_bits (file_id INTEGER, bits BLOB)")
        conn.execute("CREATE TABLE line (file_id INTEGER, lineno INTEGER)")
        conn.execute("CREATE TABLE arc (file_id INTEGER, fromno INTEGER, tono INTEGER)")
        conn.execute("INSERT INTO line_bits VALUES (1, x'80')")
        conn.executemany("INSERT INTO line VALUES (?, ?)", [(1, 2), (1, 3)])
        conn.execute("INSERT INTO arc VALUES (1, 2, 3)")
        conn.execute('CREATE TABLE "drop table x" (payload TEXT)')
        conn.commit()
    finally:
        conn.close()
    measured, hits, verdict = guard._contribution(db)
    assert verdict == "", verdict
    assert measured == 1
    assert hits == 4, "only line_bits + line + arc rows may count"


def test_contribution_never_interpolates_a_table_name() -> None:
    """No statement handed to ``execute`` is built from a database-derived name.

    This is the half of the decoy contract that is reachable from the code:
    ``_contribution`` may count only the fixed tuple, so a table name read out of
    ``sqlite_master`` never reaches the parser. Interpolating one — as the reverted
    f-string did, and as a table-list loop would — puts that name in the statement,
    and this reads every ``execute`` argument in the function to say so (#16701,
    #17011).
    """
    tree = ast.parse(GUARD_SCRIPT.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_contribution"
    )
    statements = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "execute"
    ]
    assert statements, "_contribution issues no SQL, so this pins nothing"
    for call in statements:
        offenders = [
            node
            for node in ast.walk(call.args[0])
            if isinstance(node, (ast.JoinedStr, ast.BinOp))
            or (isinstance(node, ast.Name) and node.id in {"table", "tables"})
            or (isinstance(node, ast.Attribute) and node.attr == "format")
        ]
        assert not offenders, (
            f"line {call.lineno}: the statement is built from "
            f"{ast.unparse(offenders[0])!r}, so a table name read out of "
            "sqlite_master reaches the parser (#17011)"
        )


def test_staging_must_be_empty_before_the_download(tmp_path: Path) -> None:
    """The empty-staging case: a dirty staging dir is refused before reading.

    Combining over a directory that already holds data files merges rows from a run
    this job never produced, so the aggregate is neither this head's nor
    reproducible (#16701).
    """
    guard = _load_guard()
    clean = tmp_path / STAGING_DIRNAME
    assert guard.classify_staged_shards(
        staging_dir=clean, shards=(), expect_empty=True
    ).qualifying, "an absent staging dir is trivially fresh"
    clean.mkdir()
    assert guard.classify_staged_shards(
        staging_dir=clean, shards=(), expect_empty=True
    ).qualifying, "an empty staging dir is fresh"
    (clean / ".coverage.api").write_text("stale", encoding="utf-8")
    stale = guard.classify_staged_shards(
        staging_dir=clean, shards=(), expect_empty=True
    )
    assert not stale.qualifying
    assert INCOMPLETE_COVERAGE in stale.reasons
    assert ".coverage.api" in stale.details[0]


def test_missing_staging_directory_is_nonqualifying(tmp_path: Path) -> None:
    guard = _load_guard()
    outcome = guard.classify_staged_shards(
        staging_dir=tmp_path / STAGING_DIRNAME, shards=SHARD_NAMES
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons


@pytest.mark.parametrize(("shard", "member"), SHARD_MEMBER_PAIRS)
def test_missing_any_contracted_member_is_nonqualifying(
    tmp_path: Path, coverage_db: Path, shard: str, member: str
) -> None:
    """The gate knows each shard's member set, so an absent member is a defect.

    ``coverage combine`` merges whatever arrived: a shard that lost its junit, log
    or data file would otherwise shrink the input set in silence, which is how
    #16701 stayed hidden.
    """
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, drop=((shard, member),))
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons
    assert any(member in d and shard in d for d in outcome.details), outcome.details


def test_unreadable_shard_archive_is_nonqualifying(
    tmp_path: Path, coverage_db: Path
) -> None:
    """The unreadable-shard case: a member that exists but is not coverage data.

    A placeholder or truncated sqlite file satisfies every presence and size check,
    then contributes nothing to the union. Only opening it says so.
    """
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, corrupt=("engines",))
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert not outcome.qualifying
    assert UNREADABLE_ARTIFACT in outcome.reasons
    assert any(".coverage.engines" in d for d in outcome.details), outcome.details


def test_shard_archive_without_rows_is_nonqualifying(
    tmp_path: Path, coverage_db: Path
) -> None:
    """A shard that measured nothing must not dilute the denominator unnoticed."""
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, hollow=("deploy",))
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert not outcome.qualifying
    assert UNREADABLE_ARTIFACT in outcome.reasons
    assert any("no measured" in d for d in outcome.details), outcome.details


def test_a_shard_that_never_uploaded_is_nonqualifying(
    tmp_path: Path, coverage_db: Path
) -> None:
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, shards=("api", "shared"))
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons
    assert any("coverage-shard-engines" in d for d in outcome.details), outcome.details


def test_unexpected_staging_entry_is_nonqualifying(
    tmp_path: Path, coverage_db: Path
) -> None:
    """The expected member set is exact, so a stray artefact is not silently read."""
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, extra="coverage-shard-leftover")
    outcome = guard.classify_staged_shards(
        staging_dir=stage, shards=SHARD_NAMES, artifact_prefix=ARTIFACT_PREFIX
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons


def test_verified_members_are_staged_into_a_fresh_combine_dir(
    tmp_path: Path, coverage_db: Path
) -> None:
    """``coverage combine`` reads only what this gate just verified."""
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db)
    combine_dir = tmp_path / COMBINE_DIRNAME
    outcome = guard.classify_staged_shards(
        staging_dir=stage,
        shards=SHARD_NAMES,
        artifact_prefix=ARTIFACT_PREFIX,
        combine_dir=combine_dir,
    )
    assert outcome.qualifying, outcome.details
    staged = sorted(p.name for p in combine_dir.iterdir())
    assert staged == sorted(f".coverage.{name}" for name in SHARD_NAMES), staged


def test_nothing_reaches_the_combine_dir_unless_every_shard_is_verified(
    tmp_path: Path, coverage_db: Path
) -> None:
    guard = _load_guard()
    stage = _populate_staging(tmp_path, coverage_db, corrupt=("api",))
    combine_dir = tmp_path / COMBINE_DIRNAME
    outcome = guard.classify_staged_shards(
        staging_dir=stage,
        shards=SHARD_NAMES,
        artifact_prefix=ARTIFACT_PREFIX,
        combine_dir=combine_dir,
    )
    assert not outcome.qualifying
    assert not combine_dir.exists() or not list(combine_dir.iterdir())


def test_declared_upload_paths_satisfy_the_member_contract() -> None:
    """The shard jobs upload exactly the member set the combine gate expects.

    One naming rule, asserted from both ends: if a shard renames its junit or data
    file, the gate reports a missing member on a run that was actually fine.
    """
    guard = _load_guard()
    for job_id, step_name, shard_token in (
        ("coverage-shard", "Upload coverage shard", "${{ matrix.shard }}"),
        ("gl-render-coverage", "Upload GL renderer coverage shard", "glrender"),
    ):
        step = _step(step_name, job_id)
        paths = str(step.get("with", {}).get("path", ""))
        assert ".coverage_shards/.coverage." in paths, (
            f"{job_id} uploads no coverage data file for {shard_token}"
        )
        for member in guard.shard_members(shard_token):
            if member.endswith((".xml", ".log")):
                assert member in paths, f"{job_id} does not upload {member}: {paths}"
        assert step.get("with", {}).get("include-hidden-files") is True, (
            f"{job_id} cannot upload the dot-prefixed coverage data file"
        )
        assert step.get("with", {}).get("if-no-files-found") == "error", (
            f"{job_id} uploads an empty artefact set happily"
        )


def test_combine_downloads_only_into_the_fresh_staging_dir() -> None:
    """Artifacts never land in the checkout root.

    Merging five artifacts into ``.`` writes the shards' own ``.coverage_shards/``
    prefix over the workspace, where ``coverage`` searches upward for its config and
    where a stray member can shadow a tracked file. The gate reads a dedicated
    directory it proved empty first (#16701).
    """
    download = _step("Download all coverage shards", "coverage-combine-ratchet")
    body = download.get("with") or {}
    staging_target = str(body.get("path", "")).strip()
    assert staging_target == STAGING_DIRNAME, (
        f"artifacts must land in the fresh {STAGING_DIRNAME}/ dir, not "
        f"{staging_target!r}"
    )
    assert body.get("merge-multiple") is False, (
        "merging artifacts into one directory destroys the per-shard identity the "
        "contribution proof needs"
    )
    assert str(body.get("pattern")) == "coverage-shard-*"
    names = [str(s.get("name", "")) for s in _steps("coverage-combine-ratchet")]
    fresh_at = next(i for i, n in enumerate(names) if "fresh" in n.lower())
    assert fresh_at < names.index("Download all coverage shards"), (
        "the staging dir must be proved fresh before anything is downloaded into it"
    )
    assert "--expect-empty" in str(
        _steps("coverage-combine-ratchet")[fresh_at].get("run", "")
    ), "the freshness step does not run the guard"


def test_combine_gate_names_every_expected_shard_before_reading() -> None:
    """The expectation is declared, not discovered from whatever arrived."""
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    ).replace("\\\n", " ")
    assert "--staging-dir" in block and "--combine-dir" in block
    declared = re.findall(r"--expected-shard\s+([^\s\\]+)", block)
    assert sorted(declared) == sorted(SHARD_NAMES), declared
    assert block.index("check_heavy_shard_outcome.py") < block.index("coverage combine")
    assert "--coverage-dir" not in block, (
        "the presence-only mode was replaced by the staging contract"
    )


def test_combine_runs_from_the_bound_checkout_root() -> None:
    """No ``cd`` into the data directory: the root has to stay fixed.

    ``coverage`` resolves relative paths and finds its config from the working
    directory, so a step that ``cd``-s into a data directory binds the denominator to
    a different tree than the checkout (#16701).
    """
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert not re.search(r"^\s*cd ", block, re.MULTILINE), (
        f"the combine step changes the working directory:\n{block}"
    )
    assert 'COVERAGE_FILE="$GITHUB_WORKSPACE/' in block, (
        "the combined data file is not bound to the checkout root"
    )
    job_block = "\n".join(
        str(step.get("run", "")) for step in _steps("coverage-combine-ratchet")
    )
    assert "--checkout-root" in job_block, (
        "no denominator owner in the combine job names the checkout root"
    )


def test_root_and_ratchet_steps_bind_the_checkout_root() -> None:
    """Both denominator owners take the root explicitly, from the workspace var."""
    names = [str(s.get("name", "")) for s in _steps("coverage-combine-ratchet")]
    root_step = next(n for n in names if "declared source root" in n.lower())
    block = _run_block(root_step, "coverage-combine-ratchet").replace("\\\n", " ")
    assert '--checkout-root "$GITHUB_WORKSPACE"' in block, block
    assert "--pyproject-fail-under pyproject.toml" in block, (
        "the aggregate floor is not read from its declared source"
    )
    ratchet_at = next(
        i
        for i, s in enumerate(_steps("coverage-combine-ratchet"))
        if "package_coverage_ratchet.py" in str(s.get("run", ""))
    )
    ratchet_block = str(_steps("coverage-combine-ratchet")[ratchet_at].get("run", ""))
    assert "--checkout-root" in ratchet_block, (
        "the ratchet denominator is bound to wherever the step happened to run"
    )


# ---------------------------------------------------------------------------
# The aggregate decision is explicit, in the config and in the receipt.
# ---------------------------------------------------------------------------


def test_budget_declares_the_aggregate_coverage_policy() -> None:
    """The 75 % aggregate is a stated decision, never an implied pass.

    ``--cov-fail-under=0`` on a shard silences a threshold; if nothing then names the
    floor, its source, its denominator and where it is enforced, a green combine job
    reads as "75 % met", which is the mask #16701 is about. The record must agree with
    the number pyproject still declares.
    """
    budget = json.loads(BUDGET_JSON.read_text(encoding="utf-8"))
    record = budget.get("combined_report_aggregate")
    assert isinstance(record, dict), "no combined_report_aggregate policy record"
    pyproject = PYPROJECT.read_text(encoding="utf-8")
    declared = re.search(r"^\s*fail_under\s*=\s*([0-9.]+)", pyproject, re.MULTILINE)
    assert declared, "pyproject declares no fail_under"
    assert record["pyproject_floor"] == float(declared.group(1)), (
        "the policy record's floor is not the floor pyproject still declares: the "
        "aggregate was quietly changed rather than documented"
    )
    assert isinstance(record["enforced"], bool)
    assert record["reason"], "the decision is not explained"
    assert record["enforced_where"], (
        "the record does not name where the floor is enforced"
    )


def test_enforced_aggregate_shortfall_is_nonqualifying(tmp_path: Path) -> None:
    """The same gate reddens the moment the policy says the floor is enforced.

    Enforcement is a config decision, not a code change, so the branch has to be
    exercised: a below-floor report under ``enforced: true`` must fail with its own
    reason code instead of printing a number and passing.
    """
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), root)
    outcome = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
        pyproject_path=root / "pyproject.toml",
        aggregate_policy={"enforced": True, "declared_in": "test"},
    )
    assert not outcome.qualifying
    assert AGGREGATE_BELOW_FLOOR in outcome.reasons


def test_advisory_aggregate_shortfall_still_qualifies(tmp_path: Path) -> None:
    """The documented state: reported, named, and not a gate on this denominator."""
    guard = _load_guard()
    root = _checkout(tmp_path, ("src/api", "src/engines"))
    report = _report(tmp_path, ("src/api/a.py", "src/engines/b.py"), root)
    outcome = guard.classify_combined_coverage(
        coverage_json_path=report,
        required_roots=("src/api", "src/engines"),
        checkout_root=root,
        pyproject_path=root / "pyproject.toml",
        aggregate_policy={
            "enforced": False,
            "declared_in": "budget",
            "enforced_where": "ci-standard",
        },
    )
    assert outcome.qualifying, outcome.reasons
    line = "\n".join(outcome.details)
    assert "not enforced" in line.lower() and "ci-standard" in line, line


def test_ratchet_refuses_keys_outside_the_bound_root(tmp_path: Path) -> None:
    """A report naming another tree fails the ratchet instead of averaging it in."""
    ratchet = _load_ratchet()
    root = _checkout(tmp_path, ("src/api",))
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "meta": {"timestamp": "2026-12-21T00:00:00"},
                "files": {
                    f"{root}/src/api/a.py": {
                        "summary": {"covered_lines": 90, "num_statements": 100}
                    },
                    "/home/runner/work/Other/Other/src/api/b.py": {
                        "summary": {"covered_lines": 0, "num_statements": 5000}
                    },
                },
                "totals": {"percent_covered": 1.8},
            }
        ),
        encoding="utf-8",
    )
    budget = _budget(tmp_path, 84.3)
    assert (
        ratchet.main(
            [
                "--coverage-json",
                str(report),
                "--budget-json",
                str(budget),
                "--checkout-root",
                str(root),
            ]
        )
        == 1
    )


def test_ratchet_binds_absolute_runner_keys_to_the_root(tmp_path: Path) -> None:
    """The CI report shape: absolute keys under the workspace root must measure."""
    ratchet = _load_ratchet()
    root = _checkout(tmp_path, ("src/api",))
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "meta": {"timestamp": "2026-12-21T00:00:00"},
                "files": {
                    f"{root}/src/api/routes/a.py": {
                        "summary": {"covered_lines": 90, "num_statements": 100}
                    }
                },
                "totals": {"percent_covered": 90.0},
            }
        ),
        encoding="utf-8",
    )
    assert (
        ratchet.main(
            [
                "--coverage-json",
                str(report),
                "--budget-json",
                str(_budget(tmp_path, 84.3)),
                "--checkout-root",
                str(root),
            ]
        )
        == 0
    )


def test_ratchet_requires_a_directory_as_its_root(tmp_path: Path) -> None:
    ratchet = _load_ratchet()
    report = tmp_path / "coverage.json"
    _write_report(report, 90.0)
    assert (
        ratchet.main(
            [
                "--coverage-json",
                str(report),
                "--budget-json",
                str(_budget(tmp_path, 84.3)),
                "--checkout-root",
                str(tmp_path / "nope"),
            ]
        )
        == 2
    )


def test_nesting_the_download_hides_every_shard_file() -> None:
    """The layout trap that kept #16701 invisible, stated as a contract.

    Measured on run 50774347278: all five ``.coverage.*`` files were in the artifacts
    (``coverage-shard-api/.coverage_shards/.coverage.api`` and so on), yet the gate
    reported ``0/5 declared shard data file(s) present under .coverage_shards`` —
    because the download target plus ``merge-multiple`` nests the artifacts one level
    deeper than the directory the gate reads. Each shard therefore keeps its own
    artifact-named subdirectory and the gate resolves members from that root.
    """
    download = _step("Download all coverage shards", "coverage-combine-ratchet")
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert STAGING_DIRNAME in str(download.get("with", {}).get("path", ""))
    assert f'--staging-dir "$GITHUB_WORKSPACE/{STAGING_DIRNAME}"' in block, (
        "the gate must resolve the staging dir from the checkout root, not from a "
        "path that nests the artifacts out of sight"
    )


def test_combine_step_derives_the_member_contract_from_the_guard() -> None:
    """The gate names shards; the guard decides what a shard must have carried.

    Hard-coding data paths in the workflow let the expectation drift from what the
    shard jobs actually write — the ``0/5 declared shard data file(s)`` report on run
    50774347278 was that drift made visible, five days late (#16701).
    """
    guard = _load_guard()
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert "check_heavy_shard_outcome.py" in block, (
        "the combine step hand-rolls its own presence test instead of reusing the "
        "guard's evidence logic (#16701)"
    )
    assert block.index("check_heavy_shard_outcome.py") < block.index(
        "coverage combine"
    ), (
        "the shard data files must be verified before `coverage combine` merges a "
        "partial input set"
    )
    assert ".coverage_shards" not in block, (
        "the combine gate hard-codes shard data paths instead of declaring shards"
    )
    for name in SHARD_NAMES:
        assert guard.shard_data_member(name) == f".coverage_shards/.coverage.{name}"
        assert name in block, f"combine step does not declare the {name} shard"


# ---------------------------------------------------------------------------
# Each job must own the interpreter the scripts it runs import into.
# ---------------------------------------------------------------------------

# The jobs that invoke the coverage-lane scripts. ``actions/setup-python`` hands
# each job its own empty toolcache interpreter, so a module-scope import in a CI
# script is a requirement on *that* job, never on a sibling that happens to
# install the project.
SCRIPT_CONSUMER_JOBS = (
    "coverage-shard",
    "gl-render-coverage",
    "coverage-combine-ratchet",
)
LANE_SCRIPTS = (GUARD_SCRIPT, RATCHET_SCRIPT)


def _requirement_names(text: str) -> set[str]:
    """Normalised distribution names declared one per line (pyproject/lock)."""
    names: set[str] = set()
    for line in text.splitlines():
        if line.lstrip().startswith(("#", "-")):
            continue
        match = re.match(r"\s*([A-Za-z0-9_.\-]+)", line)
        if match:
            names.add(match.group(1).lower().replace("-", "_"))
    return names


def _pyproject_import_roots() -> set[str]:
    """Names a project install (``pip install -e .``) pulls into the interpreter."""
    import tomllib

    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    text = "\n".join(
        [
            *project.get("dependencies", []),
            *(
                requirement
                for extra in project.get("optional-dependencies", {}).values()
                for requirement in extra
            ),
        ]
    )
    return _requirement_names(text)


def _module_scope_import_roots(source: Path) -> set[str]:
    """Top-level modules *source* imports at module scope, minus the stdlib.

    These are loaded the instant the file is imported, so they are exactly what a
    job must have installed before it may invoke the script.
    """
    tree = ast.parse(source.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return {root for root in roots if root not in sys.stdlib_module_names}


def _installed_roots(prefix: str) -> set[str]:
    """Import roots the ``pip`` commands in *prefix* make available."""
    roots: set[str] = set()
    for line in prefix.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if "pip install" not in line:
            continue
        if re.search(r"\s(-e|--editable)\b", line):
            roots |= _pyproject_import_roots()
        for lock in re.findall(r"\s-r\s+([^\s'\"]+)", line):
            lock_path = ROOT / lock
            if lock_path.is_file():
                roots |= _requirement_names(lock_path.read_text(encoding="utf-8"))
        for token in line.replace('"', " ").replace("'", " ").split():
            if not token.startswith("-"):
                roots.add(token.lower().replace("-", "_"))
    return roots


def _call_prefixes(job_id: str, script_name: str) -> list[tuple[str, str]]:
    """``(step name, text that ran before it)`` for each call to *script_name*."""
    prefixes: list[tuple[str, str]] = []
    history: list[str] = []
    for step in _steps(job_id):
        text = str(step.get("run", ""))
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.lstrip().startswith("#"):
                continue
            if script_name in line and "pip install" not in line:
                prefixes.append(
                    (str(step.get("name")), "\n".join([*history, *lines[:index]]))
                )
        history.append(text)
    return prefixes


def test_every_lane_script_call_site_installs_what_the_script_imports() -> None:
    """A bare-runner job cannot import what it never installed.

    ``coverage-combine-ratchet`` installs nothing but ``coverage``, inline and
    immediately before it shells out to ``coverage`` — the job's own proof that
    its interpreter arrives empty. The guard was stdlib-only for exactly that
    reason, so giving it a module-scope third-party import without updating the
    consumer kills the weekly combine gate in its first step with
    ``ModuleNotFoundError``, on a workflow that never runs on ``pull_request``
    and therefore shows up as green CI (#16701).
    """
    checked = 0
    for source in LANE_SCRIPTS:
        roots = _module_scope_import_roots(source)
        for job_id in SCRIPT_CONSUMER_JOBS:
            for step_name, prefix in _call_prefixes(job_id, source.name):
                missing = sorted(roots - _installed_roots(prefix))
                assert not missing, (
                    f"job {job_id!r} step {step_name!r} runs {source.name}, which "
                    f"imports {sorted(roots)} at module scope, but nothing before "
                    f"that step installs {missing}"
                )
                checked += 1
    assert checked >= 4, (
        f"only {checked} call sites were checked; the coverage lane changed shape "
        "and this contract may no longer cover it"
    )


# ---------------------------------------------------------------------------
# Diagnostics must survive a red guard.
# ---------------------------------------------------------------------------


def _runs_after_a_red_step(step: dict) -> bool:
    """Mirror GitHub's step gating: no ``if`` means "prior steps succeeded"."""
    condition = str(step.get("if", "")).strip()
    if not condition:
        return False
    return "always()" in condition


@pytest.mark.parametrize(
    ("job_id", "step_name"),
    [
        ("coverage-shard", "Upload coverage shard"),
        ("gl-render-coverage", "Upload GL renderer coverage shard"),
    ],
)
def test_shard_diagnostics_upload_when_the_guard_is_red(
    job_id: str, step_name: str
) -> None:
    """A red guard is exactly when the evidence is needed (#16701).

    Without ``if: always()`` the upload is skipped the moment the guard reddens
    the step, so the run reports a cause it cannot be re-checked against.
    """
    step = _step(step_name, job_id)
    assert _runs_after_a_red_step(step), (
        f"{job_id}/{step_name} is skipped when the shard guard reddens the step, "
        "losing the JUnit report and shard log that explain the failure"
    )


@pytest.mark.parametrize(
    ("job_id", "step_name"),
    [
        ("coverage-shard", "Upload coverage shard"),
        ("gl-render-coverage", "Upload GL renderer coverage shard"),
    ],
)
def test_uploaded_diagnostics_include_junit_and_log(
    job_id: str, step_name: str
) -> None:
    paths = str(_step(step_name, job_id).get("with", {}).get("path", ""))
    assert "coverage_junit_" in paths, f"{job_id} uploads no JUnit report"
    assert "coverage_output_" in paths, f"{job_id} uploads no shard log"


# ---------------------------------------------------------------------------
# The combined ratchet still owns every budget judgement.
# ---------------------------------------------------------------------------


def _load_ratchet() -> ModuleType:
    """Load ``package_coverage_ratchet.py`` by path (never via ``sys.path``)."""
    spec = importlib.util.spec_from_file_location("_pkg_cov_ratchet", RATCHET_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _write_report(path: Path, percent: float) -> None:
    statements = 1000
    covered = int(statements * percent / 100.0)
    path.write_text(
        json.dumps(
            {
                "meta": {"timestamp": "2026-12-21T00:00:00"},
                "files": {
                    "src/api/routes/a.py": {
                        "summary": {
                            "covered_lines": covered,
                            "num_statements": statements,
                        }
                    }
                },
                "totals": {"percent_covered": percent},
            }
        ),
        encoding="utf-8",
    )


def _budget(tmp_path: Path, floor: float) -> Path:
    budget = tmp_path / "budget.json"
    budget.write_text(
        json.dumps(
            {
                "coverage_gates": [
                    {
                        "name": "api-routes",
                        "path": "src/api/routes/",
                        "min_coverage": floor,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return budget


def test_ratchet_rejects_a_package_below_its_floor(tmp_path: Path) -> None:
    """The combined step is the only place a coverage budget is decided.

    ``--cov-fail-under=0`` on a shard moves that judgement here, so a ratchet that
    silently stopped rejecting would make the whole pipeline a no-op.
    """
    ratchet = _load_ratchet()
    report = tmp_path / "coverage.json"
    _write_report(report, 61.0)
    assert (
        ratchet.main(
            [
                "--coverage-json",
                str(report),
                "--budget-json",
                str(_budget(tmp_path, 84.3)),
            ]
        )
        == 1
    )


def test_ratchet_accepts_a_package_at_or_above_its_floor(tmp_path: Path) -> None:
    ratchet = _load_ratchet()
    report = tmp_path / "coverage.json"
    _write_report(report, 90.0)
    assert (
        ratchet.main(
            [
                "--coverage-json",
                str(report),
                "--budget-json",
                str(_budget(tmp_path, 84.3)),
            ]
        )
        == 0
    )


def test_ratchet_rejects_a_report_that_loses_a_package(tmp_path: Path) -> None:
    """Zero matching files is a failure, not a vacuous pass."""
    ratchet = _load_ratchet()
    report = tmp_path / "coverage.json"
    _write_report(report, 90.0)
    budget = tmp_path / "budget.json"
    budget.write_text(
        json.dumps(
            {
                "coverage_gates": [
                    {"name": "deploy", "path": "src/deployment/", "min_coverage": 0.0}
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        ratchet.main(["--coverage-json", str(report), "--budget-json", str(budget)])
        == 1
    )


def test_combine_step_runs_the_ratchet_unmasked() -> None:
    """A ratchet behind ``|| true`` is a disabled ratchet."""
    block = _run_block(
        "Evaluate the per-package coverage ratchet", "coverage-combine-ratchet"
    )
    assert "package_coverage_ratchet.py" in block
    assert "--budget-json" in block
    assert "|| true" not in block, "the combined ratchet verdict is discarded"
    combine_block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert "coverage combine" in combine_block, (
        "the shard files are never combined into one report before the budget check"
    )


def test_both_budget_judgements_run_regardless_of_the_other() -> None:
    """Neither the ratchet nor the root gate may be skipped by the other's exit.

    Measured on run 50785520464: the ratchet shared a step with the combine, so that
    step's own exit status decided whether the bound-root gate and the aggregate receipt
    ever ran — a dropped package floor silently removed the other judgement, which is
    the no-op this issue exists to eliminate (#16701).
    """
    for name in (
        "Evaluate the per-package coverage ratchet",
        "Assert every declared source root is covered",
    ):
        step = _step(name, "coverage-combine-ratchet")
        assert _runs_after_a_red_step(step), (
            f"{name} is skipped once an earlier step in the job exits nonzero, so its "
            "verdict stops existing"
        )
    ratchet = _run_block(
        "Evaluate the per-package coverage ratchet", "coverage-combine-ratchet"
    )
    assert "--checkout-root" in ratchet, "the ratchet denominator is not bound"
    root = _run_block(
        "Assert every declared source root is covered", "coverage-combine-ratchet"
    ).replace("\\\n", " ")
    assert "--aggregate-policy" in root and "--pyproject-fail-under" in root, (
        "the aggregate receipt is not produced by the always-run gate"
    )


def test_ratchet_still_runs_when_a_shard_is_red() -> None:
    """Refusing to *ratchet up* must not skip the *evaluation* of the budget.

    main skipped the whole job; the fix must not replace that with an early
    ``exit 1`` that leaves ``package_coverage_ratchet.py`` unreached, or the
    combined budget is silently un-evaluated again.
    """
    steps = _steps("coverage-combine-ratchet")
    names = [str(s.get("name", "")) for s in steps]
    ratchet_at = next(
        i
        for i, n in enumerate(names)
        if "package_coverage_ratchet.py" in str(steps[i].get("run", ""))
    )
    for index, step in enumerate(steps):
        if index >= ratchet_at:
            break
        run = str(step.get("run", ""))
        if "needs.coverage-shard.result" in run or "SHARD_RESULT" in run:
            assert "exit 1" not in run, (
                f"{step.get('name')} reddens the job before the ratchet evaluates, "
                "so the combined budget stops being reported (#16701)"
            )
    verdict = [
        s
        for s in steps
        if "exit 1" in str(s.get("run", "")) and _runs_after_a_red_step(s)
    ]
    assert verdict, (
        "no final step turns the recorded shard verdict red after the ratchet ran"
    )


def test_declared_budget_file_carries_the_package_floors() -> None:
    """The combine gate consumes the repo's real budget, not an inline number."""
    budget = json.loads(BUDGET_JSON.read_text(encoding="utf-8"))
    gates = budget.get("coverage_gates") or []
    assert gates, "scripts/config/mypy_exclusion_budget.json declares no coverage gate"
    assert all(float(g["min_coverage"]) > 0 for g in gates), (
        "a zero floor turns a package gate into a no-op"
    )
