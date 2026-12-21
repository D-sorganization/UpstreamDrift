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
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "heavy-tests-opt-in.yml"
GUARD_SCRIPT = ROOT / "scripts" / "ci" / "check_heavy_shard_outcome.py"

# The four outcomes that must never qualify, and the code each one emits.
COLLECTION_FAILED = "collection_failed"
PROCESS_CRASHED = "process_crashed"
NO_TESTS_SELECTED = "no_tests_selected"
INCOMPLETE_COVERAGE = "incomplete_coverage"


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

    return subprocess.run(
        [sys.executable, "-m", "pytest", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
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
    assert exit_code in (-6, 134), "fixture must actually abort"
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


def test_combined_coverage_missing_root_is_nonqualifying(tmp_path: Path) -> None:
    """The combine gate must reject coverage that lost a whole source root."""
    guard = _load_guard()
    (tmp_path / "coverage.json").write_text(
        '{"meta": {}, "files": {"src/engines/a.py": {}}}', encoding="utf-8"
    )
    result = guard.classify_combined_coverage(
        coverage_json_path=tmp_path / "coverage.json",
        required_roots=("src/api", "src/engines"),
    )
    assert not result.qualifying
    assert INCOMPLETE_COVERAGE in result.reasons


def test_combined_coverage_with_all_roots_qualifies(tmp_path: Path) -> None:
    guard = _load_guard()
    (tmp_path / "coverage.json").write_text(
        '{"meta": {}, "files": {"src/api/a.py": {}, "src/engines/b.py": {}}}',
        encoding="utf-8",
    )
    result = guard.classify_combined_coverage(
        coverage_json_path=tmp_path / "coverage.json",
        required_roots=("src/api", "src/engines"),
    )
    assert result.qualifying, result.reasons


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
    """pyproject's ``fail_under = 75`` is a *combined*-report gate.

    Measured on run 50763266312: the deploy shard's own total is 36.5 %, so
    pytest's coverage threshold — not any test — was the only reason the step
    failed, and the guard faithfully reported ``test_failure`` for it. Per shard
    the threshold must be silenced so the real cause is what reddens a lane;
    ``package_coverage_ratchet.py`` in coverage-combine-ratchet still enforces it
    on the union.
    """
    for job_id in ("coverage-shard", "gl-render-coverage"):
        statements = _pytest_statements(job_id)
        assert statements, f"{job_id} runs no pytest"
        for statement in statements:
            assert "--cov-fail-under=0" in statement, (
                f"{job_id} lets the combined 75 % threshold redden a single shard, "
                "masking the real outcome"
            )
            # pyproject's global `timeout = 60` uses timeout_method = "thread",
            # which cannot interrupt mujoco's native mj_step: it kills the
            # process, taking the JUnit report and the coverage file with it.
            assert "--timeout=300" in statement, (
                f"{job_id} inherits the 60 s thread-method timeout and loses both "
                "the JUnit report and the coverage file on a slow native call"
            )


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
    assert "-m requires_gl" in gl_block or '-m "requires_gl"' in gl_block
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
