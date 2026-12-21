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
import json
import re
import sys
from pathlib import Path
from types import ModuleType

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

# The data file each shard is contracted to leave behind: the four matrix shards
# plus the isolated GL renderer worker.
SHARD_DATA_NAMES = (
    ".coverage.shared",
    ".coverage.engines",
    ".coverage.api",
    ".coverage.deploy",
    ".coverage.glrender",
)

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


def _runner_report(tmp_path: Path, files: tuple[str, ...]) -> Path:
    """A ``coverage json`` report in the shape CI actually writes (absolute keys).

    Measured on run 50774347278's five-shard artifact set: ``coverage combine`` +
    ``coverage json`` key every file as
    ``/home/runner/work/UpstreamDrift/UpstreamDrift/src/...``, and the root gate
    answered ``no measured file under: src/api, src/shared/python, src/engines,
    src/deployment`` for a report in which the ratchet had just measured 120 030
    statements across exactly those roots.
    """
    runner = "/home/runner/work/UpstreamDrift/UpstreamDrift"
    payload: dict[str, object] = {
        "meta": {},
        "files": {f"{runner}/{f}": {} for f in files},
    }
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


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
    exit_code, _junit, _cov = _invoke_pytest(
        tmp_path, "def test_pinned_renderer_node():\n    assert True\n"
    )
    outcome = _outcome(
        guard, tmp_path, exit_code, require_executed=("test_pinned_renderer_node",)
    )
    assert outcome.qualifying, outcome.reasons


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
        guard, tmp_path, exit_code, require_executed=("test_pinned_renderer_node",)
    )
    assert not with_evidence.qualifying
    assert MISSING_EVIDENCE in with_evidence.reasons
    assert with_evidence.executed == 1


def test_gl_worker_demands_executed_renderer_proof() -> None:
    """An all-skipped GL worker is a failure, not a green GL lane.

    ``mujoco.Renderer`` can only be proven to have run from the JUnit case list,
    so the shard call has to name the evidence it requires.
    """
    block = _run_block(
        "Run pinned renderer tests on a headless GL worker", "gl-render-coverage"
    )
    assert "--require-executed" in block, (
        "the GL worker accepts a shard in which every renderer case was skipped"
    )


def _required_evidence_patterns() -> list[str]:
    block = _run_block(
        "Run pinned renderer tests on a headless GL worker", "gl-render-coverage"
    ).replace("\\\n", " ")
    return re.findall(r"--require-executed\s+([^\s\\]+)", block)


def _renderer_junit(tmp_path: Path) -> Path:
    """A JUnit report shaped exactly like the GL worker's real output.

    Run 50766100923 writes ids as ``dotted.module::test_name`` — no ``.py`` — so
    this fixture is the contract the workflow's patterns are checked against.
    """
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" errors="0" '
        'failures="0" skipped="0" tests="3" time="1">'
        '<testcase classname="tests.unit.engines.mujoco.test_force_glyphs" '
        'name="test_offscreen_pixel_test_renders_arrow_colour" time="0.1"/>'
        '<testcase classname="tests.unit.engines.mujoco.test_force_glyphs" '
        'name="test_rendered_arrow_reaches_the_same_height_as_a_capsule" time="0.1"/>'
        '<testcase classname="tests.unit.engines.physics_engines.mujoco.'
        'mujoco_humanoid_golf.test_renderer_lifecycle_12884" '
        'name="test_sim_widget_viewport_survives_a_second_model_load" time="0.1"/>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    return junit


def test_required_evidence_patterns_are_satisfiable(tmp_path: Path) -> None:
    """The workflow's own patterns must match a real renderer report.

    A pattern that can never match turns the GL worker permanently red: fail-closed
    but useless as a receipt. A ``.py`` suffix is the trap, because pytest's
    ``classname`` is a dotted module path.
    """
    guard = _load_guard()
    patterns = _required_evidence_patterns()
    assert patterns, "the GL worker names no required evidence"
    for pattern in patterns:
        assert not pattern.endswith(".py"), (
            f"--require-executed {pattern} can never match a JUnit testcase id "
            "(classname is a dotted module path, not a file)"
        )
    outcome = guard.classify_shard(
        junit_path=_renderer_junit(tmp_path),
        pytest_exit_code=0,
        coverage_file=None,
        require_executed=tuple(patterns),
    )
    assert outcome.qualifying, f"{outcome.reasons}: {outcome.details}"


def test_unexecuted_evidence_fails_closed_on_a_real_report(tmp_path: Path) -> None:
    """Any evidence the shard cannot point at an executed case for fails."""
    guard = _load_guard()
    outcome = guard.classify_shard(
        junit_path=_renderer_junit(tmp_path),
        pytest_exit_code=0,
        coverage_file=None,
        require_executed=("test_a_renderer_module_that_never_ran",),
    )
    assert not outcome.qualifying
    assert MISSING_EVIDENCE in outcome.reasons


# ---------------------------------------------------------------------------
# The combine input set: five named shard files, not one directory.
# ---------------------------------------------------------------------------


def _shard_dir(tmp_path: Path, names: tuple[str, ...]) -> Path:
    shard_dir = tmp_path / ".coverage_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (shard_dir / name).write_text("coverage-data", encoding="utf-8")
    return shard_dir


def test_all_five_shard_data_files_qualify(tmp_path: Path) -> None:
    guard = _load_guard()
    shard_dir = _shard_dir(tmp_path, SHARD_DATA_NAMES)
    outcome = guard.classify_coverage_shard_files(
        shard_dir=shard_dir, required_files=SHARD_DATA_NAMES
    )
    assert outcome.qualifying, outcome.reasons


@pytest.mark.parametrize("missing", SHARD_DATA_NAMES)
def test_missing_any_one_shard_data_file_is_nonqualifying(
    tmp_path: Path, missing: str
) -> None:
    """``coverage combine`` happily merges whatever arrived (#16701).

    A root-level presence check cannot see this: the directory exists, four of
    five files exist, and the combined report is silently partial.
    """
    guard = _load_guard()
    present = tuple(n for n in SHARD_DATA_NAMES if n != missing)
    shard_dir = _shard_dir(tmp_path, present)
    outcome = guard.classify_coverage_shard_files(
        shard_dir=shard_dir, required_files=SHARD_DATA_NAMES
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons
    assert missing in outcome.details[0]


def test_empty_shard_directory_is_nonqualifying(tmp_path: Path) -> None:
    guard = _load_guard()
    (tmp_path / ".coverage_shards").mkdir()
    outcome = guard.classify_coverage_shard_files(
        shard_dir=tmp_path / ".coverage_shards", required_files=SHARD_DATA_NAMES
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons


def test_truncated_shard_data_file_is_nonqualifying(tmp_path: Path) -> None:
    """A zero-byte data file is a shard that died before saving coverage."""
    guard = _load_guard()
    shard_dir = _shard_dir(tmp_path, SHARD_DATA_NAMES)
    (shard_dir / ".coverage.engines").write_text("", encoding="utf-8")
    outcome = guard.classify_coverage_shard_files(
        shard_dir=shard_dir, required_files=SHARD_DATA_NAMES
    )
    assert not outcome.qualifying
    assert INCOMPLETE_COVERAGE in outcome.reasons


def test_downloaded_shards_land_where_the_gate_looks() -> None:
    """The artifact set carries its own ``.coverage_shards/`` prefix (#16701).

    Measured on run 50774347278: all five ``.coverage.*`` files were in the
    artifacts (``coverage-shard-api/.coverage_shards/.coverage.api`` and so on), yet
    the gate reported ``0/5 declared shard data file(s) present under
    .coverage_shards`` — because ``path: .coverage_shards`` plus
    ``merge-multiple: true`` nests them one directory deeper, where neither the gate
    nor ``coverage combine`` can see them. main's combine step was broken the same
    way and simply never got the chance to say so.
    """
    step = _step("Download all coverage shards", "coverage-combine-ratchet")
    body = step.get("with") or {}
    assert str(body.get("path", "")).strip() in {".", "./"}, (
        "merging the artifacts into a subdirectory nests their own "
        f".coverage_shards/ prefix: path={body.get('path')!r}"
    )
    assert body.get("merge-multiple") is True, (
        "without merge-multiple each shard lands in its own artifact-named directory"
    )
    block = _run_block(
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert "--coverage-dir .coverage_shards" in block, (
        "the gate must look in the directory the merged layout actually produces"
    )


def test_combine_step_checks_the_named_shard_files_before_combining() -> None:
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
    for name in SHARD_DATA_NAMES:
        assert name in block, f"combine step does not require the shard file {name}"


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
        "Combine coverage and evaluate ratchet", "coverage-combine-ratchet"
    )
    assert "package_coverage_ratchet.py" in block
    assert "--budget-json" in block
    assert "|| true" not in block, "the combined ratchet verdict is discarded"
    assert "coverage combine" in block, (
        "the shard files are never combined into one report before the budget check"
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
