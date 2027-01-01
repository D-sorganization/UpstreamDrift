"""Heavy-lane install contract (#13017).

The 2026-10-18 heavy run failed every lane for three environmental reasons:

* the workflow ran ``pip install pinocchio pink``, which are unrelated PyPI
  projects (0.4.3 / 0.8.1) -- the robotics libraries are ``pin`` / ``pin-pink``
  -- so ``pinocchio.Model`` / ``buildModelFromUrdf`` did not exist;
* lanes installed into the runner's shared toolcache Python concurrently, so
  differing ``platformdirs`` versions corrupted each other's entry points
  (``No module named 'platformdirs.pytest_plugin'``);
* the lane never materialised ``vendor/ud-tools``, so ``build_hooks.py`` raised
  ``RuntimeError: Pinned Tools package roots are required for release/CI
  builds`` inside ``pip install -e .`` and killed ``Install Python
  dependencies`` on every scheduled run (#16701).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "heavy-tests-opt-in.yml"
DOCKERFILE = ROOT / "Dockerfile.heavy_test"
FETCH_PINNED_TOOLS = "./.github/actions/fetch-pinned-tools"


def _job_steps(job_id: str) -> list[dict]:
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return document["jobs"][job_id]["steps"]


def _step_index(steps: list[dict], name: str) -> int | None:
    return next(
        (index for index, step in enumerate(steps) if step.get("name") == name),
        None,
    )


def _fetch_index(steps: list[dict]) -> int | None:
    return next(
        (
            index
            for index, step in enumerate(steps)
            if FETCH_PINNED_TOOLS in str(step.get("uses", ""))
        ),
        None,
    )


def _load_parity() -> ModuleType:
    """Load the script by file path.

    Never put ``scripts/`` on ``sys.path``: it contains ``opensim`` and
    ``motion_capture`` packages that would shadow the real ones for every
    later test in the same process.
    """
    spec = importlib.util.spec_from_file_location(
        "_check_heavy_dep_parity", ROOT / "scripts" / "check_heavy_dep_parity.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parity = _load_parity()


def _pip_packages(path: Path) -> set[str]:
    return parity._extract_pip_packages(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [WORKFLOW, DOCKERFILE], ids=lambda p: p.name)
def test_robotics_packages_use_real_pypi_names(path: Path) -> None:
    pkgs = _pip_packages(path)
    assert "pin" in pkgs
    assert "pin-pink" in pkgs
    assert "pinocchio" not in pkgs, "PyPI 'pinocchio' is not the robotics library"
    assert "pink" not in pkgs, "PyPI 'pink' is not pin-pink"


def test_parity_script_canonical_names_are_real() -> None:
    assert {"pin", "pin-pink"} <= parity.CANONICAL_HEAVY_DEPS
    assert not {"pinocchio", "pink"} & parity.CANONICAL_HEAVY_DEPS


def test_workflow_installs_into_isolated_venv_before_pip() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    venv = re.search(r"python -m venv", text)
    first_pip = re.search(r"pip install --upgrade pip", text)
    assert venv and first_pip and venv.start() < first_pip.start()
    assert "GITHUB_PATH" in text


def test_heavy_lane_propagates_pytest_exit_status() -> None:
    run_step = next(
        step
        for step in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
            "run-heavy-tests"
        ]["steps"]
        if "Run heavy" in step.get("name", "")
    )
    assert "set -o pipefail" in run_step["run"]


def test_public_repo_routes_heavy_lanes_to_hosted_runner() -> None:
    step = next(
        step
        for step in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
            "pick-runner"
        ]["steps"]
        if step.get("id") == "check"
    )
    assert "ubuntu-latest" in step["run"]


@pytest.mark.parametrize(
    ("job_id", "install_step"),
    [
        ("run-heavy-tests", "Install Python dependencies"),
        ("coverage-shard", "Measure and save coverage shard"),
    ],
)
def test_project_install_is_preceded_by_pinned_tools_materialisation(
    job_id: str, install_step: str
) -> None:
    """``pip install -e .`` needs ``vendor/ud-tools`` present (#16701).

    ``build_hooks.py`` refuses the build whenever a required package root is
    missing, and CI checkouts deliberately skip submodules, so the job must run
    the canonical ``fetch-pinned-tools`` action first.
    """
    steps = _job_steps(job_id)
    install_index = _step_index(steps, install_step)
    assert install_index is not None, f"{job_id} no longer has step {install_step!r}"
    fetch_index = _fetch_index(steps)
    assert fetch_index is not None, (
        f"{job_id} installs the project with pip but never materialises "
        f"vendor/ud-tools; add `- uses: {FETCH_PINNED_TOOLS}` before "
        f"{install_step!r}."
    )
    assert fetch_index < install_index, (
        f"{job_id} materialises vendor/ud-tools at step {fetch_index}, after "
        f"the project install at step {install_index}."
    )


def test_pinned_tools_step_matches_the_engine_selection_gate() -> None:
    """An unselected engine lane skips checkout, so it must skip the fetch too.

    Otherwise ``fetch-pinned-tools`` asserts against an empty workspace and a
    ``workflow_dispatch`` for one engine reddens the three lanes it should skip.
    """
    steps = _job_steps("run-heavy-tests")
    fetch_index = _fetch_index(steps)
    assert fetch_index is not None
    install_index = _step_index(steps, "Install Python dependencies")
    assert install_index is not None
    assert steps[fetch_index].get("if") == steps[install_index].get("if"), (
        "the fetch step must carry the same engine-selection condition as the "
        "install step it protects"
    )


def _coverage_shard_commands() -> list[str]:
    """Return the shell commands the coverage-shard job runs, in order."""
    commands: list[str] = []
    for step in _job_steps("coverage-shard"):
        script = str(step.get("run", "")).replace("\\\n", " ")
        for line in script.splitlines():
            commands.extend(part.strip() for part in line.split("&&") if part.strip())
    return commands


def test_coverage_shard_installs_project_dependencies_and_fails_loudly() -> None:
    """The shard must install the project's runtime dependencies (#16701).

    ``pip install -e . --no-deps || true`` left ``numpy`` and every other
    runtime dependency missing, so every shard test errored at collection and
    the masked install never surfaced why.
    """
    installs = [
        c
        for c in _coverage_shard_commands()
        if re.search(r"""pip install\s.*-e\s+["']?\.""", c)
    ]
    assert installs, "coverage-shard no longer installs the project"
    for command in installs:
        assert "--no-deps" not in command, (
            "coverage-shard installs the project without its dependencies; "
            f"tests cannot import numpy et al.: {command!r}"
        )
        assert "|| true" not in command, (
            f"coverage-shard masks a failed project install: {command!r}"
        )


def test_coverage_shard_pytest_writes_data_despite_collection_errors() -> None:
    """One collection error must not erase a shard's coverage (#16701).

    pytest-cov saves data only after the test loop runs, and a collection
    error interrupts the session before it. Without
    ``--continue-on-collection-errors``, pytest exits 2 and writes no
    ``COVERAGE_FILE``, so the artifact upload finds nothing and
    ``Combine Coverage and Ratchet Gate`` fails on a missing directory.
    """
    pytest_runs = [c for c in _coverage_shard_commands() if "-m pytest" in c]
    assert pytest_runs, "coverage-shard no longer runs pytest"
    for command in pytest_runs:
        assert "--continue-on-collection-errors" in command, command


def test_coverage_shard_upload_includes_hidden_files_and_fails_if_missing() -> None:
    """Upload step must include hidden ``.coverage_shards/.coverage.*`` files (#16701).

    ``actions/upload-artifact`` defaults to ``include-hidden-files: false``,
    which silently drops ``.coverage_shards/.coverage.*`` (dot-prefixed dir
    and file), leaving ``Combine Coverage and Ratchet Gate`` with 0 artifacts.
    """
    steps = _job_steps("coverage-shard")
    upload_idx = _step_index(steps, "Upload coverage shard")
    assert upload_idx is not None, "coverage-shard missing Upload coverage shard step"
    with_cfg = steps[upload_idx].get("with", {})
    assert with_cfg.get("include-hidden-files") is True, (
        "Upload coverage shard must set include-hidden-files: true for .coverage_shards/.coverage.*"
    )
    assert with_cfg.get("if-no-files-found") == "error", (
        "Upload coverage shard must set if-no-files-found: error so missing coverage fails loudly"
    )


def test_manual_python_defaults_to_the_engine_matrix() -> None:
    """Manual dispatch must not force the 3.11 lanes' version onto Drake."""
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    dispatch = doc[True]["workflow_dispatch"]  # YAML 1.1 reads "on" as True.
    version = dispatch["inputs"]["python_version"]
    assert version["default"] == "matrix"
    assert set(version["options"]) == {"matrix", "3.11", "3.12"}
    job = doc["jobs"]["run-heavy-tests"]
    steps = job["steps"]
    resolver = next(step for step in steps if step.get("id") == "engine_python")
    setup = next(
        step for step in steps if "actions/setup-python@" in step.get("uses", "")
    )
    assert steps.index(resolver) < steps.index(setup)
    assert resolver["if"] == setup["if"]
    assert "inputs.engine == 'all' || inputs.engine == matrix.engine" in resolver["if"]
    assert resolver["env"] == {
        "ENGINE": "${{ matrix.engine }}",
        "DEFAULT_VERSION": "${{ matrix.python-version }}",
        "REQUESTED_VERSION": "${{ inputs.python_version }}",
    }
    resolved = "${{ steps.engine_python.outputs.version }}"
    assert setup["with"]["python-version"] == resolved
    summary = next(
        step for step in steps if step["name"] == "Summarize heavy test results"
    )
    assert resolved in summary["run"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="Workflow step needs Bash")
@pytest.mark.parametrize(
    ("engine", "requested", "expected"),
    [
        ("drake", "", "3.12"),
        ("drake", "matrix", "3.12"),
        ("drake", "3.11", None),
        ("drake", "3.12", "3.12"),
        ("pinocchio", "matrix", "3.11"),
        ("mujoco", "", "3.11"),
        ("jaxsim", "3.11", "3.11"),
        ("pinocchio", "3.12", "3.12"),
        ("mujoco", "3.10", None),
    ],
)
def test_heavy_engine_python_selection(
    tmp_path: Path, engine: str, requested: str, expected: str | None
) -> None:
    """Exercise the actual resolver without starting a runner or installing engines."""
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "run-heavy-tests"
    ]
    defaults = {
        r["engine"]: r["python-version"] for r in job["strategy"]["matrix"]["include"]
    }
    resolver = next((s for s in job["steps"] if s.get("id") == "engine_python"), None)
    assert resolver is not None, "Engine versions must be validated before setup"
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", resolver["run"]],
        env={
            "ENGINE": engine,
            "DEFAULT_VERSION": defaults[engine],
            "REQUESTED_VERSION": requested,
            "GITHUB_OUTPUT": str(output),
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if expected is None:
        assert result.returncode != 0
        assert not output.exists()
        assert requested in result.stdout
        assert engine in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert output.read_text(encoding="utf-8").strip() == f"version={expected}"
