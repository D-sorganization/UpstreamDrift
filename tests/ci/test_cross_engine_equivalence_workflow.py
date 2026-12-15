"""Runtime dependencies required by the heavy force-overlay parity lane."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/cross-engine-equivalence.yml"


def test_pinocchio_force_overlay_installs_openmp_runtime() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    parity_job = jobs["force-overlay-parity"]
    steps = parity_job["steps"]

    runtime_setup = next(
        step
        for step in steps
        if step.get("name") == "Install Pinocchio runtime libraries"
    )
    assert runtime_setup["if"] == "matrix.engine == 'pinocchio'"
    assert "libgomp1" in runtime_setup["run"]


PARITY_FILE = "tests/cross_engine/test_pinocchio_mujoco_rnea_jacobian_parity.py"


def test_equivalence_lane_runs_rnea_jacobian_parity_file() -> None:
    # FIX-NEEDED #16715: the exact-model RNEA/Jacobian parity file never ran
    # anywhere in CI because no lane that installs both engines collects it.
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = data["jobs"]["equivalence"]["steps"]
    run_step = next(
        step
        for step in steps
        if step.get("name", "").startswith("Run contact-free cross-engine")
    )
    assert PARITY_FILE in run_step["run"]


def test_equivalence_lane_gates_on_parity_cases_not_skipped() -> None:
    # An all-skipped JUnit report must not green the gate (same #6881 pattern
    # as the JaxSim and GCV-16 assertions in this job).
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = data["jobs"]["equivalence"]["steps"]
    gate = next(
        step
        for step in steps
        if "RNEA and Jacobian parity cases actually ran" in step.get("name", "")
    )
    assert "scripts/ci/require_junit_test_passed.py" in gate["run"]
    assert (
        "tests.cross_engine.test_pinocchio_mujoco_rnea_jacobian_parity" in gate["run"]
    )
    assert "test_rnea_agrees_at_solver_precision[state0]" in gate["run"]


def test_parity_file_triggers_the_workflow_on_push_and_pr() -> None:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = data.get("on", data.get(True, {}))
    for event in ("push", "pull_request"):
        assert PARITY_FILE in triggers[event]["paths"], event
