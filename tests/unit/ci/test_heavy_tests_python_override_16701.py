"""Regression checks for heavy-tests-opt-in.yml python_version handling (#16701)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/heavy-tests-opt-in.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _load_workflow() -> dict[str, Any]:
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _find_step_index(steps: list[dict[str, Any]], name: str) -> int:
    for idx, step in enumerate(steps):
        if step.get("name") == name:
            return idx
    raise AssertionError(f"Step {name!r} not found in run-heavy-tests")


def test_python_version_input_defaults_to_matrix_default() -> None:
    """Manual dispatch default must preserve per-engine matrix Python versions."""
    wf = _load_workflow()
    on_block = wf.get("on", wf.get(True, {}))
    py_input = on_block["workflow_dispatch"]["inputs"]["python_version"]
    assert py_input["default"] == "default"
    assert py_input["options"] == ["default", "3.10", "3.11", "3.12"]


def test_heavy_tests_setup_and_summary_respect_default_sentinel() -> None:
    """Neither Set up Python nor summary echo may let 'default' override matrix."""
    wf = _load_workflow()
    job = wf["jobs"]["run-heavy-tests"]
    steps = job["steps"]

    setup_step = steps[_find_step_index(steps, "Set up Python")]
    py_expr = str(setup_step["with"]["python-version"])
    assert "inputs.python_version != 'default'" in py_expr
    assert "matrix.python-version" in py_expr

    summary_steps = [
        s for s in steps if "Python version:" in str(s.get("run", ""))
    ]
    assert summary_steps, "Expected summary step printing Python version"
    for step in summary_steps:
        run_text = str(step["run"])
        assert "inputs.python_version != 'default'" in run_text
        assert "matrix.python-version" in run_text


def test_drake_matrix_keeps_312_and_validates_override_before_install() -> None:
    """Drake stays on Python 3.12 and incompatible explicit overrides fail early."""
    wf = _load_workflow()
    job = wf["jobs"]["run-heavy-tests"]
    matrix_entries = job["strategy"]["matrix"]["include"]
    drake_entries = [e for e in matrix_entries if e.get("engine") == "drake"]
    assert len(drake_entries) == 1
    assert drake_entries[0]["python-version"] == "3.12"

    steps = job["steps"]
    validate_idx = _find_step_index(
        steps, "Validate Python version compatibility with engine lane"
    )
    setup_idx = _find_step_index(steps, "Set up Python")
    install_idx = _find_step_index(steps, "Install reviewed Drake builds (drake lane)")
    assert validate_idx < setup_idx < install_idx

    validate_run = str(steps[validate_idx]["run"])
    assert "drake" in validate_run
    assert "3.12" in validate_run
    assert "exit 1" in validate_run

    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert "drake>=1.57,<1.59" in pyproject_text
