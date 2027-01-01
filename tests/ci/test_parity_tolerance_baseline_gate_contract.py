"""Contract for the FC-032 parity tolerance ceiling gate (#17397).

The validator already refuses a loosened ceiling, but only when it is handed a
baseline. This test pins the shipped wiring: a CI step must exist, must pass the
base branch as ``--base-ref`` on pull requests, and must run after the
dependency install that provides PyYAML.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
STEP_NAME = "Parity Tolerance Ceiling vs Base Branch"
SCRIPT = "scripts/validate_parity_capability_matrix.py"
BASELINE_FLAG = '--base-ref "origin/${{ github.base_ref }}"'


def test_ci_standard_runs_the_parity_gate_against_the_base_branch() -> None:
    """The gate compares a pull request's ceilings with the base branch."""
    workflow = CI_STANDARD.read_text(encoding="utf-8")

    assert STEP_NAME in workflow
    assert SCRIPT in workflow
    assert BASELINE_FLAG in workflow
    assert 'if [ "${{ github.event_name }}" = "pull_request" ]' in workflow


def test_validator_declares_the_base_ref_flag() -> None:
    """The workflow flag matches the validator CLI contract."""
    validator = (REPO_ROOT / SCRIPT).read_text(encoding="utf-8")

    assert 'parser.add_argument("--base-ref"' in validator


def test_parity_gate_step_runs_after_the_dependency_install() -> None:
    """The step needs PyYAML, so it cannot precede the quality-tool install."""
    workflow = CI_STANDARD.read_text(encoding="utf-8")

    install = workflow.index("Generated Capability Atlas Freshness")
    gate = workflow.index(STEP_NAME)

    assert gate > install
