"""Code-quality gates must fail the job, never warn and pass green (#15765).

The ``code-quality`` job is a required aggregate gate. A step carrying
``continue-on-error: true``, or a shell command ending in ``|| touch``, turns a
real checker failure into a green job, which is precisely the failure mode
#15765 exists to remove. Every step in the job is therefore expected to
propagate its non-zero status. The one exception is the first checkout attempt,
whose failure is decided by the fail-closed retry right after it (#17831).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = REPO_ROOT / ".github/workflows/ci-standard.yml"


def _code_quality_steps() -> list[dict[str, Any]]:
    """Return the steps of the ``code-quality`` job."""
    loaded = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))
    return loaded["jobs"]["code-quality"]["steps"]


def _step(name: str) -> dict[str, Any]:
    """Return one named step from the ``code-quality`` job."""
    found = next(step for step in _code_quality_steps() if step.get("name") == name)
    if not isinstance(found, dict):
        raise AssertionError(f"missing step {name!r}")
    return found


def test_no_code_quality_step_continues_on_error() -> None:
    """A tolerant step inside the gate can hide a real failure (#15765)."""
    steps = _code_quality_steps()
    tolerant = [i for i, step in enumerate(steps) if step.get("continue-on-error")]
    assert [steps[i].get("id") for i in tolerant] == ["checkout"], tolerant
    # test_ci_checkout_retry_17831.py holds the retry itself fail-closed.
    retry = steps[tolerant[0] + 1]
    assert retry["uses"] == steps[tolerant[0]]["uses"]
    assert retry["if"] == "steps.checkout.outcome != 'success'"


def test_code_quality_step_keeps_merge_base_history() -> None:
    """A depth-1 base fetch severs the merge base the diff anchors at."""
    script = str(_step("Code Quality Check")["run"])
    assert "run_code_quality_check.py" in script
    assert "--depth=1" not in script, script
    assert "--depth 1" not in script, script
    assert "--unshallow" in script, script


def test_matlab_quality_check_fails_the_job() -> None:
    """A non-zero MATLAB check must fail code-quality instead of being touched."""
    step = _step("MATLAB Quality Check")
    script = str(step["run"])
    assert "matlab_quality_check.py" in script
    assert "||" not in script, script
    assert "set -euo pipefail" in script, script
    assert step.get("shell") == "bash"
    assert step.get("continue-on-error") is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('<inertial pos="0 0 0.215" mass="9.800"', 0),
        ('<option gravity="0 0 -9.81"/>', 1),
        ('<body mass="9.800"/>; g = 9.81', 1),
    ],
)
def test_xml_mass_attribute_is_not_a_gravity_constant(line: str, expected: int) -> None:
    """A body mass of 9.8 kg is data; gravity literals are still reported."""
    from src.tools.code_quality_check import check_magic_numbers

    assert len(check_magic_numbers([line], Path("model.py"))) == expected
