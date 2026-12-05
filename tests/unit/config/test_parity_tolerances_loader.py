"""Unit tests for the registered parity-tolerance budget accessor (#15794).

The contract under test: ``src/config/parity_tolerances.yaml`` is the single
record of every cross-engine acceptance budget, so a gate must refuse a
caller-supplied threshold that is looser than what that file records.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    registered_maximum,
    require_within_registered_budget,
)

pytestmark = [pytest.mark.unit]

_COMMITTED = Path(__file__).resolve().parents[3] / "src/config/parity_tolerances.yaml"


def _registry(tmp_path: Path, body: str) -> Path:
    """Write a tolerances document and return its path."""
    path = tmp_path / "parity_tolerances.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_committed_registry_reads_every_recorded_budget() -> None:
    """Each regime/bound in the shipped file resolves to its recorded maximum."""
    expected = {
        ("prescribed_kinematics", "landmark_error_mm"): 0.1,
        ("prescribed_kinematics", "angular_error_mrad"): 1.0,
        ("instantaneous_dynamics", "relative_l2"): 1.0e-3,
        ("instantaneous_dynamics", "torque_floor_nm"): 0.01,
        ("grip_flexible_shaft", "loop_closure_mm"): 1.0,
        ("grip_flexible_shaft", "tip_deflection_mm"): 2.0,
        ("grip_flexible_shaft", "modal_frequency_relative_error"): 0.01,
        ("ground_contact", "net_impulse_relative_error"): 0.03,
        ("ground_contact", "cop_rms_mm"): 10.0,
        ("ground_contact", "vertical_load_threshold_n"): 50.0,
    }
    for (budget, bound), maximum in expected.items():
        value = registered_maximum(budget, bound)
        assert value == pytest.approx(maximum, abs=0.0), f"{budget}.{bound}"


def test_registered_maximum_requires_the_document_to_be_readable() -> None:
    """A missing document fails closed instead of silently returning a default."""
    with pytest.raises(ParityToleranceError, match="missing|unreadable"):
        registered_maximum(
            "ground_contact", "cop_rms_mm", path=_COMMITTED.parent / "nope.yaml"
        )


def test_registered_maximum_rejects_unknown_budget_and_bound() -> None:
    """Typo protection: an unrecorded regime or bound is an error, not a zero."""
    with pytest.raises(ParityToleranceError, match="counterfactual"):
        registered_maximum("counterfactual", "relative_l2")
    with pytest.raises(ParityToleranceError, match="no_such_bound"):
        registered_maximum("instantaneous_dynamics", "no_such_bound")


def test_registered_maximum_rejects_a_document_without_schema_two(
    tmp_path: Path,
) -> None:
    """The v2 gate contract is refused before any budget is read."""
    path = _registry(
        tmp_path, 'version: 1\nregimes:\n  ground_contact: {"bounds": {}}\n'
    )
    with pytest.raises(ParityToleranceError, match="schema_version"):
        registered_maximum("ground_contact", "cop_rms_mm", path=path)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            'schema_version: "2.0.0"\nregimes:\n  ground_contact: {}\n', id="no-bounds"
        ),
        pytest.param(
            'schema_version: "2.0.0"\nregimes:\n  ground_contact:\n    bounds:\n'
            "      cop_rms_mm:\n        max: ten\n",
            id="non-numeric-max",
        ),
        pytest.param(
            'schema_version: "2.0.0"\nregimes:\n  ground_contact:\n    bounds:\n'
            "      cop_rms_mm:\n        max: true\n",
            id="bool-max",
        ),
        pytest.param(
            'schema_version: "2.0.0"\nregimes:\n  ground_contact:\n    bounds:\n'
            "      cop_rms_mm:\n        max: -1.0\n",
            id="negative-max",
        ),
    ],
)
def test_malformed_budgets_fail_closed(tmp_path: Path, body: str) -> None:
    """A budget that cannot be interpreted cannot be trusted to pass a gate."""
    with pytest.raises(ParityToleranceError):
        registered_maximum(
            "ground_contact", "cop_rms_mm", path=_registry(tmp_path, body)
        )


def test_require_within_accepts_tighter_and_equal_thresholds() -> None:
    """A stricter threshold than the record is always allowed, unchanged."""
    good = [
        (1.0e-3, "instantaneous_dynamics", "relative_l2"),
        (1.0e-9, "instantaneous_dynamics", "relative_l2"),
        (50.0, "ground_contact", "vertical_load_threshold_n"),
    ]
    for value, budget, bound in good:
        assert require_within_registered_budget(value, budget, bound) == value


def test_require_within_refuses_a_loosened_budget_with_provenance() -> None:
    """The refusal names the record, the received value, and where to change it."""
    with pytest.raises(ParityToleranceError) as raised:
        require_within_registered_budget(
            1.0e9, "instantaneous_dynamics", "relative_l2", parameter="relative_l2_tol"
        )
    text = str(raised.value)
    assert "instantaneous_dynamics.relative_l2" in text
    assert "relative_l2_tol" in text
    assert "0.001" in text and "1000000000.0" in text
    assert "parity_tolerances.yaml" in text


def test_require_within_applies_the_recorded_unit_scale() -> None:
    """A gate holding metres is still bound by the recorded millimetre budget."""
    tight = require_within_registered_budget(
        1.0e-3, "grip_flexible_shaft", "loop_closure_mm", unit_scale=1.0e-3
    )
    assert tight == 1.0e-3
    with pytest.raises(ParityToleranceError, match="0.001"):
        require_within_registered_budget(
            2.0e-3, "grip_flexible_shaft", "loop_closure_mm", unit_scale=1.0e-3
        )


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0e-3, float("nan"), float("inf"), True, "0.001", None],
)
def test_require_within_rejects_non_positive_and_non_numeric(value: object) -> None:
    """Only a finite positive number can stand in for a recorded budget."""
    with pytest.raises((ParityToleranceError, TypeError)):
        require_within_registered_budget(
            value,
            "instantaneous_dynamics",
            "relative_l2",  # type: ignore[arg-type]
        )
