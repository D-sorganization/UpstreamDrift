"""TDD unit tests for Track A4 staged torque-driven forward dynamics parity gate."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest

from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    registered_maximum,
)
from src.engines.physics_engines.opensim.python.motion_matching import (
    forward_dynamics_parity as fdp,
)

pytestmark = [pytest.mark.unit]


def _feet(left: float, right: float, loaded: bool = True) -> dict[str, np.ndarray]:
    """Build deterministic left/right vertical GRF arrays."""
    if not loaded:
        return {"left": np.full(20, left), "right": np.full(20, right)}
    z = np.zeros(5)
    return {
        "left": np.r_[z, np.full(15, left)],
        "right": np.r_[z, np.full(15, right)],
    }


def _passing_inputs() -> fdp.ForwardDynamicsStageInputs:
    """Build deterministic nominal inputs that pass all four A4 parity stages."""
    t = np.arange(20, dtype=np.float64) * 0.005
    q_ref = np.column_stack([np.sin(t), np.cos(t)])
    qd_ref = np.column_stack([np.cos(t), -np.sin(t)])
    tip_ref = np.column_stack([0.02 * t, np.zeros(20), -0.01 * t])
    cop_ref = np.column_stack([0.1 * np.sin(t), 0.05 * np.cos(t)])
    cop_sim = cop_ref + np.r_[np.full((5, 2), 0.5), np.full((15, 2), 0.003)]
    return fdp.ForwardDynamicsStageInputs(
        q_ref,
        q_ref + 2e-4,
        qd_ref,
        qd_ref + 2e-3,
        np.full((20, 3), 4e-4),
        tip_ref,
        tip_ref + 5e-4,
        np.array([4.5, 14.2, 31.0]),
        np.array([4.52, 14.12, 38.0]),
        0.005,
        _feet(400.0, 380.0),
        _feet(404.0, 374.3),
        cop_ref,
        cop_sim,
    )


def test_all_four_stages_pass_nominal_and_ignore_unloaded_cop() -> None:
    """Nominal trajectories pass all four stages in canonical order."""
    rep = fdp.evaluate_forward_dynamics_parity(_passing_inputs())
    assert rep.passed and rep.failed_stage is None and not rep.violations
    assert tuple(s.stage for s in rep.stages) == fdp.STAGE_ORDER
    assert all(s.passed and s.status == "passed" for s in rep.stages)
    m = {s.stage: s.metrics for s in rep.stages}
    assert m["free_motion"]["q_rms_rad"] <= 1e-3
    assert m["free_motion"]["qd_rms_rad_s"] <= 1e-2
    assert m["two_hand_closed_grip"]["max_grip_closure_m"] <= 1e-3
    assert m["flexible_shaft"]["max_tip_deflection_error_m"] <= 2e-3
    assert m["flexible_shaft"]["max_modal_freq_rel_error"] <= 0.01
    assert m["ground_contact"]["max_foot_impulse_rel_error"] <= 0.03
    assert m["ground_contact"]["cop_rms_m"] <= 1e-2


def test_dataclasses_are_frozen_and_tolerances_match_a4_spec() -> None:
    """Tolerances default to #15793 A4 bounds and dataclasses are immutable."""
    tol = fdp.ForwardDynamicsTolerances()
    assert tol.grip_closure_m == pytest.approx(1e-3)
    assert tol.shaft_tip_deflection_m == pytest.approx(2e-3)
    assert tol.modal_frequency_rel_error == pytest.approx(0.01)
    assert tol.foot_impulse_rel_error == pytest.approx(0.03)
    assert tol.cop_rms_m == pytest.approx(1e-2)
    with pytest.raises(FrozenInstanceError):
        tol.cop_rms_m = 0.05  # type: ignore[misc]
    with pytest.raises(ValueError):
        fdp.ForwardDynamicsTolerances(grip_closure_m=0.0)


_Z = _feet(0.0, 380.0)
_LOW = _feet(5.0, 5.0, loaded=False)
_SEQ_CASES = [
    ({"sim_q": np.full((20, 2), 5.0)}, "free_motion", "q_rms_exceeded"),
    ({"sim_qd": np.full((20, 2), 5.0)}, "free_motion", "qd_rms_exceeded"),
    (
        {"grip_closure_residuals_m": np.full(20, 1.2e-3)},
        "two_hand_closed_grip",
        "grip_closure_exceeded",
    ),
    (
        {"sim_tip_deflection_m": np.ones((20, 3))},
        "flexible_shaft",
        "tip_deflection_exceeded",
    ),
    (
        {"sim_modal_frequencies_hz": np.array([4.5, 14.5, 31.0])},
        "flexible_shaft",
        "modal_frequency_exceeded",
    ),
    (
        {"sim_foot_vertical_forces_n": _feet(420.0, 380.0)},
        "ground_contact",
        "foot_impulse_exceeded",
    ),
    ({"sim_cop_m": np.full((20, 2), 0.5)}, "ground_contact", "cop_rms_exceeded"),
]


@pytest.mark.parametrize(
    ("overrides", "failed_stage", "expected_violation"), _SEQ_CASES
)
def test_strict_stage_sequencing_blocks_downstream_on_failure(
    overrides: dict[str, Any], failed_stage: str, expected_violation: str
) -> None:
    """Failing any stage blocks all downstream stages as blocked_by_upstream."""
    rep = fdp.evaluate_forward_dynamics_parity(replace(_passing_inputs(), **overrides))
    assert not rep.passed and rep.failed_stage == failed_stage
    failed_out = rep.stage_map[failed_stage]
    assert not failed_out.passed and failed_out.status == "failed"
    assert expected_violation in failed_out.violations
    idx = fdp.STAGE_ORDER.index(failed_stage)
    assert all(
        rep.stage_map[u].passed and rep.stage_map[u].status == "passed"
        for u in fdp.STAGE_ORDER[:idx]
    )
    for downstream in fdp.STAGE_ORDER[idx + 1 :]:
        dn = rep.stage_map[downstream]
        assert not dn.passed and dn.status == "blocked_by_upstream"
        assert f"blocked_by:{failed_stage}" in dn.violations


_DEGEN_CASES = [
    ({"sim_q": np.full((20, 2), np.nan)}, "free_motion", "non_finite_values:q"),
    (
        {"grip_closure_residuals_m": np.array([np.inf, 0.0])},
        "two_hand_closed_grip",
        "non_finite_values:grip_closure",
    ),
    (
        {"sim_modal_frequencies_hz": np.array([4.5])},
        "flexible_shaft",
        "insufficient_modal_frequencies",
    ),
    (
        {"ref_modal_frequencies_hz": np.array([0.0, 14.2])},
        "flexible_shaft",
        "non_positive_reference_modal_frequency",
    ),
    (
        {"ref_foot_vertical_forces_n": _Z, "sim_foot_vertical_forces_n": _Z},
        "ground_contact",
        "zero_reference_impulse:left",
    ),
    (
        {"ref_foot_vertical_forces_n": _LOW, "sim_foot_vertical_forces_n": _LOW},
        "ground_contact",
        "no_loaded_cop_samples",
    ),
    ({"dt_s": 0.0}, "ground_contact", "invalid_dt_s"),
]


@pytest.mark.parametrize(
    ("overrides", "expected_stage", "expected_violation"), _DEGEN_CASES
)
def test_fail_closed_on_malformed_and_degenerate_inputs(
    overrides: dict[str, Any], expected_stage: str, expected_violation: str
) -> None:
    """Non-finite, mismatched, degenerate, or zero-load inputs fail closed."""
    rep = fdp.evaluate_forward_dynamics_parity(replace(_passing_inputs(), **overrides))
    assert not rep.passed and rep.failed_stage == expected_stage
    assert expected_violation in rep.stage_map[expected_stage].violations


# Every A4 threshold with a record in parity_tolerances.yaml is registered as
# an upper bound, so a caller may tighten it but never trade it for a pass.
_LOOSER_THAN_RECORD: dict[str, float] = {
    "free_motion_q_rms_rad": 2e-3,
    "grip_closure_m": 2e-3,
    "shaft_tip_deflection_m": 3e-3,
    "modal_frequency_rel_error": 0.05,
    "foot_impulse_rel_error": 0.04,
    "cop_rms_m": 2e-2,
    "vertical_load_threshold_n": 51.0,
}


@pytest.mark.parametrize(("field", "value"), sorted(_LOOSER_THAN_RECORD.items()))
def test_registered_budget_cannot_be_loosened_at_the_constructor(
    field: str, value: float
) -> None:
    """#15794: each recorded threshold refuses a looser caller value."""
    with pytest.raises(ParityToleranceError, match=field):
        fdp.ForwardDynamicsTolerances(**{field: value})


def test_unregistered_a4_threshold_stays_caller_adjustable() -> None:
    """No budget is recorded for q_dot RMS, so this gate invents none."""
    tol = fdp.ForwardDynamicsTolerances(free_motion_qd_rms_rad_s=5.0)
    assert tol.free_motion_qd_rms_rad_s == 5.0


def test_a4_defaults_equal_the_registered_budgets() -> None:
    """The shipped defaults are the record, bar the tighter load threshold."""
    tol = fdp.ForwardDynamicsTolerances()
    assert tol.free_motion_q_rms_rad == pytest.approx(
        registered_maximum("prescribed_kinematics", "angular_error_mrad") * 1e-3
    )
    assert tol.grip_closure_m == pytest.approx(
        registered_maximum("grip_flexible_shaft", "loop_closure_mm") * 1e-3
    )
    assert tol.shaft_tip_deflection_m == pytest.approx(
        registered_maximum("grip_flexible_shaft", "tip_deflection_mm") * 1e-3
    )
    assert tol.modal_frequency_rel_error == pytest.approx(
        registered_maximum("grip_flexible_shaft", "modal_frequency_relative_error")
    )
    assert tol.foot_impulse_rel_error == pytest.approx(
        registered_maximum("ground_contact", "net_impulse_relative_error")
    )
    assert tol.cop_rms_m == pytest.approx(
        registered_maximum("ground_contact", "cop_rms_mm") * 1e-3
    )
    assert tol.vertical_load_threshold_n <= registered_maximum(
        "ground_contact", "vertical_load_threshold_n"
    )
