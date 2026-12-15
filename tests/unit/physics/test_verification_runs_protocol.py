"""Failing-first suite for Panel th_2bfb9bb4448c Queued Runs 2, 4, 5 protocol."""

from __future__ import annotations

from typing import Any

import pytest

from src.shared.python.core.contracts import PreconditionError
from src.shared.python.physics.verification_runs_protocol import (
    NoiseFloorLock,
    Run2TrialRecord,
    Run4TransferRecord,
    Run5PairedRobustnessResult,
    plane_force_offset_correlation,
    validate_run2_acceptance,
    validate_run4_acceptance,
    validate_run5_paired_robustness,
)

pytestmark = pytest.mark.unit
INTERVALS = {"pelvis": (-0.11, -0.07), "thorax": (-0.08, -0.04)}


def _trial(**overrides: Any) -> Run2TrialRecord:
    values: dict[str, Any] = {
        "t_impulse_ms": -10.0,
        "ground_mode": "free",
        "plane_offset_m": 0.0,
        "force_line_offset_m": 0.0,
        "grip_pulse_n": 10.0,
        "directional_mobility": 1.0,
        "per_foot_cop_margin_m": (0.02, 0.03),
        "friction_utilization": None,
        "clubhead_speed_shares_mps": {"thorax": 0.5},
    }
    values.update(overrides)
    return Run2TrialRecord(**values)


def _run4(mode: str, **overrides: Any) -> Run4TransferRecord:
    values: dict[str, Any] = {
        "mode": mode,
        "w_positive_input_j": 100.0,
        "closure_error_j": 0.3,
        "w_dissipated_j": 0.01 if mode == "ideal" else 8.0,
        "ground_frame_receiving_power_w": 150.0,
        "joint_actuator_power_w": 155.0,
        "w_ground_recv_j": 99.0,
        "w_actuator_j": 100.0,
        "metabolic_isometric_eccentric_cost_j": 12.0,
    }
    values.update(overrides)
    return Run4TransferRecord(**values)


def _run5(**overrides: Any):
    values: dict[str, Any] = {
        "fsp_agreement_by_cutoff": {8.0: 0.97, 12.0: 0.96, 16.0: 0.95, 20.0: 0.95},
        "abs_omega_agreement_by_cutoff": {
            8.0: 0.99,
            12.0: 0.99,
            16.0: 0.99,
            20.0: 0.99,
        },
        "candidate_fsp_order": ("pelvis", "thorax"),
        "abs_omega_order": ("thorax", "pelvis"),
        "fsp_timing_intervals_s": INTERVALS,
        "abs_omega_timing_intervals_s": INTERVALS,
    }
    values.update(overrides)
    return validate_run5_paired_robustness(**values)


def _lock(key: str = "directional_mobility") -> NoiseFloorLock:
    return NoiseFloorLock({key: 0.01}, {key: 0.005}, True, False)


def test_noise_floor_must_be_locked_before_sweep() -> None:
    unlocked = NoiseFloorLock(
        {"directional_mobility": 0.02}, {"directional_mobility": 0.015}, False, True
    )
    with pytest.raises(Exception, match="locked_before_sweep"):
        validate_run2_acceptance([], unlocked)
    with pytest.raises(Exception, match="locked_before_sweep"):
        validate_run4_acceptance(_run4("ideal"), _run4("damped"), unlocked)
    locked = NoiseFloorLock({"q": 0.02}, {"q": 0.015}, True, False)
    assert locked.noise_floor("q") == pytest.approx(0.02)
    with pytest.raises(Exception, match="observable"):
        locked.noise_floor("missing")


def test_run2_trial_contracts_and_orthogonal_grid() -> None:
    for bad, match in (
        ({"friction_utilization": 0.2}, "friction_utilization"),
        ({"pulse_duration_ms": 4.0}, "pulse_duration_ms"),
        ({"grip_pulse_n": 5.0}, "grip_pulse_n"),
        ({"ground_mode": "glued"}, "ground_mode"),
    ):
        with pytest.raises(Exception, match=match):
            _trial(**bad)
    grounded = _trial(ground_mode="mu_0.4", friction_utilization=0.3)
    assert grounded.friction_utilization == 0.3
    grid = [
        _trial(plane_offset_m=p, force_line_offset_m=f)
        for p in (0.0, 0.01)
        for f in (-0.02, 0.0, 0.02)
    ]
    assert abs(plane_force_offset_correlation(grid)) < 1e-6
    correlated = [
        _trial(plane_offset_m=x, force_line_offset_m=x) for x in (0.0, 0.1, 0.2)
    ]
    with pytest.raises(Exception, match="orthogonal"):
        validate_run2_acceptance(correlated, _lock(), control=correlated[0])


def test_run2_acceptance_uses_noise_floor_and_relative_threshold() -> None:
    lock = _lock()
    control = _trial(directional_mobility=2.0)
    moved = [_trial(directional_mobility=2.5), _trial(directional_mobility=2.1)]
    assert validate_run2_acceptance(moved, lock, control=control) is True
    quiet = [_trial(directional_mobility=2.001)]
    assert validate_run2_acceptance(quiet, lock, control=control) is False
    with pytest.raises(Exception, match="control"):
        validate_run2_acceptance(moved, lock)


def test_run4_closure_and_separate_isometric_reporting() -> None:
    lock = _lock("w_dissipated_j")
    ideal = _run4("ideal")
    damped = _run4(
        "damped", closure_error_j=0.5, metabolic_isometric_eccentric_cost_j=14.0
    )
    assert validate_run4_acceptance(ideal, damped, lock) is True
    assert ideal.closure_rel_error == pytest.approx(0.003)
    huge = _run4("ideal", metabolic_isometric_eccentric_cost_j=999.0)
    assert huge.closure_rel_error == pytest.approx(0.003)
    assert _run4("ideal", closure_error_j=1.5).closure_passed is False
    bad = [_run4("damped", w_dissipated_j=0.0), _run4("damped", closure_error_j=2.0)]
    assert not any(validate_run4_acceptance(ideal, d, lock) for d in bad)
    assert not validate_run4_acceptance(
        _run4("ideal", w_dissipated_j=0.2), damped, lock
    )
    with pytest.raises(Exception, match="mode"):
        validate_run4_acceptance(damped, ideal, lock)


def test_run5_fsp_gate_failure_never_falls_back_to_abs_omega() -> None:
    failed = _run5(
        fsp_agreement_by_cutoff={8.0: 0.98, 12.0: 0.96, 16.0: 0.91, 20.0: 0.88}
    )
    assert failed.gate_passed is False and failed.peak_order_claim is None
    assert failed.abs_omega_context_only is True
    assert failed.abs_omega_context_order == ("thorax", "pelvis")
    assert failed.fsp_timing_intervals_s == INTERVALS
    assert failed.abs_omega_timing_intervals_s == INTERVALS
    passed = _run5()
    assert passed.gate_passed is True
    assert passed.peak_order_claim == ("pelvis", "thorax")
    for bad, match in (
        ({"fsp_agreement_by_cutoff": {8.0: 0.99, 12.0: 0.99}}, "cutoff"),
        ({"prespecified_cutoffs_hz": (8.0,)}, "cutoff"),
        ({"abs_omega_timing_intervals_s": {"pelvis": (-0.11, -0.07)}}, "timing"),
    ):
        with pytest.raises(Exception, match=match):
            _run5(**bad)


def test_run4_rejects_damped_dissipation_within_or_below_noise_floor() -> None:
    lock = NoiseFloorLock(
        {"w_dissipated_j": 0.1}, {"w_dissipated_j": 0.05}, True, False
    )
    ideal = _run4("ideal", w_dissipated_j=0.05)
    assert (
        validate_run4_acceptance(ideal, _run4("damped", w_dissipated_j=1e-12), lock)
        is False
    )
    assert (
        validate_run4_acceptance(ideal, _run4("damped", w_dissipated_j=0.1), lock)
        is False
    )
    assert (
        validate_run4_acceptance(ideal, _run4("damped", w_dissipated_j=0.11), lock)
        is True
    )


def test_run2_rejects_nonfinite_friction_scales_and_missing_trial_observables() -> None:
    for bad_friction in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(PreconditionError, match="friction_utilization"):
            _trial(ground_mode="mu_0.4", friction_utilization=bad_friction)

    lock = _lock()
    control = _trial(directional_mobility=2.0)
    moved = [_trial(directional_mobility=2.5)]
    for bad_scale in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(PreconditionError, match="scale"):
            validate_run2_acceptance(
                moved,
                lock,
                control=control,
                observable_scales={"directional_mobility": bad_scale},
            )

    friction_lock = _lock("friction_utilization")
    grounded_control = _trial(ground_mode="mu_0.4", friction_utilization=0.25)
    free_trials = [_trial(ground_mode="free", friction_utilization=None)]
    with pytest.raises(PreconditionError, match="missing from all trials"):
        validate_run2_acceptance(free_trials, friction_lock, control=grounded_control)


def test_run5_rejects_duplicate_and_nonpositive_cutoffs() -> None:
    with pytest.raises(PreconditionError, match="cutoff"):
        _run5(
            prespecified_cutoffs_hz=(8.0, 8.0),
            fsp_agreement_by_cutoff={8.0: 0.99},
            abs_omega_agreement_by_cutoff={8.0: 0.99},
        )
    with pytest.raises(PreconditionError, match="cutoff"):
        _run5(
            prespecified_cutoffs_hz=(8.0, 8.0, 12.0),
            fsp_agreement_by_cutoff={8.0: 0.99, 12.0: 0.99},
            abs_omega_agreement_by_cutoff={8.0: 0.99, 12.0: 0.99},
        )
    for bad_cutoffs in (
        (0.0, 8.0),
        (-8.0, 12.0),
        (float("nan"), 12.0),
        (float("inf"), 12.0),
    ):
        with pytest.raises(PreconditionError, match="cutoff"):
            _run5(
                prespecified_cutoffs_hz=bad_cutoffs,
                fsp_agreement_by_cutoff=dict.fromkeys(bad_cutoffs, 0.99),
                abs_omega_agreement_by_cutoff=dict.fromkeys(bad_cutoffs, 0.99),
            )


def test_frozen_protocol_records_isolate_caller_dicts() -> None:
    rep = {"q": 0.02}
    dt = {"q": 0.01}
    lock = NoiseFloorLock(rep, dt, True, False)
    rep["q"] = -999.0
    dt["q"] = float("nan")
    assert lock.noise_floor("q") == pytest.approx(0.02)
    with pytest.raises(TypeError):
        lock.repeat_control_bound["q"] = 1.0  # type: ignore[index]

    shares = {"thorax": 0.5}
    trial = _trial(clubhead_speed_shares_mps=shares)
    shares["thorax"] = float("nan")
    assert trial.clubhead_speed_shares_mps["thorax"] == pytest.approx(0.5)
    with pytest.raises(TypeError):
        trial.clubhead_speed_shares_mps["thorax"] = 2.0  # type: ignore[index]

    fsp_iv = {"pelvis": (-0.11, -0.07)}
    omega_iv = {"pelvis": (-0.11, -0.07)}
    res = Run5PairedRobustnessResult(
        gate_passed=True,
        peak_order_claim=("pelvis",),
        abs_omega_context_order=("pelvis",),
        fsp_timing_intervals_s=fsp_iv,
        abs_omega_timing_intervals_s=omega_iv,
    )
    fsp_iv["pelvis"] = (1.0, -1.0)
    assert res.fsp_timing_intervals_s["pelvis"] == (-0.11, -0.07)
    with pytest.raises(TypeError):
        res.fsp_timing_intervals_s["pelvis"] = (0.0, 0.0)  # type: ignore[index]
