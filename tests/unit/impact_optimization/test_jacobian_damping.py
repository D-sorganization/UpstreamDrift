"""SHOW-C3 (#14559): impact Jacobian and Levenberg-Marquardt damping calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.jacobian_damping import (
    METRIC_NAMES,
    CalibrationSettings,
    calibrate_damped_step,
    calibrate_impact_jacobian,
    damped_step,
    gain_ratio,
    impact_residual,
    initial_damping,
    predicted_reduction,
    update_damping,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trajectory_optimiser import (
    OptimiserConfig,
    RolloutOutcome,
    solve_impact_trajectory,
)
from src.shared.python.impact_optimization.trust_region import TrustRegion
from src.shared.python.impact_optimization.trust_region_acceptance import (
    ReducedSwingModel,
)

pytestmark = pytest.mark.unit
MODEL = ReducedSwingModel()
SEED = np.zeros(MODEL.n_params)
TARGET = ImpactTarget(speed_mph=100.0)


@dataclass(frozen=True)
class _Impact:
    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float


def _outcome(face, path, aoa, speed) -> RolloutOutcome:
    return RolloutOutcome(
        impact=_Impact(face, path, aoa, speed),
        torque_nm=np.zeros((2, 1)),
        trajectory=np.zeros((2, 1)),
    )


def _linear_run(x: np.ndarray) -> RolloutOutcome:
    value = float(x[0])
    return _outcome(value, value, value, 100.0 + value)


def _speed_run(x: np.ndarray) -> RolloutOutcome:
    return _outcome(None, None, 0.0, 100.0 + float(x[0]))


def _two_param_run(x: np.ndarray) -> RolloutOutcome:
    a, b = float(x[0]), float(x[1])
    return _outcome(2.0 * a / np.sqrt(10.0), 3.0 * b, 0.0, 100.0)


def _envelope() -> PhysiologicalEnvelope:
    n_j = MODEL.n_joints
    lim = np.full(n_j, 500.0)
    return PhysiologicalEnvelope(
        names=tuple(f"J{i}" for i in range(n_j)),
        tau_max_negative_nm=lim.copy(),
        tau_max_positive_nm=lim.copy(),
        rom_deg=np.tile([-np.inf, np.inf], (n_j, 1)),
        vel_max_deg_s=np.full(n_j, 2000.0),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
    )


def test_metric_names_are_the_four_impact_channels() -> None:
    """Verify the calibration reports the four impact channels in order."""
    assert METRIC_NAMES == ("face", "path", "aoa", "speed")


def test_impact_residual_weights_and_unobservable_rows() -> None:
    """Verify weighted residual rows and NaN for unobservable metrics."""
    impact = _Impact(face_deg=1.0, path_deg=None, aoa_deg=-2.0, speed_mph=98.0)
    residual = impact_residual(impact, TARGET)
    assert residual[0] == pytest.approx(np.sqrt(10.0))
    assert np.isnan(residual[1])
    assert residual[2] == pytest.approx(-2.0)
    assert residual[3] == pytest.approx(-2.0)
    assert np.isnan(impact_residual(impact, ImpactTarget())[3])


def test_central_difference_error_is_second_order() -> None:
    """Verify central differences are exact for a cubic to O(h^2)."""
    x0 = np.array([0.7])

    def run(x: np.ndarray) -> RolloutOutcome:
        v = float(x[0]) ** 3
        return _outcome(v, v, v, 100.0 + v)

    coarse = calibrate_impact_jacobian(
        run, x0, ImpactTarget(), CalibrationSettings(step_nm=1.0)
    )
    fine = calibrate_impact_jacobian(
        run, x0, ImpactTarget(), CalibrationSettings(step_nm=0.25)
    )
    exact = 3.0 * x0[0] ** 2
    err_coarse = abs(coarse.matrix[1, 0] - exact)
    err_fine = abs(fine.matrix[1, 0] - exact)
    assert err_coarse == pytest.approx(1.0)
    assert err_fine == pytest.approx(err_coarse / 16.0)


def test_bounds_clip_the_perturbation() -> None:
    """Verify a blocked side becomes an unequal central difference."""
    cal = calibrate_impact_jacobian(
        _linear_run,
        np.zeros(1),
        ImpactTarget(),
        CalibrationSettings(
            step_nm=1.0, lower_bounds=np.array([-0.25]), upper_bounds=np.array([10.0])
        ),
    )
    assert cal.matrix[1, 0] == pytest.approx(1.0)
    assert cal.steps[0] == pytest.approx(0.625)


def test_no_room_to_perturb_fails_closed() -> None:
    """Verify a parameter pinned by both bounds is rejected."""
    with pytest.raises(ContractViolationError):
        calibrate_impact_jacobian(
            _linear_run,
            np.zeros(1),
            ImpactTarget(),
            CalibrationSettings(
                step_nm=1.0, lower_bounds=np.zeros(1), upper_bounds=np.zeros(1)
            ),
        )


def test_unobservable_baseline_fails_closed() -> None:
    """Verify a baseline with no finite metric row is rejected."""

    def run(_x: np.ndarray) -> RolloutOutcome:
        return _outcome(None, None, math.nan, 100.0)

    with pytest.raises(ContractViolationError):
        calibrate_impact_jacobian(run, np.zeros(1), ImpactTarget())


def test_singular_values_and_condition_number() -> None:
    """Verify SVD conditioning of the observable Jacobian block."""
    cal = calibrate_impact_jacobian(_two_param_run, np.zeros(2), TARGET)
    np.testing.assert_allclose(cal.singular_values, [3.0, 2.0])
    assert cal.condition_number == pytest.approx(1.5)
    np.testing.assert_allclose(cal.column_scales, [2.0, 3.0])


def test_initial_damping_uses_the_largest_column_scale() -> None:
    """Verify Marquardt damping is tau times the largest diagonal entry."""
    cal = calibrate_impact_jacobian(_two_param_run, np.zeros(2), TARGET)
    assert initial_damping(cal) == pytest.approx(1e-3 * 9.0)


def test_update_damping_follows_the_ni_rule() -> None:
    """Verify damping quadruples on a poor ratio, halves on a good one."""
    assert update_damping(1.0, 0.1) == pytest.approx(4.0)
    assert update_damping(4.0, 0.9) == pytest.approx(2.0)
    assert update_damping(4.0, 0.5) == pytest.approx(4.0)
    assert update_damping(1e12, 0.1) == pytest.approx(1e12)


def test_gain_ratio_guards_a_non_positive_prediction() -> None:
    """Verify a non-positive predicted reduction reports zero gain."""
    assert gain_ratio(1.0, 0.0) == 0.0
    assert gain_ratio(-1.0, 2.0) == pytest.approx(-0.5)


def test_predicted_reduction_matches_the_quadratic_model() -> None:
    """Verify the predicted cost reduction on a linear residual."""
    cal = calibrate_impact_jacobian(_speed_run, np.ones(1), TARGET)
    step = np.array([-1.0])
    # r = 1, J = 1 at x = 1: predicted = -(r*J*d + 0.5*(J*d)^2) = 1 - 0.5
    assert predicted_reduction(cal, step) == pytest.approx(0.5)


def test_damped_step_reduces_the_reduced_model_residual() -> None:
    """Verify a calibrated step lowers the weighted residual norm."""
    cal = calibrate_impact_jacobian(MODEL.evaluate, SEED, TARGET)
    step = damped_step(cal, initial_damping(cal), trust_radius=5.0)
    after = impact_residual(MODEL.evaluate(SEED + step).impact, TARGET)
    rows = cal.observable
    assert np.linalg.norm(after[rows]) < np.linalg.norm(cal.residual[rows])
    assert np.linalg.norm(step) <= 5.0 + 1e-12


def test_damped_step_binds_the_trust_radius() -> None:
    """Verify the step is clamped to the trust radius."""
    cal = calibrate_impact_jacobian(MODEL.evaluate, SEED, TARGET)
    step = damped_step(cal, 1e-12, trust_radius=1e-3)
    assert np.linalg.norm(step) == pytest.approx(1e-3)


def test_calibrated_step_is_deterministic_and_accepted() -> None:
    """Verify identical inputs give bit-identical accepted calibration."""
    settings = CalibrationSettings(step_nm=1.0, trust_radius_nm=5.0)
    first = calibrate_damped_step(MODEL.evaluate, SEED, TARGET, settings)
    second = calibrate_damped_step(MODEL.evaluate, SEED, TARGET, settings)
    assert first.accepted and first.actual_reduction > 0.0
    assert first.feasible and not first.binding_parameters
    np.testing.assert_array_equal(first.step, second.step)
    assert first.gain_ratio == second.gain_ratio
    assert first.damping == initial_damping(first.calibration)
    assert first.next_damping == update_damping(first.damping, first.gain_ratio)


def test_calibrated_step_reports_clipped_parameters() -> None:
    """Verify tightened bounds are reported as binding parameters."""
    settings = CalibrationSettings(
        step_nm=1.0,
        trust_radius_nm=5.0,
        lower_bounds=np.full(MODEL.n_params, -1e-3),
        upper_bounds=np.full(MODEL.n_params, 1e-3),
    )
    result = calibrate_damped_step(MODEL.evaluate, SEED, TARGET, settings)
    assert result.binding_parameters
    assert np.max(np.abs(result.step)) <= 1e-3 + 1e-12


def test_calibrated_step_respects_a_feasibility_predicate() -> None:
    """Verify an infeasible candidate is scored but not accepted."""
    settings = CalibrationSettings(step_nm=1.0, trust_radius_nm=5.0)
    result = calibrate_damped_step(
        MODEL.evaluate, SEED, TARGET, settings, feasible=lambda _out: False
    )
    assert not result.feasible and not result.accepted


def test_solver_reports_calibrated_damping_without_worsening_cost() -> None:
    """Verify the solver polish never raises cost and reports damping."""
    reference = MODEL.evaluate(SEED).trajectory
    trust = TrustRegion(
        reference=reference, weights=np.ones(MODEL.n_joints), radius=120.0
    )
    target = ImpactTarget()
    plain = solve_impact_trajectory(
        MODEL.evaluate,
        MODEL.baseline_torque_nm,
        MODEL.times_s,
        target,
        _envelope(),
        trust,
        OptimiserConfig(calibration_steps=0),
    )
    polished = solve_impact_trajectory(
        MODEL.evaluate,
        MODEL.baseline_torque_nm,
        MODEL.times_s,
        target,
        _envelope(),
        trust,
        OptimiserConfig(calibration_steps=1),
    )
    assert polished.cost <= plain.cost + 1e-9
    assert math.isfinite(polished.damping)
    assert math.isfinite(polished.jacobian_condition)
