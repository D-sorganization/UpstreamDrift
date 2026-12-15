"""Rank-guarded balance null-space and counterfactual step vectors (#15808)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.loop_nullspace.balance_nullspace import (
    RankDeficientJacobianError,
    SupportPolygonExitError,
    check_cop_support_polygon,
    compute_balance_nullspace,
    evaluate_counterfactual_balance_step,
)

pytestmark = pytest.mark.unit


def _spd_mass(nv: int = 5) -> np.ndarray:
    a = np.arange(1, nv * nv + 1, dtype=np.float64).reshape(nv, nv) / (nv * nv)
    return a.T @ a + 2.0 * np.eye(nv, dtype=np.float64)


def _foot_hull() -> np.ndarray:
    return np.array([[-0.22, -0.1], [0.22, -0.1], [0.22, 0.1], [-0.22, 0.1]])


def _step_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "mass_matrix": _spd_mass(4),
        "j_bal": np.array([[1.0, 1.0, -0.5, 0.2]], dtype=np.float64),
        "u_ff": np.array([5.0, -2.0, 1.0, 0.5], dtype=np.float64),
        "delta_u": np.array([15.0, -9.0, 6.0, -3.0], dtype=np.float64),
        "u_bal": np.zeros(4, dtype=np.float64),
        "u_min": np.full(4, -50.0, dtype=np.float64),
        "u_max": np.full(4, 50.0, dtype=np.float64),
        "f_grf_n": np.array([10.0, -5.0, 800.0], dtype=np.float64),
        "m_grf_origin_nm": np.array([16.0, -40.0, 0.0], dtype=np.float64),
        "hull_xy": _foot_hull(),
        "margin_min_m": 0.01,
    }
    kwargs.update(overrides)
    return kwargs


def test_tv01_projector_idempotency_and_nullspace_orthogonality() -> None:
    m_mat = _spd_mass(5)
    j_bal = np.array(
        [[1.0, -0.5, 0.25, 0.0, 0.1], [0.0, 0.4, 1.0, -0.3, 0.2]], dtype=np.float64
    )
    res = compute_balance_nullspace(j_bal=j_bal, mass_matrix=m_mat)
    p_mat, n_mat = res.kinematic_projector, res.torque_projector
    eye = np.eye(5, dtype=np.float64)
    assert res.rank == 2
    assert np.max(np.abs(p_mat @ p_mat - p_mat)) <= 1e-11
    assert np.max(np.abs(n_mat @ n_mat - n_mat)) <= 1e-11
    assert np.max(np.abs(j_bal @ p_mat)) <= 1e-11
    assert np.max(np.abs(j_bal @ np.linalg.solve(m_mat, n_mat))) <= 1e-11
    assert np.max(np.abs(p_mat.T @ m_mat @ (eye - p_mat))) <= 1e-11


def test_tv02_balance_preservation_under_nullspace_perturbation() -> None:
    step = evaluate_counterfactual_balance_step(**_step_kwargs())
    assert step.admitted is True
    assert step.in_support_polygon is True
    assert step.cop_xy_m is not None
    assert np.max(np.abs(step.cop_xy_m - np.array([0.05, 0.02]))) <= 1e-15
    assert step.support_margin_m == pytest.approx(0.08, abs=1e-15)
    assert abs(step.task_accel_perturbation_inf) <= 1e-11
    assert np.max(np.abs(step.u_int)) > 1.0
    closure = (step.u_ff + step.u_int + step.u_bal + step.u_sat) - step.u_realized
    assert np.max(np.abs(closure)) <= 1e-13


def test_tv02b_zero_intervention_parity() -> None:
    step = evaluate_counterfactual_balance_step(**_step_kwargs(delta_u=np.zeros(4)))
    assert step.task_accel_perturbation_inf <= 1e-12
    np.testing.assert_array_equal(step.u_realized, step.u_ff)
    np.testing.assert_array_equal(step.u_sat, np.zeros(4))


def test_tv02c_saturation_leak_into_balance_task_is_not_admitted() -> None:
    step = evaluate_counterfactual_balance_step(
        **_step_kwargs(delta_u=np.array([400.0, -300.0, 200.0, -100.0]))
    )
    assert np.max(np.abs(step.u_sat)) > 0.0
    assert step.task_accel_perturbation_inf > 1e-6
    assert step.admitted is False
    closure = (step.u_ff + step.u_int + step.u_bal + step.u_sat) - step.u_realized
    assert np.max(np.abs(closure)) <= 1e-12


def test_tv03_rank_deficient_jacobian_guard_fails_closed() -> None:
    m_mat = _spd_mass(4)
    j_rank_def = np.array(
        [[1.0, -2.0, 0.5, 0.0], [2.0, -4.0, 1.0, 0.0]], dtype=np.float64
    )
    with pytest.raises(RankDeficientJacobianError):
        compute_balance_nullspace(j_bal=j_rank_def, mass_matrix=m_mat)
    with pytest.raises(RankDeficientJacobianError):
        compute_balance_nullspace(j_bal=np.eye(4, dtype=np.float64), mass_matrix=m_mat)
    with pytest.raises(RankDeficientJacobianError):
        compute_balance_nullspace(j_bal=np.zeros((1, 4)), mass_matrix=m_mat)


def test_tv04_support_polygon_exit_fails_closed() -> None:
    with pytest.raises(SupportPolygonExitError):
        check_cop_support_polygon(
            f_grf_n=np.array([0.0, 0.0, 800.0], dtype=np.float64),
            m_grf_origin_nm=np.array([0.0, -200.0, 0.0], dtype=np.float64),
            hull_xy=_foot_hull(),
            margin_min_m=0.005,
        )
    with pytest.raises(SupportPolygonExitError):
        check_cop_support_polygon(
            f_grf_n=np.array([0.0, 0.0, 5.0], dtype=np.float64),
            m_grf_origin_nm=np.zeros(3),
            hull_xy=_foot_hull(),
            margin_min_m=0.005,
        )
    step = evaluate_counterfactual_balance_step(
        **_step_kwargs(m_grf_origin_nm=np.array([0.0, -200.0, 0.0]))
    )
    assert step.in_support_polygon is False
    assert step.admitted is False


def test_tv04b_inside_support_polygon_returns_cop_and_margin() -> None:
    cop, margin = check_cop_support_polygon(
        f_grf_n=np.array([0.0, 0.0, 800.0], dtype=np.float64),
        m_grf_origin_nm=np.array([0.0, -20.0, 0.0], dtype=np.float64),
        hull_xy=_foot_hull(),
        margin_min_m=0.005,
    )
    assert np.max(np.abs(cop - np.array([0.025, 0.0]))) <= 1e-15
    assert margin == pytest.approx(0.1, abs=1e-15)


@pytest.mark.parametrize(
    "f_grf_n",
    [[True, 0.0, 800.0], [np.bool_(False), 0.0, 800.0], [np.nan, 0.0, 800.0]],
)
def test_tv05_rejects_bool_coercion_and_nonfinite_inputs(f_grf_n: list) -> None:
    with pytest.raises(ContractViolationError):
        check_cop_support_polygon(
            f_grf_n=f_grf_n,
            m_grf_origin_nm=np.array([0.0, -20.0, 0.0], dtype=np.float64),
            hull_xy=_foot_hull(),
            margin_min_m=0.005,
        )


def test_tv05b_rejects_bad_bounds_and_margin() -> None:
    with pytest.raises(ContractViolationError):
        evaluate_counterfactual_balance_step(**_step_kwargs(u_min=np.full(4, 50.0)))
    with pytest.raises(ContractViolationError):
        evaluate_counterfactual_balance_step(**_step_kwargs(margin_min_m=-0.01))
    with pytest.raises(ContractViolationError):
        evaluate_counterfactual_balance_step(**_step_kwargs(mass_matrix=True))
