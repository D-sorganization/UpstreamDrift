"""Failing-first zero-mock TDD tests for UpstreamDrift#13624 Slice 4.

Slice 4 closes the null-space search of the ZVCF pipeline: the orthonormal
null-space basis of ``A = H B`` is exact, a reduced-``k`` optimizer reproduces
the constrained minimum-norm allocation without leaving ``{tau : A tau = a}``,
and the benchmark harness proves parity with a full-``n_u`` KKT solve while
touching a smaller linear system. Tolerances stay at machine precision and are
never widened to pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_nullspace_optimizer import (
    ZvcfInfeasibleBoundsError,
    ZvcfNullspaceContractError,
    ZvcfNullspaceProblem,
    benchmark_nullspace_vs_full_solver,
    compute_zvcf_nullspace_basis,
    optimize_zvcf_nullspace,
)

pytestmark = pytest.mark.unit


def _closed_chain_two_arm_fixture() -> tuple[np.ndarray, ...]:
    """2-DOF rigid loop (q0 - q1 = 0) actuated by 4 muscles/torques (2 per arm)."""
    m_mat = np.diag(np.array([2.0, 2.0], dtype=np.float64))
    j_c = np.array([[1.0, -1.0]], dtype=np.float64)
    b_mat = np.array(
        [
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    # H = 0.25 * ones((2, 2)) -> A = H @ B = 0.25 * [[1, 0.5, 1, 0.5], [..]]
    # rank(A) = 1, n_u = 4 -> nullity k = 3; target a_zvcf = [1.0, 1.0] rad/s^2
    a_zvcf = np.array([1.0, 1.0], dtype=np.float64)
    # Slice-3 style sparse particular solution (right arm zeroed):
    # A @ [4, 0, 0, 0] = [1, 1]
    tau_part = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return m_mat, b_mat, j_c, a_zvcf, tau_part


def test_t1_orthonormal_nullspace_basis_and_zvcf_invariance() -> None:
    m_mat, b_mat, j_c, a_zvcf, tau_part = _closed_chain_two_arm_fixture()
    basis = compute_zvcf_nullspace_basis(m_mat=m_mat, b_mat=b_mat, j_c=j_c)

    assert basis.rank == 1
    assert basis.nullity == 3
    assert basis.null_basis.shape == (4, 3)
    assert np.max(np.abs(basis.a_op @ basis.null_basis)) <= 1e-12
    assert np.max(np.abs(basis.null_basis.T @ basis.null_basis - np.eye(3))) <= 1e-12

    z_vec = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    tau_shifted = tau_part + basis.null_basis @ z_vec
    assert np.max(np.abs(basis.a_op @ tau_shifted - a_zvcf)) <= 1e-12
    assert np.max(np.abs(j_c @ (basis.a_op @ tau_shifted))) <= 1e-12


def test_t2_unconstrained_minimum_norm_matches_analytic_optimum() -> None:
    m_mat, b_mat, j_c, a_zvcf, tau_part = _closed_chain_two_arm_fixture()
    # Minimum L2 norm s.t. tau0 + 0.5*tau1 + tau2 + 0.5*tau3 = 4.0:
    # tau* = (4.0 / 2.5) * [1.0, 0.5, 1.0, 0.5] = [1.6, 0.8, 1.6, 0.8] N*m
    prob = ZvcfNullspaceProblem(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=j_c,
        a_zvcf=a_zvcf,
        tau_particular=tau_part,
        weight_mat=np.eye(4, dtype=np.float64),
        tau_prior=np.zeros(4, dtype=np.float64),
        tau_min=np.full(4, -20.0, dtype=np.float64),
        tau_max=np.full(4, 20.0, dtype=np.float64),
    )
    res = optimize_zvcf_nullspace(prob)

    expected = np.array([1.6, 0.8, 1.6, 0.8], dtype=np.float64)
    assert np.max(np.abs(res.tau_opt - expected)) <= 1e-12
    assert abs(res.objective_value - 3.2) <= 1e-12
    assert res.zvcf_residual_inf <= 1e-12
    assert not res.is_box_active


def test_t3_box_constrained_active_set_and_infeasible_abstention() -> None:
    m_mat, b_mat, j_c, a_zvcf, tau_part = _closed_chain_two_arm_fixture()
    # Cap tau0 <= 1.0 and tau2 <= 1.0 -> forces active saturation at 1.0 on
    # tau0, tau2. Remaining demand: 0.5*tau1 + 0.5*tau3 = 2.0 -> min norm gives
    # tau1 = tau3 = 2.0
    prob = ZvcfNullspaceProblem(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=j_c,
        a_zvcf=a_zvcf,
        tau_particular=tau_part,
        weight_mat=np.eye(4, dtype=np.float64),
        tau_prior=np.zeros(4, dtype=np.float64),
        tau_min=np.full(4, -5.0, dtype=np.float64),
        tau_max=np.array([1.0, 5.0, 1.0, 5.0], dtype=np.float64),
    )
    res = optimize_zvcf_nullspace(prob)

    expected = np.array([1.0, 2.0, 1.0, 2.0], dtype=np.float64)
    assert np.max(np.abs(res.tau_opt - expected)) <= 1e-10
    assert res.zvcf_residual_inf <= 1e-12
    assert res.is_box_active

    # Max achievable A @ tau under tau_max=[0.5, 0.5, 0.5, 0.5] is
    # 0.25*(1.5) = 0.375 < 1.0
    infeasible = ZvcfNullspaceProblem(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=j_c,
        a_zvcf=a_zvcf,
        tau_particular=tau_part,
        weight_mat=np.eye(4, dtype=np.float64),
        tau_prior=np.zeros(4, dtype=np.float64),
        tau_min=np.full(4, -0.5, dtype=np.float64),
        tau_max=np.full(4, 0.5, dtype=np.float64),
    )
    with pytest.raises(ZvcfInfeasibleBoundsError):
        optimize_zvcf_nullspace(infeasible)


def test_t4_benchmark_harness_parity_against_full_kkt_solver() -> None:
    m_mat, b_mat, j_c, a_zvcf, tau_part = _closed_chain_two_arm_fixture()
    w_mat = np.diag(np.array([1.0, 2.5, 1.5, 3.0], dtype=np.float64))
    prior = np.array([0.2, -0.1, 0.4, 0.0], dtype=np.float64)
    prob = ZvcfNullspaceProblem(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=j_c,
        a_zvcf=a_zvcf,
        tau_particular=tau_part,
        weight_mat=w_mat,
        tau_prior=prior,
        tau_min=np.array([-5.0, -5.0, -5.0, -5.0], dtype=np.float64),
        tau_max=np.array([1.2, 5.0, 5.0, 5.0], dtype=np.float64),
    )
    bench = benchmark_nullspace_vs_full_solver(prob, n_repeats=5)

    assert bench.dim_full == 4
    assert bench.dim_nullspace == 3
    assert bench.max_tau_diff_inf <= 1e-10
    assert bench.objective_diff_abs <= 1e-11
    assert bench.nullspace_zvcf_residual_inf <= 1e-12
    assert bench.full_zvcf_residual_inf <= 1e-12
    assert bench.nullspace_kkt_linear_ops < bench.full_kkt_linear_ops
    assert bench.median_nullspace_time_s > 0.0


def test_t5_zero_nullity_passthrough_and_input_immutability() -> None:
    m_mat = np.array([[2.0]], dtype=np.float64)
    b_mat = np.array([[1.0]], dtype=np.float64)
    tau_part = np.array([6.0], dtype=np.float64)
    prob = ZvcfNullspaceProblem(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=np.zeros((0, 1), dtype=np.float64),
        a_zvcf=np.array([3.0], dtype=np.float64),
        tau_particular=tau_part,
        weight_mat=np.array([[1.0]], dtype=np.float64),
        tau_prior=np.array([0.0], dtype=np.float64),
        tau_min=np.array([-10.0], dtype=np.float64),
        tau_max=np.array([10.0], dtype=np.float64),
    )
    res = optimize_zvcf_nullspace(prob)

    assert res.nullity == 0
    assert res.null_coords.shape == (0,)
    assert np.allclose(res.tau_opt, [6.0], atol=1e-14)
    assert np.array_equal(tau_part, np.array([6.0], dtype=np.float64))


def test_t6_pre_coercion_rejects_bool_nan_inf_non_spd_and_legacy_v1() -> None:
    m_mat, b_mat, j_c, a_zvcf, tau_part = _closed_chain_two_arm_fixture()
    base_kw = dict(
        m_mat=m_mat,
        b_mat=b_mat,
        j_c=j_c,
        a_zvcf=a_zvcf,
        tau_particular=tau_part,
        weight_mat=np.eye(4, dtype=np.float64),
        tau_prior=np.zeros(4),
        tau_min=np.full(4, -10.0),
        tau_max=np.full(4, 10.0),
    )
    bad_cases = [
        {**base_kw, "a_zvcf": np.array([True, False])},
        {**base_kw, "tau_particular": np.array([4.0, np.nan, 0.0, 0.0])},
        {**base_kw, "tau_max": np.array([10.0, np.inf, 10.0, 10.0])},
        {**base_kw, "weight_mat": np.diag([1.0, -1.0, 1.0, 1.0])},
        {**base_kw, "decomposition_id": "zvcf/1"},
        {**base_kw, "frame_id": "y_up_rh"},
        {**base_kw, "tau_particular": np.zeros(4)},  # fails A @ tau_part == a_zvcf
    ]

    for bad in bad_cases:
        with pytest.raises(ZvcfNullspaceContractError):
            optimize_zvcf_nullspace(ZvcfNullspaceProblem(**bad))
