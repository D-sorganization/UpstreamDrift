"""Unit tests for PR-A2 biomechanics load audit (#16082)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.load_audit import (
    ClubMomentumState,
    ConstrainedDynamicsSystem,
    _skew,
    audit_least_cancellation_loads,
    audit_velocity_vs_grasp_kernel,
    audit_wrench_reconstruction,
    audit_ztcf_zvcf_constrained,
    reconstruct_club_net_wrench,
)
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem

pytestmark = [pytest.mark.unit]


def test_club_net_wrench_reconstruction_and_audit_passes_and_fails() -> None:
    """Reconstruct club net wrench at grip hub and fail on discrepancies."""
    state = ClubMomentumState(
        mass_kg=0.32,
        inertia_com_kg_m2=np.diag([0.04, 0.05, 0.002]),
        r_com_m=(0.4, -0.2, 0.9),
        r_hub_m=(0.0, 0.0, 1.1),
        a_com_mps2=(12.0, 5.0, -3.0),
        g_mps2=(0.0, 0.0, -9.81),
        omega_rad_s=(2.0, -10.0, 4.0),
        alpha_rad_s2=(15.0, -25.0, 8.0),
        external_force_n=(1.5, -0.5, 0.2),
        external_moment_hub_nm=(0.1, 0.2, -0.05),
    )
    f_exp, m_exp = reconstruct_club_net_wrench(state)
    r_rel = np.array(state.r_com_m) - np.array(state.r_hub_m)
    a_eff = np.array(state.a_com_mps2) - np.array(state.g_mps2)
    omega, alpha = np.array(state.omega_rad_s), np.array(state.alpha_rad_s2)
    inertia = np.asarray(state.inertia_com_kg_m2, dtype=float)
    f_manual = state.mass_kg * a_eff - np.array(state.external_force_n)
    m_manual = (
        inertia @ alpha
        + np.cross(omega, inertia @ omega)
        + np.cross(r_rel, state.mass_kg * a_eff)
        - np.array(state.external_moment_hub_nm)
    )
    np.testing.assert_allclose(f_exp, f_manual, atol=1e-12)
    np.testing.assert_allclose(m_exp, m_manual, atol=1e-12)
    assert audit_wrench_reconstruction(state, f_manual, m_manual, tol=1e-9).passed
    bad = audit_wrench_reconstruction(
        state, f_manual + np.array([0.5, 0.0, 0.0]), m_manual, tol=1e-6
    )
    assert not bad.passed
    assert bad.force_residual_n == pytest.approx(0.5, abs=1e-12)


def test_velocity_nullspace_vs_grasp_map_kernel_projectors() -> None:
    """Distinguish N = I - J_c^+ J_c from K_G = I - G^+ G mathematically."""
    j_c = np.array([[1.0, 0.0, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, -0.5, 0.2]], dtype=float)
    p_l, p_r = np.array([0.0, 0.0, -0.1]), np.array([0.0, 0.0, 0.1])
    mid = 0.5 * (p_l + p_r)
    grasp = np.zeros((6, 12), dtype=float)
    grasp[0:3, 0:3] = grasp[0:3, 6:9] = grasp[3:6, 3:6] = grasp[3:6, 9:12] = np.eye(3)
    grasp[3:6, 0:3], grasp[3:6, 6:9] = _skew(p_l - mid), _skew(p_r - mid)

    res = audit_velocity_vs_grasp_kernel(j_c, grasp, tol=1e-10)
    assert res.passed
    assert max(res.jc_n_residual, res.n_idempotence_residual) < 1e-12
    assert max(res.g_kg_residual, res.kg_idempotence_residual) < 1e-12
    assert res.velocity_nullspace_dim == 3 and res.grasp_kernel_dim == 6
    assert res.distinct_spaces


def test_projector_nullity_is_invariant_under_scalar_rescaling() -> None:
    """Review fix #16094: certified nullity must track the pinv SVD cutoff."""
    j_c, g = np.array([[1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]])
    for j_scale, g_scale in ((1e-14, 1.0), (1.0, 1e-14), (3.7, 1e6)):
        res = audit_velocity_vs_grasp_kernel(j_scale * j_c, g_scale * g, tol=1e-10)
        assert res.passed
        assert res.velocity_nullspace_dim == 1
        assert res.grasp_kernel_dim == 2
    zero = audit_velocity_vs_grasp_kernel(np.zeros((1, 2)), np.zeros((1, 3)))
    assert zero.velocity_nullspace_dim == 2 and zero.grasp_kernel_dim == 3


def test_least_cancellation_bilateral_hand_load_audit() -> None:
    """Audit least-cancellation solver output for wrench closure and scaling."""
    problem = HandLoadProblem(
        p_l=(0.0, 0.0, -0.12),
        p_r=(0.0, 0.0, 0.12),
        force_n=(18.0, -6.0, 32.0),
        moment_nm=(4.5, 2.0, -1.2),
        couple_policy="axial_only",
        objective="min_cancellation",
        load_kind="total",
    )
    audit = audit_least_cancellation_loads(problem, tol=1e-7)
    assert audit.passed and audit.feasible
    assert audit.grasp_reconstruction_residual < 1e-10
    assert audit.cancellation_n >= -1e-10
    assert audit.cancellation_match_residual < 1e-10
    assert audit.scaling_consistency_residual < 1e-10
    assert audit.kkt_stationarity is not None and audit.kkt_stationarity < 1e-10


def test_ztcf_zvcf_constrained_kkt_superposition_and_corruption_fail() -> None:
    """Validate KKT constrained ZTCF/ZVCF superposition and fail on corrupted splits."""
    m = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.2]], dtype=float)
    j_c = np.array([[1.0, -0.5, 0.25]], dtype=float)
    tau = np.array([12.0, -4.0, 6.0])
    c_v = np.array([1.5, -2.0, 0.8])
    g = np.array([0.0, 0.0, 9.81])
    j_dot_v = np.array([0.4])
    system = ConstrainedDynamicsSystem(m, c_v, g, tau, j_c, j_dot_v)

    ok = audit_ztcf_zvcf_constrained(system, tol=1e-8)
    assert ok.passed
    assert max(ok.acc_superposition_residual, ok.lambda_superposition_residual) < 1e-11
    assert max(ok.kkt_total_residual, ok.kkt_ztcf_residual) < 1e-11
    assert ok.kkt_zvcf_residual < 1e-11

    bad = audit_ztcf_zvcf_constrained(
        system, reported_ztcf_acc=np.linalg.solve(m, -c_v - g), tol=1e-8
    )
    assert not bad.passed
    assert bad.reported_discrepancy is not None and bad.reported_discrepancy > 1e-2


def test_kkt_audit_solves_redundant_consistent_rows_in_min_norm_gauge() -> None:
    """Review fix #16094: dependent closure rows must not crash the KKT audit."""
    j_rd = np.array([[1.0, 0.0], [2.0, 0.0]])
    red = ConstrainedDynamicsSystem(
        np.eye(2), np.zeros(2), np.zeros(2), np.array([1.0, 2.0]), j_rd, np.zeros(2)
    )
    ok = audit_ztcf_zvcf_constrained(red, reported_zvcf_lambda=[-0.2, -0.4], tol=1e-9)
    assert ok.passed and ok.reported_discrepancy is not None
    assert ok.reported_discrepancy < 1e-10
    skewed = audit_ztcf_zvcf_constrained(
        red, reported_zvcf_lambda=[0.8, -0.9], tol=1e-9
    )
    assert not skewed.passed and skewed.reported_discrepancy > 1e-1
    inconsistent = ConstrainedDynamicsSystem(
        np.eye(2), np.zeros(2), np.zeros(2), np.array([1.0, 2.0]), j_rd, [0.0, 1.0]
    )
    assert not audit_ztcf_zvcf_constrained(inconsistent, tol=1e-9).passed
