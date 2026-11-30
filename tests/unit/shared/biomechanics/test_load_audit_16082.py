"""Unit tests for PR-A2 biomechanics load audit (#16082)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.load_audit import (
    ClubMomentumState,
    ConstrainedDynamicsSystem,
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

    def _skew(v: np.ndarray) -> np.ndarray:
        return np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float
        )

    grasp = np.zeros((6, 12), dtype=float)
    grasp[0:3, 0:3] = grasp[0:3, 6:9] = grasp[3:6, 3:6] = grasp[3:6, 9:12] = np.eye(3)
    grasp[3:6, 0:3], grasp[3:6, 6:9] = _skew(p_l - mid), _skew(p_r - mid)

    res = audit_velocity_vs_grasp_kernel(j_c, grasp, tol=1e-10)
    assert res.passed
    assert (
        max(
            res.jc_n_residual,
            res.n_idempotence_residual,
            res.g_kg_residual,
            res.kg_idempotence_residual,
        )
        < 1e-12
    )
    assert (
        res.velocity_nullspace_dim == 3
        and res.grasp_kernel_dim == 6
        and res.distinct_spaces
    )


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
    tau, c_v, g = (
        np.array([12.0, -4.0, 6.0]),
        np.array([1.5, -2.0, 0.8]),
        np.array([0.0, 0.0, 9.81]),
    )
    j_dot_v = np.array([0.4])
    system = ConstrainedDynamicsSystem(m, c_v, g, tau, j_c, j_dot_v)

    ok = audit_ztcf_zvcf_constrained(system, tol=1e-8)
    assert ok.passed
    assert max(ok.acc_superposition_residual, ok.lambda_superposition_residual) < 1e-11
    assert (
        max(ok.kkt_total_residual, ok.kkt_ztcf_residual, ok.kkt_zvcf_residual) < 1e-11
    )

    bad = audit_ztcf_zvcf_constrained(
        system, reported_ztcf_acc=np.linalg.solve(m, -c_v - g), tol=1e-8
    )
    assert not bad.passed
    assert bad.reported_discrepancy is not None and bad.reported_discrepancy > 1e-2
