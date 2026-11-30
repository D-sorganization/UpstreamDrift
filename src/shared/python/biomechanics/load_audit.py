"""Independent biomechanics load, projector, and KKT ZTCF/ZVCF audit (#16082)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.contracts import require
from src.shared.python.hand_load_nullspace.solver import (
    HandLoadProblem,
    kkt_residual,
    solve,
)


def _pre(ok: bool, msg: str) -> None:
    require(ok, msg)
    if not ok:
        raise ValueError(msg)


def _vec(value: ArrayLike, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    _pre(
        arr.shape == (n,) and bool(np.isfinite(arr).all()),
        f"{name} must be a finite {n}-vector",
    )
    return arr


def _mat(value: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    _pre(
        arr.ndim == 2 and bool(np.isfinite(arr).all()),
        f"{name} must be a finite 2D matrix",
    )
    return arr


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )


def _tup3(v: np.ndarray) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


@dataclass(frozen=True)
class ClubMomentumState:
    """Rigid-body club kinematics, inertia, gravity, and external wrench at hub."""

    mass_kg: float
    inertia_com_kg_m2: ArrayLike
    r_com_m: tuple[float, float, float]
    r_hub_m: tuple[float, float, float]
    a_com_mps2: tuple[float, float, float]
    g_mps2: tuple[float, float, float]
    omega_rad_s: tuple[float, float, float]
    alpha_rad_s2: tuple[float, float, float]
    external_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    external_moment_hub_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        _pre(
            math.isfinite(self.mass_kg) and self.mass_kg > 0.0,
            "mass_kg must be finite and > 0",
        )
        inertia = _mat(self.inertia_com_kg_m2, "inertia_com_kg_m2")
        _pre(
            inertia.shape == (3, 3)
            and bool(np.allclose(inertia, inertia.T, atol=1e-10)),
            "invalid inertia",
        )
        for field in fields(self):
            if field.name not in ("mass_kg", "inertia_com_kg_m2"):
                _vec(getattr(self, field.name), 3, field.name)


@dataclass(frozen=True)
class WrenchAuditResult:
    """Result of comparing a reported grip-hub wrench against momentum balance."""

    passed: bool
    expected_force_n: tuple[float, float, float]
    expected_moment_nm: tuple[float, float, float]
    force_residual_n: float
    moment_residual_nm: float
    wrench_residual: float


@dataclass(frozen=True)
class ProjectorAuditResult:
    """Comparison of velocity null-space N and grasp-map kernel K_G projectors."""

    passed: bool
    jc_n_residual: float
    n_idempotence_residual: float
    g_kg_residual: float
    kg_idempotence_residual: float
    velocity_nullspace_dim: int
    grasp_kernel_dim: int
    distinct_spaces: bool


@dataclass(frozen=True)
class LeastCancellationAuditResult:
    """Audit metrics for least-cancellation bilateral hand-load allocation."""

    passed: bool
    feasible: bool
    grasp_reconstruction_residual: float
    cancellation_n: float
    cancellation_match_residual: float
    scaling_consistency_residual: float
    kkt_stationarity: float | None


@dataclass(frozen=True)
class ConstrainedDynamicsSystem:
    """Constrained rigid-body dynamics inputs (M, C_v, g, tau, J_c, J_dot_v)."""

    mass_matrix: ArrayLike
    coriolis_v: ArrayLike
    gravity_g: ArrayLike
    tau: ArrayLike
    jacobian_c: ArrayLike
    j_dot_v: ArrayLike


@dataclass(frozen=True)
class ZtcfZvcfAuditResult:
    """Independent KKT constrained-solve ZTCF/ZVCF superposition audit."""

    passed: bool
    acc_superposition_residual: float
    lambda_superposition_residual: float
    kkt_total_residual: float
    kkt_ztcf_residual: float
    kkt_zvcf_residual: float
    reported_discrepancy: float | None


def reconstruct_club_net_wrench(
    state: ClubMomentumState,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct net hand-on-club force and moment at the grip hub."""
    _pre(isinstance(state, ClubMomentumState), "state must be a ClubMomentumState")
    r_rel = _vec(state.r_com_m, 3, "r_com_m") - _vec(state.r_hub_m, 3, "r_hub_m")
    a_eff = _vec(state.a_com_mps2, 3, "a_com_mps2") - _vec(state.g_mps2, 3, "g_mps2")
    omega = _vec(state.omega_rad_s, 3, "omega_rad_s")
    alpha = _vec(state.alpha_rad_s2, 3, "alpha_rad_s2")
    inertia = np.asarray(state.inertia_com_kg_m2, dtype=np.float64)
    f_net = state.mass_kg * a_eff - _vec(state.external_force_n, 3, "external_force_n")
    m_net = (
        inertia @ alpha
        + np.cross(omega, inertia @ omega)
        + np.cross(r_rel, state.mass_kg * a_eff)
        - _vec(state.external_moment_hub_nm, 3, "external_moment_hub_nm")
    )
    return f_net, m_net


def audit_wrench_reconstruction(
    state: ClubMomentumState,
    reported_force_n: ArrayLike,
    reported_moment_nm: ArrayLike,
    tol: float = 1e-6,
) -> WrenchAuditResult:
    """Verify a reported grip-hub wrench matches independent club momentum balance."""
    _pre(math.isfinite(tol) and tol > 0.0, "tol must be positive")
    f_exp, m_exp = reconstruct_club_net_wrench(state)
    rep_f = _vec(reported_force_n, 3, "reported_force_n")
    rep_m = _vec(reported_moment_nm, 3, "reported_moment_nm")
    f_res = float(np.linalg.norm(rep_f - f_exp))
    m_res = float(np.linalg.norm(rep_m - m_exp))
    return WrenchAuditResult(
        f_res <= tol and m_res <= tol,
        _tup3(f_exp),
        _tup3(m_exp),
        f_res,
        m_res,
        float(math.hypot(f_res, m_res)),
    )


def _null_projector(mat: np.ndarray, rcond: float = 1e-12) -> tuple[np.ndarray, int]:
    _, svals, vt = np.linalg.svd(mat, full_matrices=False)
    vt_r = vt[svals > rcond * svals.max()]  # same relative cutoff as np.linalg.pinv
    proj = np.eye(mat.shape[1], dtype=np.float64) - vt_r.T @ vt_r
    return proj, mat.shape[1] - int(vt_r.shape[0])


def audit_velocity_vs_grasp_kernel(
    jacobian_c: ArrayLike, grasp_map_g: ArrayLike, tol: float = 1e-8
) -> ProjectorAuditResult:
    """Audit velocity null-space N = I - J_c^+ J_c vs grasp kernel K_G = I - G^+ G."""
    _pre(math.isfinite(tol) and tol > 0.0, "tol must be positive")
    j_c, grasp = _mat(jacobian_c, "jacobian_c"), _mat(grasp_map_g, "grasp_map_g")
    _pre(min(j_c.shape) > 0 and min(grasp.shape) > 0, "matrices must be non-empty")
    proj_n, dim_n = _null_projector(j_c)
    proj_kg, dim_kg = _null_projector(grasp)
    jc_n = float(np.linalg.norm(j_c @ proj_n))
    n_idem = float(np.linalg.norm(proj_n @ proj_n - proj_n))
    g_kg = float(np.linalg.norm(grasp @ proj_kg))
    kg_idem = float(np.linalg.norm(proj_kg @ proj_kg - proj_kg))
    distinct = proj_n.shape != proj_kg.shape or not bool(
        np.allclose(proj_n, proj_kg, atol=tol)
    )
    ok = max(jc_n, n_idem, g_kg, kg_idem) <= tol and distinct
    return ProjectorAuditResult(
        ok, jc_n, n_idem, g_kg, kg_idem, dim_n, dim_kg, distinct
    )


def audit_least_cancellation_loads(
    problem: HandLoadProblem, tol: float = 1e-6
) -> LeastCancellationAuditResult:
    """Audit least-cancellation hand-load solution via hand_load_nullspace.solver."""
    _pre(
        isinstance(problem, HandLoadProblem) and math.isfinite(tol) and tol > 0.0,
        "bad args",
    )
    prob = replace(problem, objective="min_cancellation", alpha=None)
    sol = solve(prob)
    if (
        not sol.feasible
        or sol.f_l_n is None
        or sol.f_r_n is None
        or sol.m_l_nm is None
        or sol.m_r_nm is None
        or sol.net_force_n is None
        or sol.midhands_moment_nm is None
    ):
        return LeastCancellationAuditResult(
            False, False, float("inf"), float("nan"), float("inf"), float("inf"), None
        )
    left, right = _vec(prob.p_l, 3, "p_l"), _vec(prob.p_r, 3, "p_r")
    mid = 0.5 * (left + right)
    grasp = np.zeros((6, 12), dtype=np.float64)
    grasp[0:3, 0:3] = grasp[0:3, 6:9] = grasp[3:6, 3:6] = grasp[3:6, 9:12] = np.eye(3)
    grasp[3:6, 0:3], grasp[3:6, 6:9] = _skew(left - mid), _skew(right - mid)
    w_vec = np.concatenate([sol.f_l_n, sol.m_l_nm, sol.f_r_n, sol.m_r_nm])
    w_net = np.concatenate([sol.net_force_n, sol.midhands_moment_nm])
    grasp_res = float(np.linalg.norm(grasp @ w_vec - w_net))
    f_l, f_r = np.asarray(sol.f_l_n), np.asarray(sol.f_r_n)
    net_n = float(np.linalg.norm(sol.net_force_n))
    cancel = float(np.linalg.norm(f_l) + np.linalg.norm(f_r) - net_n)
    cancel_match = abs(cancel - float(sol.opposing_force_cancellation or 0.0))
    scale = 2.0
    cb, mf = prob.couple_bound_nm, prob.max_force_n
    s_prob = replace(
        prob,
        force_n=_tup3(scale * np.asarray(prob.force_n)),
        moment_nm=_tup3(scale * np.asarray(prob.moment_nm)),
        m_l_nm=_tup3(scale * np.asarray(prob.m_l_nm)),
        m_r_nm=_tup3(scale * np.asarray(prob.m_r_nm)),
        couple_bound_nm=None if cb is None else scale * cb,
        max_force_n=None if mf is None else scale * mf,
    )
    s_sol = solve(s_prob)
    scale_res = float("inf")
    if s_sol.feasible and s_sol.f_l_n is not None and s_sol.f_r_n is not None:
        d_l = float(np.linalg.norm(np.asarray(s_sol.f_l_n) - scale * f_l))
        d_r = float(np.linalg.norm(np.asarray(s_sol.f_r_n) - scale * f_r))
        scale_res = max(d_l, d_r)
    station = kkt_residual(prob, sol).stationarity
    passed = (
        max(grasp_res, cancel_match, scale_res) <= tol
        and cancel >= -tol
        and (station is None or station <= tol)
    )
    return LeastCancellationAuditResult(
        passed, True, grasp_res, cancel, cancel_match, scale_res, station
    )


def _solve_kkt(
    kkt_mat: np.ndarray, dyn_rhs: np.ndarray, kin_rhs: np.ndarray, n_dof: int
) -> tuple[np.ndarray, np.ndarray, float]:
    rhs = np.concatenate([dyn_rhs, kin_rhs])
    # Minimum-norm least squares matches loop_nullspace.constrained_dynamics:
    # exact unique a for consistent rank-deficient J_c; the residual then
    # flags an inconsistent closure instead of raising LinAlgError.
    sol = np.linalg.lstsq(kkt_mat, rhs, rcond=None)[0]
    return sol[:n_dof], sol[n_dof:], float(np.linalg.norm(kkt_mat @ sol - rhs))


def audit_ztcf_zvcf_constrained(
    system: ConstrainedDynamicsSystem,
    reported_ztcf_acc: ArrayLike | None = None,
    reported_zvcf_acc: ArrayLike | None = None,
    reported_ztcf_lambda: ArrayLike | None = None,
    reported_zvcf_lambda: ArrayLike | None = None,
    tol: float = 1e-7,
) -> ZtcfZvcfAuditResult:
    """Validate constrained ZTCF/ZVCF superposition via independent KKT solves;
    rank-deficient ``J_c`` reactions are audited in the provider min-norm gauge."""
    _pre(isinstance(system, ConstrainedDynamicsSystem), "bad system")
    _pre(math.isfinite(tol) and tol > 0.0, "tol must be positive")
    m_mat, j_c = _mat(system.mass_matrix, "M"), _mat(system.jacobian_c, "J_c")
    n_dof, n_con = m_mat.shape[0], j_c.shape[0]
    _pre(m_mat.shape == (n_dof, n_dof) and n_dof > 0, "bad M shape")
    _pre(j_c.shape == (n_con, n_dof) and n_con > 0, "bad J_c shape")
    tau_v = _vec(system.tau, n_dof, "tau")
    c_v = _vec(system.coriolis_v, n_dof, "coriolis_v")
    g_v = _vec(system.gravity_g, n_dof, "gravity_g")
    jdv = _vec(system.j_dot_v, n_con, "j_dot_v")
    kkt_mat = np.zeros((n_dof + n_con,) * 2, dtype=np.float64)
    kkt_mat[:n_dof, :n_dof] = m_mat
    kkt_mat[:n_dof, n_dof:] = -j_c.T
    kkt_mat[n_dof:, :n_dof] = j_c
    a_tot, lam_tot, res_tot = _solve_kkt(kkt_mat, tau_v - c_v - g_v, -jdv, n_dof)
    a_ztcf, lam_ztcf, res_ztcf = _solve_kkt(kkt_mat, -c_v - g_v, -jdv, n_dof)
    a_zvcf, lam_zvcf, res_zvcf = _solve_kkt(kkt_mat, tau_v, np.zeros(n_con), n_dof)
    acc_sup = float(np.linalg.norm(a_tot - (a_ztcf + a_zvcf)))
    lam_sup = float(np.linalg.norm(lam_tot - (lam_ztcf + lam_zvcf)))
    diffs = [
        float(np.linalg.norm(_vec(r, len(e), "reported") - e))
        for r, e in (
            (reported_ztcf_acc, a_ztcf),
            (reported_zvcf_acc, a_zvcf),
            (reported_ztcf_lambda, lam_ztcf),
            (reported_zvcf_lambda, lam_zvcf),
        )
        if r is not None
    ]
    rep_disc = max(diffs) if diffs else None
    passed = max(acc_sup, lam_sup, res_tot, res_ztcf, res_zvcf) <= tol and (
        rep_disc is None or rep_disc <= tol
    )
    return ZtcfZvcfAuditResult(
        passed, acc_sup, lam_sup, res_tot, res_ztcf, res_zvcf, rep_disc
    )
