"""NSX R2 four-way rank/nullity decomposition and multiplier-gauge verifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

#: Largest absolute tolerance accepted when declaring two row gauges equivalent.
MAX_GAUGE_COMPARE_ATOL = 1e-6
#: Relative tolerance for treating ``gamma_c`` as lying in ``range(J_c)``.
GAMMA_CONSISTENCY_RTOL = 1e-12


class NsxR2RankGaugeContractError(ContractViolationError, ValueError):
    """Fail-closed DbC error for NSX R2 rank/nullity and gauge checks."""

    def __init__(
        self, msg: str, val: object = None, *, ctype: str = "pre-condition"
    ) -> None:
        super().__init__(ctype, msg, val)


@dataclass(frozen=True, slots=True)
class R2FourWayDecomposition:
    """Four-way orthogonal actuation decomposition and constraint projector."""

    d_act_dead: int
    d_loop_int: int
    d_task_null: int
    d_task_range: int
    constraint_rank: int
    gauge_nullity: int
    h_proj: np.ndarray
    p_act_dead: np.ndarray
    p_loop_int: np.ndarray
    p_task_null: np.ndarray
    p_task_range: np.ndarray


@dataclass(frozen=True, slots=True)
class MultiplierGaugeReport:
    """Redundant constraint multiplier-gauge isolation and KKT invariance report."""

    constraint_rank: int
    gauge_nullity: int
    is_unique_multiplier: bool
    p_gauge: np.ndarray
    lambda_min_norm: np.ndarray
    tau_constraint_nm: np.ndarray
    qddot_rad_s2: np.ndarray
    max_reaction_gauge_drift_nm: float
    max_qddot_gauge_drift_rad_s2: float


@dataclass(frozen=True, slots=True)
class ConstraintGaugeComparison:
    """Comparison between two constraint row-basis parameterizations."""

    passed: bool
    max_projector_diff: float
    max_reaction_diff_nm: float
    max_qddot_diff_rad_s2: float


@dataclass(frozen=True, slots=True)
class GaugeShiftInputs:
    """Optional reference and perturbation vectors for the multiplier-gauge check.

    ``bias_h_nm`` and ``gamma_c`` default to zero vectors; ``gauge_perturbation``
    defaults to the all-ones multiplier shift.
    """

    bias_h_nm: np.ndarray | None = None
    gamma_c: np.ndarray | None = None
    gauge_perturbation: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class ConstraintRowGaugePair:
    """Two row-basis parameterizations of the same constraint space."""

    j_c_a: np.ndarray
    j_c_b: np.ndarray


def _check(cond: bool, msg: str, val: object = None, *, is_post: bool = False) -> None:
    """Enforce DbC contract under both normal mode and python -O."""
    if not cond:
        raise NsxR2RankGaugeContractError(
            msg, val, ctype="post-condition" if is_post else "pre-condition"
        )
    (ensure if is_post else require)(cond, msg, val)


def _validate_array(arr: np.ndarray, name: str, *, ndim: int) -> np.ndarray:
    """Validate non-bool, non-object, finite NumPy array without mutating caller."""
    _check(isinstance(arr, np.ndarray), f"{name} must be a numpy.ndarray")
    _check(arr.dtype != np.bool_, f"{name} must not have bool dtype")
    real_kind = np.issubdtype(arr.dtype, np.integer) or np.issubdtype(
        arr.dtype, np.floating
    )
    _check(real_kind, f"{name} must have an integer or floating dtype", arr.dtype)
    _check(arr.ndim == ndim, f"{name} must be {ndim}D", arr.ndim)
    _check(all(d >= 1 for d in arr.shape), f"{name} dims must be >= 1", arr.shape)
    out = np.array(arr, dtype=np.float64, copy=True)
    _check(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    return out


def _validate_scalar(
    val: float, name: str, *, low: float, high: float | None = None
) -> float:
    """Validate finite non-bool float scalar within bounds."""
    _check(not isinstance(val, (bool, np.bool_)), f"{name} must not be bool", val)
    real = isinstance(val, (int, float, np.integer, np.floating))
    _check(real, f"{name} must be a real number", val)
    fval = float(val)
    _check(bool(np.isfinite(fval)), f"{name} must be finite", val)
    _check(fval >= low, f"{name} must be >= {low}", fval)
    if high is not None:
        _check(fval <= high, f"{name} must be <= {high}", fval)
    return fval


def _validate_spd_and_frame(
    m_mat: np.ndarray, frame_id: str, rcond: float
) -> tuple[np.ndarray, float]:
    """Validate frame_id, rcond, and symmetric positive-definite mass matrix."""
    _check(frame_id == "z_up_rh", "frame_id must be 'z_up_rh'", frame_id)
    rcond_val = _validate_scalar(rcond, "rcond", low=1e-15, high=1e-3)
    m = _validate_array(m_mat, "m_mat", ndim=2)
    _check(m.shape[0] == m.shape[1], "m_mat must be square", m.shape)
    sym_err = float(np.max(np.abs(m - m.T)))
    _check(sym_err <= 1e-12, "m_mat must be symmetric within 1e-12", sym_err)
    try:
        np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise NsxR2RankGaugeContractError("m_mat must be SPD", str(exc)) from exc
    return m, rcond_val


def _svd_null_projector(mat: np.ndarray, rcond: float) -> tuple[np.ndarray, int]:
    """Single DRY SVD helper returning (orthogonal null projector, numeric rank)."""
    _, s, vt = np.linalg.svd(mat, full_matrices=True)
    tol = rcond * max(1.0, float(s[0]) if s.size > 0 else 0.0)
    rank = int(np.sum(s > tol))
    v_null = vt[rank:, :]
    p_null = v_null.T @ v_null
    return 0.5 * (p_null + p_null.T), rank


def _compute_h_and_w_pinv(
    m: np.ndarray, j_c: np.ndarray, rcond: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute M^{-1}, W^+ = (J_c M^{-1} J_c^T)^+, and H = M^{-1} - M^{-1} J_c^T W^+ J_c M^{-1}."""
    m_inv = np.linalg.solve(m, np.eye(m.shape[0], dtype=np.float64))
    m_inv = 0.5 * (m_inv + m_inv.T)
    w_mat = 0.5 * (j_c @ m_inv @ j_c.T + (j_c @ m_inv @ j_c.T).T)
    u, s, vt = np.linalg.svd(w_mat, full_matrices=False)
    tol = rcond * max(1.0, float(s[0]) if s.size > 0 else 0.0)
    s_inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    w_pinv = 0.5 * ((vt.T * s_inv) @ u.T + ((vt.T * s_inv) @ u.T).T)
    h_raw = m_inv - m_inv @ j_c.T @ w_pinv @ j_c @ m_inv
    return m_inv, w_pinv, 0.5 * (h_raw + h_raw.T)


def decompose_r2_four_way_nullspace(
    m_mat: np.ndarray,
    b_mat: np.ndarray,
    j_c: np.ndarray,
    j_t: np.ndarray,
    *,
    rcond: float = 1e-12,
    frame_id: str = "z_up_rh",
) -> R2FourWayDecomposition:
    """Decompose R^{nu} into four orthogonal actuation subspaces via nested kernels."""
    m, rcond_val = _validate_spd_and_frame(m_mat, frame_id, rcond)
    nv = m.shape[0]
    b, jc, jt = (
        _validate_array(b_mat, "b_mat", ndim=2),
        _validate_array(j_c, "j_c", ndim=2),
        _validate_array(j_t, "j_t", ndim=2),
    )
    _check(
        b.shape[0] == nv and jc.shape[1] == nv and jt.shape[1] == nv,
        "Matrix shape mismatch with nv",
    )
    nu, m_rows = b.shape[1], jc.shape[0]
    _, _, h_proj = _compute_h_and_w_pinv(m, jc, rcond_val)
    _, rank_c = _svd_null_projector(jc.T, rcond_val)
    p_0, rank_b = _svd_null_projector(b, rcond_val)
    p_01, rank_hb = _svd_null_projector(h_proj @ b, rcond_val)
    p_012, rank_jthb = _svd_null_projector(jt @ h_proj @ b, rcond_val)
    p_loop = 0.5 * ((p_01 - p_0) + (p_01 - p_0).T)
    p_tnull = 0.5 * ((p_012 - p_01) + (p_012 - p_01).T)
    p_trang = 0.5 * ((np.eye(nu) - p_012) + (np.eye(nu) - p_012).T)
    dims = (nu - rank_b, rank_b - rank_hb, rank_hb - rank_jthb, rank_jthb)
    _check(
        min(dims) >= 0 and sum(dims) == nu,
        "Invalid subspace dimensions",
        dims,
        is_post=True,
    )
    for proj, dim in zip((p_0, p_loop, p_tnull, p_trang), dims, strict=True):
        _check(
            abs(float(np.trace(proj)) - dim) <= 1e-10,
            "Projector trace mismatch",
            is_post=True,
        )
    _check(
        float(np.max(np.abs(p_0 + p_loop + p_tnull + p_trang - np.eye(nu)))) <= 1e-12,
        "Projector sum != I",
        is_post=True,
    )
    return R2FourWayDecomposition(
        *dims, rank_c, m_rows - rank_c, h_proj, p_0, p_loop, p_tnull, p_trang
    )


def verify_multiplier_gauge_invariance(
    m_mat: np.ndarray,
    b_mat: np.ndarray,
    j_c: np.ndarray,
    tau_nm: np.ndarray,
    *,
    shift: GaugeShiftInputs | None = None,
    rcond: float = 1e-12,
    frame_id: str = "z_up_rh",
) -> MultiplierGaugeReport:
    """Verify redundant constraint multiplier-gauge isolation and KKT invariance."""
    m, rcond_val = _validate_spd_and_frame(m_mat, frame_id, rcond)
    nv = m.shape[0]
    b, jc, tau = (
        _validate_array(b_mat, "b_mat", ndim=2),
        _validate_array(j_c, "j_c", ndim=2),
        _validate_array(tau_nm, "tau_nm", ndim=1),
    )
    _check(
        b.shape[0] == nv and jc.shape[1] == nv and tau.shape[0] == b.shape[1],
        "Shape mismatch",
    )
    m_rows = jc.shape[0]
    shift_ok = shift is None or isinstance(shift, GaugeShiftInputs)
    _check(shift_ok, "shift must be GaugeShiftInputs or None", type(shift).__name__)
    shift_in = shift if shift is not None else GaugeShiftInputs()
    bias_h = (
        np.zeros(nv, dtype=np.float64)
        if shift_in.bias_h_nm is None
        else _validate_array(shift_in.bias_h_nm, "bias_h_nm", ndim=1)
    )
    gamma = (
        np.zeros(m_rows, dtype=np.float64)
        if shift_in.gamma_c is None
        else _validate_array(shift_in.gamma_c, "gamma_c", ndim=1)
    )
    _check(bias_h.shape[0] == nv and gamma.shape[0] == m_rows, "Vector length mismatch")
    m_inv, w_pinv, _ = _compute_h_and_w_pinv(m, jc, rcond_val)
    p_gauge, rank_c = _svd_null_projector(jc.T, rcond_val)
    gen_force = b @ tau - bias_h
    lam_min = w_pinv @ (gamma - jc @ (m_inv @ gen_force))
    tau_c = jc.T @ lam_min
    qddot = m_inv @ (gen_force + tau_c)
    eta_raw = (
        np.ones(m_rows, dtype=np.float64)
        if shift_in.gauge_perturbation is None
        else _validate_array(shift_in.gauge_perturbation, "gauge_perturbation", ndim=1)
    )
    _check(eta_raw.shape[0] == m_rows, "gauge_perturbation len mismatch")
    tau_c_shift = jc.T @ (lam_min + p_gauge @ eta_raw)
    qddot_shift = m_inv @ (gen_force + tau_c_shift)
    kkt_res = float(np.max(np.abs(m @ qddot - tau_c - gen_force)))
    _check(
        kkt_res <= 1e-11 * max(1.0, float(np.max(np.abs(gen_force)))),
        "KKT residual exceeded",
        kkt_res,
        is_post=True,
    )
    gamma_scale = max(1.0, float(np.max(np.abs(gamma))))
    _check(
        float(np.max(np.abs(p_gauge @ gamma))) <= GAMMA_CONSISTENCY_RTOL * gamma_scale,
        "gamma_c must lie in range(J_c); inconsistent constraint acceleration",
        gamma,
    )
    acc_res = float(np.max(np.abs(jc @ qddot - gamma)))
    _check(
        acc_res <= 1e-11 * gamma_scale,
        "Constraint accel residual",
        acc_res,
        is_post=True,
    )
    return MultiplierGaugeReport(
        rank_c,
        m_rows - rank_c,
        m_rows == rank_c,
        p_gauge,
        lam_min,
        tau_c,
        qddot,
        float(np.max(np.abs(tau_c_shift - tau_c))),
        float(np.max(np.abs(qddot_shift - qddot))),
    )


def compare_constraint_row_gauges(
    m_mat: np.ndarray,
    b_mat: np.ndarray,
    gauge_pair: ConstraintRowGaugePair,
    j_t: np.ndarray,
    tau_nm: np.ndarray,
    *,
    rcond: float = 1e-12,
    atol: float = 1e-11,
    frame_id: str = "z_up_rh",
) -> ConstraintGaugeComparison:
    """Compare decompositions and KKT solutions across two constraint row gauges."""
    atol_val = _validate_scalar(atol, "atol", low=1e-15, high=MAX_GAUGE_COMPARE_ATOL)
    _check(
        isinstance(gauge_pair, ConstraintRowGaugePair),
        "gauge_pair must be ConstraintRowGaugePair",
        type(gauge_pair).__name__,
    )
    dec_a = decompose_r2_four_way_nullspace(
        m_mat, b_mat, gauge_pair.j_c_a, j_t, rcond=rcond, frame_id=frame_id
    )
    dec_b = decompose_r2_four_way_nullspace(
        m_mat, b_mat, gauge_pair.j_c_b, j_t, rcond=rcond, frame_id=frame_id
    )
    rep_a = verify_multiplier_gauge_invariance(
        m_mat, b_mat, gauge_pair.j_c_a, tau_nm, rcond=rcond, frame_id=frame_id
    )
    rep_b = verify_multiplier_gauge_invariance(
        m_mat, b_mat, gauge_pair.j_c_b, tau_nm, rcond=rcond, frame_id=frame_id
    )
    max_proj = float(
        max(
            np.max(np.abs(dec_a.h_proj - dec_b.h_proj)),
            np.max(np.abs(dec_a.p_act_dead - dec_b.p_act_dead)),
            np.max(np.abs(dec_a.p_loop_int - dec_b.p_loop_int)),
            np.max(np.abs(dec_a.p_task_null - dec_b.p_task_null)),
            np.max(np.abs(dec_a.p_task_range - dec_b.p_task_range)),
        )
    )
    max_rxn = float(np.max(np.abs(rep_a.tau_constraint_nm - rep_b.tau_constraint_nm)))
    max_qdd = float(np.max(np.abs(rep_a.qddot_rad_s2 - rep_b.qddot_rad_s2)))
    return ConstraintGaugeComparison(
        max_proj <= atol_val and max_rxn <= atol_val and max_qdd <= atol_val,
        max_proj,
        max_rxn,
        max_qdd,
    )
