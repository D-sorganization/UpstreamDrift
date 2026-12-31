"""Induced-acceleration gravity-sign & 2-link pendulum cross-check gate.

Implements UpstreamDrift#15008 Slice 2 (Refs #15008, #15009) in canonical
``z_up_rh`` coordinates with SI units and ``np.float64`` precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2

GRAVITY_Z_UP_MPS2: tuple[float, float, float] = (0.0, 0.0, -float(GRAVITY_M_S2))
CANONICAL_FRAME_ID: str = "z_up_rh"
_SINGULAR_G_TOL: float = 1e-12
_SYM_TOL: float = 1e-14


class InducedAccelAuditError(ValueError):
    """Base Design-by-Contract error for induced-acceleration audits."""


class InducedAccelInputError(InducedAccelAuditError):
    """Raised when raw inputs violate type, finiteness, or shape contracts."""


class InducedAccelFrameError(InducedAccelAuditError):
    """Raised when frame_id is not canonical ``z_up_rh``."""


class InducedAccelMassMatrixError(InducedAccelAuditError):
    """Raised when the mass matrix fails symmetry or SPD checks."""


def _nz(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _has_bool(raw: object) -> bool:
    if isinstance(raw, (bool, np.bool_)):
        return True
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            return True
        return raw.dtype == object and any(_has_bool(x) for x in raw.flat)
    return isinstance(raw, (list, tuple)) and any(_has_bool(x) for x in raw)


def _req_pos(raw: object, name: str) -> float:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, np.number)
    ):
        raise InducedAccelInputError(f"{name} must be a real scalar")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise InducedAccelInputError(f"{name} overflows float64") from exc
    if not np.isfinite(val) or val <= 0.0:
        raise InducedAccelInputError(f"{name} must be finite and > 0, got {val}")
    return val


_REAL_DTYPE_KINDS: frozenset[str] = frozenset("iuf")


def _reject_non_real_input(raw: object, name: str) -> None:
    """Reject non-real (bool, complex, string, object) values before coercion."""
    if isinstance(raw, np.ndarray):
        if raw.dtype.kind not in _REAL_DTYPE_KINDS:
            raise InducedAccelInputError(
                f"{name} must be real numeric, got dtype {raw.dtype}"
            )
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            _reject_non_real_input(item, name)
    elif isinstance(raw, np.generic) and not isinstance(raw, np.bool_):
        if raw.dtype.kind not in _REAL_DTYPE_KINDS:
            raise InducedAccelInputError(
                f"{name} must be real numeric, got dtype {raw.dtype}"
            )
    elif not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise InducedAccelInputError(
            f"{name} must contain real numbers, got {type(raw).__name__}"
        )


def _req_f64(raw: object, shape: tuple[int, ...] | None, name: str) -> np.ndarray:
    if _has_bool(raw):
        raise InducedAccelInputError(f"{name} must not contain boolean values")
    _reject_non_real_input(raw, name)
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InducedAccelInputError(f"{name} invalid float64") from exc
    if shape is not None and arr.shape != shape:
        raise InducedAccelInputError(f"{name} shape {arr.shape} != {shape}")
    if not np.all(np.isfinite(arr)):
        raise InducedAccelInputError(f"{name} must be finite")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class TwoLinkPendulumParams:
    """Physical parameters for a planar 2-link pendulum in ``z_up_rh``."""

    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    lc1: float = 0.5
    lc2: float = 0.5
    i1: float = 1.0 / 12.0
    i2: float = 1.0 / 12.0
    g_mps2: float = float(GRAVITY_M_S2)

    def __post_init__(self) -> None:
        for k in ("m1", "m2", "l1", "lc1", "lc2", "i1", "i2", "g_mps2"):
            object.__setattr__(self, k, _req_pos(getattr(self, k), k))


@dataclass(frozen=True, slots=True)
class InducedAccelSample:
    """Pointwise induced-acceleration decomposition sample (SI, ``z_up_rh``)."""

    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray
    a_grav: np.ndarray
    a_cor: np.ndarray
    a_tau: np.ndarray
    a_total: np.ndarray

    def __post_init__(self) -> None:
        for k in ("q", "qd", "tau", "a_grav", "a_cor", "a_tau", "a_total"):
            object.__setattr__(self, k, _req_f64(getattr(self, k), (2,), k))


@dataclass(frozen=True, slots=True)
class InducedAccelRolloutInputs:
    """Time-indexed rollout arrays for the induced-acceleration audit."""

    time_s: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray
    a_grav: np.ndarray
    a_cor: np.ndarray
    a_tau: np.ndarray

    def __post_init__(self) -> None:
        t_arr = _req_f64(self.time_s, None, "time_s")
        if (
            t_arr.ndim != 1
            or t_arr.shape[0] < 2
            or not bool(np.all(np.diff(t_arr) > 0.0))
        ):
            raise InducedAccelAuditError(
                "time_s must be strictly increasing 1D (N >= 2)"
            )
        shape = (t_arr.shape[0], 2)
        for k in ("q", "qd", "tau", "a_grav", "a_cor", "a_tau"):
            object.__setattr__(self, k, _req_f64(getattr(self, k), shape, k))
        object.__setattr__(self, "time_s", t_arr)


@dataclass(frozen=True, slots=True)
class InducedAccelAuditVerdict:
    """Audit verdict for pointwise or rollout induced-acceleration checks."""

    passed: bool
    gravity_sign_ok: bool
    failed_gates: tuple[str, ...]
    gravity_parity_err: float
    superposition_err: float
    power_energy_err: float
    impulse_velocity_err: float = 0.0

    def __post_init__(self) -> None:
        if self.passed != (len(self.failed_gates) == 0):
            raise InducedAccelAuditError("passed must match failed_gates emptiness")
        for k in (
            "gravity_parity_err",
            "superposition_err",
            "power_energy_err",
            "impulse_velocity_err",
        ):
            val = float(getattr(self, k))
            if not np.isfinite(val) or val < 0.0:
                raise InducedAccelAuditError(f"{k} must be finite and >= 0")
            object.__setattr__(self, k, _nz(val))


def _check_frame_params(params: TwoLinkPendulumParams, frame_id: str) -> None:
    if frame_id != CANONICAL_FRAME_ID:
        raise InducedAccelFrameError(f"frame_id must be {CANONICAL_FRAME_ID!r}")
    if not isinstance(params, TwoLinkPendulumParams):
        raise InducedAccelInputError("params must be TwoLinkPendulumParams")


def _two_link_matrices(
    q: np.ndarray, qd: np.ndarray, p: TwoLinkPendulumParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q1, q2, qd1, qd2 = float(q[0]), float(q[1]), float(qd[0]), float(qd[1])
    c2, s2 = float(np.cos(q2)), float(np.sin(q2))
    alpha = p.i1 + p.i2 + p.m1 * p.lc1**2 + p.m2 * (p.l1**2 + p.lc2**2)
    beta, delta = p.m2 * p.l1 * p.lc2, p.i2 + p.m2 * p.lc2**2
    m11, m12 = alpha + 2.0 * beta * c2, delta + beta * c2
    m_mat = np.array([[m11, m12], [m12, delta]], dtype=np.float64)
    if float(np.max(np.abs(m_mat - m_mat.T))) > _SYM_TOL:
        raise InducedAccelMassMatrixError("Mass matrix failed symmetry check")
    try:
        np.linalg.cholesky(m_mat)
    except np.linalg.LinAlgError as exc:
        raise InducedAccelMassMatrixError("Mass matrix is not SPD") from exc
    c_vec = np.array([-beta * s2 * (2.0 * qd1 + qd2) * qd2, beta * s2 * qd1 * qd1])
    m_eff, m2_eff = (p.m1 * p.lc1 + p.m2 * p.l1) * p.g_mps2, p.m2 * p.lc2 * p.g_mps2
    g12 = m2_eff * float(np.cos(q1 + q2))
    g_vec = np.array([m_eff * float(np.cos(q1)) + g12, g12], dtype=np.float64)
    pot = m_eff * float(np.sin(q1)) + m2_eff * float(np.sin(q1 + q2))
    return m_mat, c_vec, g_vec, pot


def two_link_analytic_decomposition(
    q: object,
    qd: object,
    tau: object,
    params: TwoLinkPendulumParams = TwoLinkPendulumParams(),
    *,
    frame_id: str = CANONICAL_FRAME_ID,
) -> InducedAccelSample:
    """Compute exact Lagrangian induced accelerations for a 2-link pendulum."""
    _check_frame_params(params, frame_id)
    q_a, qd_a, tau_a = (
        _req_f64(q, (2,), "q"),
        _req_f64(qd, (2,), "qd"),
        _req_f64(tau, (2,), "tau"),
    )
    m_mat, c_vec, g_vec, _ = _two_link_matrices(q_a, qd_a, params)
    ag, ac, at = (
        np.linalg.solve(m_mat, -g_vec),
        np.linalg.solve(m_mat, -c_vec),
        np.linalg.solve(m_mat, tau_a),
    )
    return InducedAccelSample(
        q=q_a, qd=qd_a, tau=tau_a, a_grav=ag, a_cor=ac, a_tau=at, a_total=ag + ac + at
    )


def _make_verdict(
    gates: tuple[tuple[bool, str], ...],
    gravity_sign_ok: bool,
    g_err: float,
    s_err: float,
    p_err: float,
    i_err: float = 0.0,
) -> InducedAccelAuditVerdict:
    failed = tuple(name for cond, name in gates if cond)
    return InducedAccelAuditVerdict(
        passed=not failed,
        gravity_sign_ok=gravity_sign_ok,
        failed_gates=failed,
        gravity_parity_err=_nz(g_err),
        superposition_err=_nz(s_err),
        power_energy_err=_nz(p_err),
        impulse_velocity_err=_nz(i_err),
    )


def audit_induced_accel_pointwise(
    sample: InducedAccelSample,
    params: TwoLinkPendulumParams = TwoLinkPendulumParams(),
    *,
    frame_id: str = CANONICAL_FRAME_ID,
    atol: float = 1e-10,
) -> InducedAccelAuditVerdict:
    """Audit pointwise induced-acceleration gravity sign, parity, and power."""
    _check_frame_params(params, frame_id)
    tol = _req_pos(atol, "atol")
    if not isinstance(sample, InducedAccelSample):
        raise InducedAccelInputError("sample must be InducedAccelSample")
    m_mat, _, g_vec, _ = _two_link_matrices(sample.q, sample.qd, params)
    g_err = float(np.max(np.abs(sample.a_grav - np.linalg.solve(m_mat, -g_vec))))
    s_err = float(
        np.max(np.abs((sample.a_grav + sample.a_cor + sample.a_tau) - sample.a_total))
    )
    p_scale = max(1.0, abs(float(sample.qd @ g_vec)))
    p_err = (
        abs(float(sample.qd @ (m_mat @ sample.a_grav) + sample.qd @ g_vec)) / p_scale
    )
    g_ok = (
        float(np.linalg.norm(g_vec)) <= _SINGULAR_G_TOL
        or float(sample.a_grav @ g_vec) < 0.0
    )
    gates = (
        (not g_ok, "GRAVITY_SIGN"),
        (g_err > tol, "GRAVITY_PARITY"),
        (s_err > tol, "SUPERPOSITION"),
        (p_err > tol, "POWER_ENERGY"),
    )
    return _make_verdict(gates, g_ok, g_err, s_err, p_err)


def audit_induced_accel_rollout(
    inputs: InducedAccelRolloutInputs,
    params: TwoLinkPendulumParams = TwoLinkPendulumParams(),
    *,
    frame_id: str = CANONICAL_FRAME_ID,
    energy_atol: float = 1e-5,
    impulse_atol: float = 1e-5,
) -> InducedAccelAuditVerdict:
    """Audit rollout gravity sign, mechanical work-energy, and impulse closure."""
    _check_frame_params(params, frame_id)
    e_tol, i_tol = (
        _req_pos(energy_atol, "energy_atol"),
        _req_pos(impulse_atol, "impulse_atol"),
    )
    if not isinstance(inputs, InducedAccelRolloutInputs):
        raise InducedAccelInputError("inputs must be InducedAccelRolloutInputs")
    t_arr = inputs.time_s
    q_tr, qd_tr, tau_tr = inputs.q, inputs.qd, inputs.tau
    ag_tr, ac_tr, at_tr = inputs.a_grav, inputs.a_cor, inputs.a_tau
    n = t_arr.shape[0]

    energies, powers = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    g_ok, g_err = True, 0.0
    for k in range(n):
        m_mat, _, g_vec, pot = _two_link_matrices(q_tr[k], qd_tr[k], params)
        energies[k] = 0.5 * float(qd_tr[k] @ (m_mat @ qd_tr[k])) + pot
        powers[k] = float(qd_tr[k] @ tau_tr[k])
        g_err = max(
            g_err, float(np.max(np.abs(ag_tr[k] - np.linalg.solve(m_mat, -g_vec))))
        )
        if (
            float(np.linalg.norm(g_vec)) > _SINGULAR_G_TOL
            and float(ag_tr[k] @ g_vec) >= 0.0
        ):
            g_ok = False

    dt = np.diff(t_arr)
    w_trap = np.concatenate(([0.0], np.cumsum(0.5 * (powers[:-1] + powers[1:]) * dt)))
    p_err = float(np.max(np.abs(energies - energies[0] - w_trap)))
    a_tot = ag_tr + ac_tr + at_tr
    imp_int = np.sum(0.5 * (a_tot[:-1] + a_tot[1:]) * dt[:, None], axis=0)
    i_err = float(np.max(np.abs((qd_tr[-1] - qd_tr[0]) - imp_int)))
    gates = (
        (not g_ok, "GRAVITY_SIGN"),
        (g_err > e_tol, "GRAVITY_PARITY"),
        (p_err > e_tol, "POWER_ENERGY"),
        (i_err > i_tol, "IMPULSE_CLOSURE"),
    )
    return _make_verdict(gates, g_ok, g_err, 0.0, p_err, i_err)
