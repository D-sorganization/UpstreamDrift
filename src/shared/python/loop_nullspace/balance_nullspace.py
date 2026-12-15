"""Rank-guarded balance null-space and counterfactual balance step (#15808).

Frame: right-handed Z-up, SI units, ``np.float64``. The ground reaction wrench
is expressed about the contact-plane origin (``z = 0``), so the loaded CoP is
``p_xy = [-m_y / f_z, m_x / f_z]``. Unlike the WP-0c ``pinv`` projector, the
balance Jacobian here must be full row rank and leave a non-trivial,
well-conditioned null space, otherwise the call fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.contracts import ensure, require
from src.shared.python.loop_nullspace import balance_swing_intervention as _bsi

Array = np.ndarray
_RANK_FLOOR = 1e-12
_COND_MAX = 1e10
_PROJECTOR_TOL = 1e-11
_CLOSURE_TOL = 1e-13
_TASK_TOL = 1e-11
_LOADED_GRF_N = 20.0


class RankDeficientJacobianError(_bsi.BalanceNullspaceError):
    """The balance Jacobian is rank deficient, leaves no null space, or is ill-conditioned."""


class SupportPolygonExitError(_bsi.BalanceNullspaceError):
    """The loaded CoP left the support hull (or its margin), or the foot is unloaded."""


@dataclass(frozen=True)
class NullspaceProjector:
    """Dynamically consistent projectors: ``J @ P == 0`` and ``J @ M^-1 @ N == 0``."""

    kinematic_projector: Array
    torque_projector: Array
    rank: int
    condition_number: float


@dataclass(frozen=True)
class CounterfactualBalanceResult:
    """Separate torque channels plus the balance verdict for one step."""

    u_ff: Array
    u_int: Array
    u_bal: Array
    u_sat: Array
    u_realized: Array
    cop_xy_m: Array | None
    support_margin_m: float | None
    in_support_polygon: bool
    admitted: bool
    task_accel_perturbation_inf: float


def _clean(value: ArrayLike, name: str) -> Array:
    """Reject bools before float coercion, then require finite float64 values."""
    raw = np.asarray(value, dtype=object)
    require(
        not any(isinstance(item, (bool, np.bool_)) for item in raw.ravel()),
        f"{name} must not contain booleans",
    )
    array = np.asarray(value, dtype=np.float64)
    require(bool(np.all(np.isfinite(array))), f"{name} must be finite")
    return array


def _vector(value: ArrayLike, name: str, size: int) -> Array:
    array = _clean(value, name)
    require(array.shape == (size,), f"{name} must have shape ({size},)", array.shape)
    return array


def _mass(value: ArrayLike) -> Array:
    mass = _clean(value, "mass_matrix")
    require(mass.ndim == 2, "mass_matrix must be a 2-D matrix", mass.shape)
    return _bsi._inertia(mass)


def _inf(matrix: Array) -> float:
    return float(np.max(np.abs(matrix), initial=0.0))


def _guarded_rank(delassus: Array, nv: int) -> tuple[int, float]:
    """Effective rank and condition number of ``W``; fail closed when degenerate."""
    singular = np.linalg.svd(delassus, compute_uv=False)
    if singular.size == 0 or float(singular[0]) <= _RANK_FLOOR:
        raise RankDeficientJacobianError("balance Jacobian is empty or zero")
    cutoff = max(_RANK_FLOOR, _RANK_FLOOR * float(singular[0]))
    rank = int(np.sum(singular > cutoff))
    if rank < delassus.shape[0]:
        raise RankDeficientJacobianError(
            f"balance Jacobian rank {rank} < {delassus.shape[0]} rows"
        )
    if rank >= nv:
        raise RankDeficientJacobianError("balance Jacobian leaves zero null space")
    condition = float(singular[0] / singular[rank - 1])
    if condition > _COND_MAX:
        raise RankDeficientJacobianError(f"Delassus condition {condition:.3e} > 1e10")
    return rank, condition


def _projector_from(mass: Array, jac: Array) -> NullspaceProjector:
    nv = mass.shape[0]
    minv_jt = np.linalg.solve(mass, jac.T)
    delassus = jac @ minv_jt
    delassus = 0.5 * (delassus + delassus.T)
    rank, condition = _guarded_rank(delassus, nv)
    eye = np.eye(nv)
    p_mat = eye - minv_jt @ np.linalg.solve(delassus, jac)
    n_mat = p_mat.T
    residual = max(
        _inf(p_mat @ p_mat - p_mat),
        _inf(jac @ p_mat),
        _inf(jac @ np.linalg.solve(mass, n_mat)),
        _inf(p_mat.T @ mass @ (eye - p_mat)),
    )
    ensure(residual <= _PROJECTOR_TOL, "projector invariants violated", residual)
    return NullspaceProjector(p_mat, n_mat, rank, condition)


def compute_balance_nullspace(
    *, j_bal: ArrayLike, mass_matrix: ArrayLike
) -> NullspaceProjector:
    """Rank-guarded M-weighted null-space of the balance task Jacobian ``J (m, nv)``."""
    mass = _mass(mass_matrix)
    jac = _clean(j_bal, "j_bal")
    require(
        jac.ndim == 2 and jac.shape[1] == mass.shape[0],
        "j_bal must be (m, nv)",
        jac.shape,
    )
    return _projector_from(mass, jac)


def _cop_margin(
    f_grf_n: ArrayLike, m_grf_origin_nm: ArrayLike, hull_xy: ArrayLike
) -> tuple[Array, float] | None:
    """Loaded CoP and signed inward hull margin, or ``None`` when unloaded."""
    force = _vector(f_grf_n, "f_grf_n", 3)
    moment = _vector(m_grf_origin_nm, "m_grf_origin_nm", 3)
    hull = _clean(hull_xy, "hull_xy")
    if float(force[2]) < _LOADED_GRF_N:
        return None
    cop = np.array([-moment[1] / force[2], moment[0] / force[2]], dtype=np.float64)
    _, margin = _bsi._support_margin(cop, hull)
    return cop, margin


def _margin_floor(margin_min_m: float) -> float:
    margin = float(_clean(margin_min_m, "margin_min_m"))
    require(margin >= 0.0, "margin_min_m must be >= 0", margin)
    return margin


def check_cop_support_polygon(
    *,
    f_grf_n: ArrayLike,
    m_grf_origin_nm: ArrayLike,
    hull_xy: ArrayLike,
    margin_min_m: float,
) -> tuple[Array, float]:
    """Return ``(cop_xy_m, margin_m)``; raise ``SupportPolygonExitError`` on exit."""
    floor = _margin_floor(margin_min_m)
    loaded = _cop_margin(f_grf_n, m_grf_origin_nm, hull_xy)
    if loaded is None:
        raise SupportPolygonExitError("foot is unloaded (f_z < 20 N); CoP undefined")
    cop, margin = loaded
    if margin < floor:
        raise SupportPolygonExitError(
            f"CoP margin {margin:.6f} m < required {floor:.6f} m"
        )
    return cop, margin


def evaluate_counterfactual_balance_step(  # noqa: PLR0913 - one channel per kwarg
    *,
    mass_matrix: ArrayLike,
    j_bal: ArrayLike,
    u_ff: ArrayLike,
    delta_u: ArrayLike,
    u_bal: ArrayLike,
    u_min: ArrayLike,
    u_max: ArrayLike,
    f_grf_n: ArrayLike,
    m_grf_origin_nm: ArrayLike,
    hull_xy: ArrayLike,
    margin_min_m: float,
) -> CounterfactualBalanceResult:
    """Project ``delta_u`` into the balance null space and audit the realized step.

    Precondition: fully actuated joint space (``u`` in ``R^nv``). The balance
    task perturbation is ``||J M^-1 (u_int + u_sat)||_inf``, so saturation that
    leaks into the balance task is never admitted.
    """
    mass = _mass(mass_matrix)
    nv = mass.shape[0]
    projector = compute_balance_nullspace(j_bal=j_bal, mass_matrix=mass)
    feed, delta, bal = (
        _vector(u_ff, "u_ff", nv),
        _vector(delta_u, "delta_u", nv),
        _vector(u_bal, "u_bal", nv),
    )
    lower, upper = _vector(u_min, "u_min", nv), _vector(u_max, "u_max", nv)
    require(bool(np.all(lower < upper)), "u_min < u_max is required")
    floor = _margin_floor(margin_min_m)
    intervention = projector.torque_projector @ delta
    command = feed + intervention + bal
    realized = np.clip(command, lower, upper)
    saturation = realized - command
    closure = _inf(feed + intervention + bal + saturation - realized)
    ensure(closure <= _CLOSURE_TOL * max(1.0, _inf(command)), "torque closure", closure)
    jac = _clean(j_bal, "j_bal")
    task = _inf(jac @ np.linalg.solve(mass, intervention + saturation))
    loaded = _cop_margin(f_grf_n, m_grf_origin_nm, hull_xy)
    inside = loaded is not None and loaded[1] >= floor
    cop, margin = (None, None) if loaded is None else loaded
    admitted = bool(inside and task <= _TASK_TOL * max(1.0, _inf(delta)))
    channels = (feed, intervention, bal, saturation, realized)
    return CounterfactualBalanceResult(*channels, cop, margin, inside, admitted, task)
