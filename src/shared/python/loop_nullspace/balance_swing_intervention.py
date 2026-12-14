"""Balance grip null-space and counterfactual swing step (WP-0c, #15808)."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.loop_nullspace.constrained_dynamics import (
    constrained_acceleration,
)

Array = np.ndarray
_SYM_TOL = 1e-12
_PROJECTOR_TOL = 1e-11
_RMS_LIMIT = 0.05
_AREA_TOL = 1e-8


class BalanceNullspaceError(ValueError):
    """Base error for the balance null-space contracts."""


class NonFiniteStateError(BalanceNullspaceError):
    """A numeric input contained NaN or +/-inf."""


class BooleanCoercionError(BalanceNullspaceError):
    """A numeric input contained a bool that would coerce to 0/1."""


class ActuatedRootViolationError(BalanceNullspaceError):
    """A floating-base root degree of freedom carried actuator authority."""


class BalanceMarginSpec(NamedTuple):
    min_cop_margin_m: float
    min_loaded_grf_n: float
    stick_skeleton: bool


class GripNullspaceResult(NamedTuple):
    N_c: Array
    N_grip: Array


class FiveChannelTorqueLedger(NamedTuple):
    u_ff: Array
    u_int: Array
    u_bal: Array
    u_sat: Array
    u_realized: Array


class CounterfactualSwingStepResult(NamedTuple):
    q_next: Array
    v_next: Array
    a_constrained: Array
    torque_ledger: FiveChannelTorqueLedger


@dataclass(frozen=True)
class SwingStepInputs:
    q: ArrayLike
    v: ArrayLike
    M: ArrayLike
    J_c: ArrayLike
    B: ArrayLike
    u_ff: ArrayLike
    u_int: ArrayLike
    u_bal: ArrayLike
    u_min: ArrayLike
    u_max: ArrayLike
    dt_s: float
    has_floating_root: bool
    h: ArrayLike | None = None
    Jdot_v: ArrayLike | None = None


class CopSupportMarginResult(NamedTuple):
    cop_in_hull: bool
    admitted: bool
    signed_margin_m: float


def _float_array(value: ArrayLike, name: str) -> Array:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or (
        raw.dtype == object
        and any(isinstance(item, (bool, np.bool_)) for item in raw.ravel())
    ):
        raise BooleanCoercionError(f"{name} must not contain booleans")
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise NonFiniteStateError(f"{name} must be finite")
    return array


def _shaped(value: ArrayLike, name: str, shape: tuple[int, ...] | None = None) -> Array:
    array = _float_array(value, name)
    if shape is not None and array.shape != shape:
        raise BalanceNullspaceError(f"{name} must have shape {shape}")
    return array


def _matrix(value: ArrayLike, name: str, columns: int | None = None) -> Array:
    array = _shaped(value, name)
    if array.ndim != 2 or (columns is not None and array.shape[1] != columns):
        raise BalanceNullspaceError(f"{name} must be a 2-D matrix")
    return array


def _inertia(value: ArrayLike) -> Array:
    mass = _matrix(value, "M")
    if mass.shape[0] != mass.shape[1] or (
        np.linalg.norm(mass - mass.T, np.inf) > _SYM_TOL
    ):
        raise BalanceNullspaceError("M must be square and symmetric")
    if float(np.min(np.linalg.eigvalsh(0.5 * (mass + mass.T)))) <= 1e-10:
        raise BalanceNullspaceError("M must be positive definite")
    return mass


def _support_margin(point: Array, hull_vertices: ArrayLike) -> tuple[bool, float]:
    hull = _float_array(hull_vertices, "hull_vertices_m")
    if hull.ndim != 2 or hull.shape[1] != 2 or hull.shape[0] < 3:
        raise BalanceNullspaceError("hull_vertices_m must be (V, 2) with V >= 3")
    crossed = (
        hull[:, 0] * np.roll(hull[:, 1], -1) - np.roll(hull[:, 0], -1) * hull[:, 1]
    )
    area = 0.5 * float(np.sum(crossed))
    if area <= _AREA_TOL:
        raise BalanceNullspaceError("hull_vertices_m must be counter-clockwise")
    edges = np.roll(hull, -1, axis=0) - hull
    edge_norms = np.linalg.norm(edges, axis=1)
    if float(np.min(edge_norms)) <= 0.0:
        raise BalanceNullspaceError("hull_vertices_m must not repeat a vertex")
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(
        edges[:, 0], -1
    )
    if float(np.min(turns)) < -1e-12:
        raise BalanceNullspaceError("hull_vertices_m must be convex")
    offsets = point - hull
    distance = (edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]) / edge_norms
    margin = float(np.min(distance))
    return margin >= 0.0, margin


def compute_balance_grip_nullspace_projector(
    M: ArrayLike, J_c: ArrayLike, G_grip: ArrayLike
) -> GripNullspaceResult:
    """M-weighted dynamically consistent null-space and grip force projectors."""
    mass = _inertia(M)
    n = mass.shape[0]
    jac = _matrix(J_c, "J_c", n)
    grip = _matrix(G_grip, "G_grip")
    inverse_jt = np.linalg.solve(mass, jac.T)
    delassus = jac @ inverse_jt
    pinv = np.linalg.pinv(0.5 * (delassus + delassus.T), rcond=1e-12, hermitian=True)
    projector = np.eye(n) - inverse_jt @ pinv @ jac
    grip_projector = np.eye(grip.shape[1]) - np.linalg.pinv(grip) @ grip
    residual = max(
        float(np.linalg.norm(projector @ projector - projector, np.inf)),
        float(np.linalg.norm(jac @ projector, np.inf)),
        float(np.linalg.norm(projector.T @ mass @ (np.eye(n) - projector), np.inf)),
        float(np.linalg.norm(grip @ grip_projector, np.inf)),
    )
    if residual > _PROJECTOR_TOL:
        raise BalanceNullspaceError("null-space projector broke its invariants")
    return GripNullspaceResult(projector, grip_projector)


def evaluate_cop_support_margin(
    cop_xy_m: ArrayLike,
    grf_z_n: ArrayLike,
    hull_vertices_m: ArrayLike,
    spec: BalanceMarginSpec,
) -> CopSupportMarginResult:
    """Signed CoP distance to the support hull with fail-closed admission."""
    if not isinstance(spec, BalanceMarginSpec) or spec.stick_skeleton:
        raise BalanceNullspaceError("spec must be a full-mesh BalanceMarginSpec")
    cop = _shaped(cop_xy_m, "cop_xy_m", (2,))
    in_hull, margin = _support_margin(cop, hull_vertices_m)
    loaded = float(_shaped(grf_z_n, "grf_z_n", ())) >= spec.min_loaded_grf_n
    admitted = in_hull and loaded and margin >= spec.min_cop_margin_m
    return CopSupportMarginResult(in_hull, bool(admitted), margin)


def audit_feedback_capacity_gate(
    u_bal: ArrayLike, u_cap: ArrayLike, qd_act: ArrayLike, dt_s: ArrayLike
) -> tuple[bool, float, float, float, float, str | None]:
    """Owner Option A capacity-normalized feedback RMS and mechanical-work gate."""
    balance = _float_array(u_bal, "u_bal")
    capacity = _float_array(u_cap, "u_cap")
    dt = float(_shaped(dt_s, "dt_s", ()))
    if capacity.ndim != 1 or float(np.min(capacity)) <= 0.0 or dt <= 0.0:
        raise BalanceNullspaceError("u_cap and dt_s must be positive")
    velocity = _shaped(qd_act, "qd_act", balance.shape)
    try:
        normalized = balance / capacity
    except ValueError as exc:
        raise BalanceNullspaceError("u_cap must broadcast against u_bal") from exc
    work = balance * velocity * dt
    rms = float(np.sqrt(np.mean(np.square(normalized))))
    positive = float(np.sum(np.maximum(work, 0.0)))
    negative = float(np.sum(np.minimum(work, 0.0)))
    admitted = rms < _RMS_LIMIT
    reason = None if admitted else "FEEDBACK_CAPACITY_RMS_EXCEEDED"
    return admitted, rms, positive, negative, float(np.sum(work)), reason


def step_counterfactual_swing_intervention(
    inputs: SwingStepInputs,
) -> CounterfactualSwingStepResult:
    """One constrained step with five separate, closing torque channels.

    Precondition: flat ``R^n`` coordinates with ``nq == nv == n``. Quaternion
    free-flyer callers must retract on their manifold first and pass tangent
    increments; ``has_floating_root`` only gates actuation authority. Bias
    ``h`` / drift ``Jdot_v`` default to zero (intervention-only step); pass
    the admitted baseline terms so a zero-intervention step reproduces it.
    """
    if not isinstance(inputs, SwingStepInputs):
        raise BalanceNullspaceError("inputs must be a SwingStepInputs")
    mass = _inertia(inputs.M)
    n = mass.shape[0]
    q, v = _shaped(inputs.q, "q", (n,)), _shaped(inputs.v, "v", (n,))
    jac = _matrix(inputs.J_c, "J_c", n)
    actuation = _matrix(inputs.B, "B")
    if actuation.shape[0] != n:
        raise BalanceNullspaceError("B must have one row per coordinate")
    n_u = actuation.shape[1]
    u_ff = _shaped(inputs.u_ff, "u_ff", (n_u,))
    u_int = _shaped(inputs.u_int, "u_int", (n_u,))
    u_bal = _shaped(inputs.u_bal, "u_bal", (n_u,))
    lower = _shaped(inputs.u_min, "u_min", (n_u,))
    upper = _shaped(inputs.u_max, "u_max", (n_u,))
    dt = float(_shaped(inputs.dt_s, "dt_s", ()))
    if float(np.min(upper - lower)) <= 0.0 or dt <= 0.0:
        raise BalanceNullspaceError("u_min < u_max and dt_s > 0 are required")
    if (
        inputs.has_floating_root
        and float(np.max(np.abs(actuation[:6, :]), initial=0.0)) != 0.0
    ):
        raise ActuatedRootViolationError("floating-base root DOFs must be unactuated")
    command = u_ff + u_int + u_bal
    realized = np.clip(command, lower, upper)
    ledger = FiveChannelTorqueLedger(u_ff, u_int, u_bal, realized - command, realized)
    bias = np.zeros(n) if inputs.h is None else _shaped(inputs.h, "h", (n,))
    drift = (
        np.zeros(jac.shape[0])
        if inputs.Jdot_v is None
        else _shaped(inputs.Jdot_v, "Jdot_v", (jac.shape[0],))
    )
    acceleration, _ = constrained_acceleration(
        mass, bias, actuation @ realized, jac, drift
    )
    return CounterfactualSwingStepResult(
        q + dt * v, v + dt * acceleration, acceleration, ledger
    )
