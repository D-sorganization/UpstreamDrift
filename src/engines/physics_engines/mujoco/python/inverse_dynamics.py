"""MuJoCo ``mj_inverse`` computed-torque backend (MS-16 #10366)."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field, fields
from math import hypot
from typing import Literal

import numpy as np

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    Array,
    Controller,
    FullBodySimulator,
    _tracking_controller_from_gains,
    _tracking_gains,
)

REPLAY_STEPS = 50
REPLAY_DT_S = 0.001
DISCRETIZATION_REFINEMENT_FACTOR = 2
PLANT_CONSTRAINT_MODEL = "hard rigid weld (KKT multipliers), shared contact law"
NATIVE_CONSTRAINT_MODEL = (
    "MuJoCo soft constraints (qfrc_constraint), removed before comparison"
)


class InverseDynamicsAuditError(ValueError):
    """Invalid audit input or result."""


class InverseDynamicsInputError(InverseDynamicsAuditError):
    """Unsafe input structure."""


class InverseDynamicsTypeError(InverseDynamicsInputError, TypeError):
    """Non-numeric or boolean input."""


class InverseDynamicsNonFiniteError(InverseDynamicsInputError):
    """Non-finite or unrepresentable number."""


class InverseDynamicsShapeError(InverseDynamicsInputError):
    """Unexpected vector dimensions."""


class InverseDynamicsStateError(InverseDynamicsInputError):
    """Invalid plant state."""


MAX_DEPTH = 8


def _finite_vector(values: object, size: int | tuple[int, ...], name: str) -> Array:
    stack: list[tuple[object, int]] = [(values, 0)]
    seen_ids: set[int] = set()
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (bool, np.bool_)):
            raise InverseDynamicsTypeError(name)
        if isinstance(item, np.ndarray):
            if item.dtype.kind == "b":
                raise InverseDynamicsTypeError(name)
            if item.dtype.kind in "iuf":
                continue
        if isinstance(item, (Sequence, np.ndarray)) and not isinstance(
            item, (str, bytes)
        ):
            if depth >= MAX_DEPTH or id(item) in seen_ids:
                raise InverseDynamicsInputError(f"{name}: cyclic or too deep")
            seen_ids.add(id(item))
            children = item.flat if isinstance(item, np.ndarray) else item
            stack.extend((child, depth + 1) for child in children)
        elif not isinstance(item, (int, float, np.integer, np.floating)):
            raise InverseDynamicsTypeError(name)
    try:
        vector = np.array(values, dtype=float)
    except OverflowError as exc:
        raise InverseDynamicsNonFiniteError(name) from exc
    except (TypeError, ValueError) as exc:
        raise InverseDynamicsShapeError(name) from exc
    if vector.ndim != 1 or vector.size not in (
        (size,) if isinstance(size, int) else size
    ):
        raise InverseDynamicsShapeError(f"{name} expected size {size}")
    if not np.isfinite(vector).all():
        raise InverseDynamicsNonFiniteError(name)
    return vector


@dataclass(frozen=True, slots=True)
class InverseDynamicsAudit:
    """Spec-order force closure and realized minus requested joint acceleration.

    Root and weld vectors are linear then angular, in SI units. The composite
    weld norm is diagnostic only. Each component group is gated separately.
    """

    actuated_coordinates: tuple[str, ...]
    root_coordinates: tuple[str, ...]
    actuator_delta: Array
    root_wrench_residual: Array
    weld_acceleration_residual: Array
    native_soft_constraint_force: Array
    acceleration_delta: Array
    nv: int
    plant_constraint_model: str = PLANT_CONSTRAINT_MODEL
    native_constraint_model: str = NATIVE_CONSTRAINT_MODEL

    actuator_atol_nm: float = 1e-6
    root_force_atol_n: float = 1e-6
    root_moment_atol_nm: float = 1e-6
    weld_acc_atol: float = 2e-3
    acceleration_atol: float = 1e-6
    actuator_delta_linf: float = field(init=False)
    actuator_delta_l2: float = field(init=False)
    root_wrench_residual_linf: float = field(init=False)
    root_wrench_residual_l2: float = field(init=False)
    root_force_residual_l2: float = field(init=False)
    root_moment_residual_l2: float = field(init=False)
    weld_linear_acceleration_residual_norm: float = field(init=False)
    weld_angular_acceleration_residual_norm: float = field(init=False)
    weld_acceleration_residual_norm: float = field(init=False)

    def __post_init__(self) -> None:
        nu = len(self.actuated_coordinates)
        if (
            not isinstance(self.nv, int)
            or not nu
            or len(self.root_coordinates) != 6
            or self.nv < nu + 6
        ):
            raise InverseDynamicsShapeError("Invalid coordinate counts")
        for name, size in {
            "actuator_delta": nu,
            "acceleration_delta": nu,
            "root_wrench_residual": 6,
            "weld_acceleration_residual": 6,
            "native_soft_constraint_force": self.nv,
        }.items():
            values = _finite_vector(getattr(self, name), size, name)
            values[values == 0] = 0
            values.flags.writeable = False
            object.__setattr__(self, name, values)
        a, r, w = (
            self.actuator_delta,
            self.root_wrench_residual,
            self.weld_acceleration_residual,
        )
        for name, value in {
            "actuator_delta_linf": float(np.max(abs(a))),
            "actuator_delta_l2": hypot(*a),
            "root_wrench_residual_linf": float(np.max(abs(r))),
            "root_wrench_residual_l2": hypot(*r),
            "root_force_residual_l2": hypot(*r[:3]),
            "root_moment_residual_l2": hypot(*r[3:]),
            "weld_linear_acceleration_residual_norm": hypot(*w[:3]),
            "weld_angular_acceleration_residual_norm": hypot(*w[3:]),
            "weld_acceleration_residual_norm": hypot(*w),
        }.items():
            if not np.isfinite(value):
                raise InverseDynamicsNonFiniteError(name)
            object.__setattr__(self, name, value)
        for f in fields(self):
            if "_atol" in f.name:
                tol = float(_finite_vector([getattr(self, f.name)], 1, f.name)[0])
                if tol < 0:
                    raise InverseDynamicsInputError(f.name)
                object.__setattr__(self, f.name, tol or 0.0)

    @property
    def passed(self) -> bool:
        """Whether every gated residual group is within its tolerance."""
        return all(
            (
                self.actuator_delta_linf <= self.actuator_atol_nm,
                self.root_force_residual_l2 <= self.root_force_atol_n,
                self.root_moment_residual_l2 <= self.root_moment_atol_nm,
                self.weld_linear_acceleration_residual_norm <= self.weld_acc_atol,
                self.weld_angular_acceleration_residual_norm <= self.weld_acc_atol,
                float(np.max(abs(self.acceleration_delta))) <= self.acceleration_atol,
            )
        )

    @property
    def status(self) -> Literal["ok", "failed"]:
        """``"ok"`` when the audit passed, otherwise ``"failed"``."""
        return "ok" if self.passed else "failed"

    def to_dict(self) -> dict[str, object]:
        """Return every field as plain values, with arrays as lists."""
        result = {}
        for f in fields(self):
            value = getattr(self, f.name)
            result[f.name] = value.tolist() if isinstance(value, np.ndarray) else value
        return dict(result, passed=self.passed, status=self.status)


def _wanted_actuated_accelerations(
    simulator: FullBodySimulator, joint_acceleration: Array
) -> Array:
    target = np.asarray(joint_acceleration, dtype=float)
    if target.shape == (simulator.actuated.size,):
        return target
    if target.shape == (simulator.nv,):
        return target[simulator.actuated]
    raise ValueError("Joint acceleration must be actuated-sized or full model size")


def _invoke_mj_inverse(
    simulator: FullBodySimulator,
    q: Array,
    v: Array,
    acceleration: Array,
) -> tuple[Array, Array]:
    """Run ``mj_inverse`` on the shared contact plant at ``acceleration``.

    Returns ``(qfrc_inverse, qfrc_constraint)`` in MuJoCo DOF order.
    """
    adapter = simulator.adapter
    if not hasattr(adapter, "_mj"):
        raise ValueError("mj_inverse backend requires a MuJoCo plant adapter")
    acceleration_spec = _finite_vector(acceleration, simulator.nv, "Acceleration")
    mj, model, data = adapter._mj, adapter.model, adapter.data
    adapter.generalized_forces(simulator._map(q), simulator._map(v))

    qacc = np.zeros(model.nv, dtype=float)
    qacc[simulator.dof_indices] = acceleration_spec
    qacc_saved = data.qacc.copy()
    try:
        data.qacc[:] = qacc
        mj.mj_inverse(model, data)
        tau = data.qfrc_inverse.copy()
        constraint = data.qfrc_constraint.copy()
    finally:
        data.qacc[:] = qacc_saved
    return tau, constraint


@precondition(
    lambda simulator, q, v, joint_acceleration: joint_acceleration is not None,
    "joint_acceleration required",
)
@postcondition(
    lambda result, **_: (
        isinstance(result, np.ndarray)
        and result.ndim == 1
        and bool(np.isfinite(result).all())
    ),
    "mj_inverse torques must be finite with model size",
)
def inverse_dynamics_mj_inverse(
    simulator: FullBodySimulator,
    q: Array,
    v: Array,
    joint_acceleration: Array,
) -> Array:
    """Actuated torques via plant KKT inverse with native ``mj_inverse`` audit."""
    wanted = _wanted_actuated_accelerations(simulator, joint_acceleration)
    tau = simulator.inverse_dynamics(q, v, wanted)
    tau[simulator.root] = 0.0
    realized = simulator.acceleration(q, v, tau)
    native, _ = _invoke_mj_inverse(simulator, q, v, realized)
    if not np.isfinite(native).all():
        raise FloatingPointError("mj_inverse returned non-finite generalized forces")
    return tau


def audit_inverse_dynamics_mj_inverse(
    simulator: FullBodySimulator,
    q: Array,
    v: Array,
    joint_acceleration: Array,
    *,
    tau: Array | None = None,
) -> InverseDynamicsAudit:
    """Round-trip candidate torque in isolated MjData and check target tracking."""
    simulator = copy(simulator)
    adapter = simulator.adapter = copy(simulator.adapter)
    if not hasattr(adapter, "solve_with_multipliers") or not hasattr(adapter, "_mj"):
        raise InverseDynamicsStateError("Audit requires a MuJoCo weld solve")
    model = adapter.model
    q = _finite_vector(q, model.nq, "q")
    joints = adapter._mj.mjtJoint
    for kind, start in zip(model.jnt_type, model.jnt_qposadr, strict=True):
        if kind in (joints.mjJNT_FREE, joints.mjJNT_BALL):
            start += 3 if kind == joints.mjJNT_FREE else 0
            if abs(hypot(*q[start : start + 4]) - 1) > 1e-3:
                raise InverseDynamicsStateError("Non-unit q quaternion")
    if model.nq != simulator.nv:
        raise InverseDynamicsShapeError("Spec mapping requires scalar joints")
    v = _finite_vector(v, simulator.nv, "v")
    actuated, root = simulator.actuated, simulator.root
    target = _finite_vector(
        joint_acceleration, (simulator.nv, actuated.size), "joint_acceleration"
    )
    wanted = _wanted_actuated_accelerations(simulator, target)
    adapter.data = copy(adapter.data)
    candidate = _finite_vector(
        simulator.inverse_dynamics(q, v, wanted) if tau is None else tau,
        simulator.nv,
        "tau",
    )
    if np.any(candidate[root] != 0):
        raise InverseDynamicsStateError("tau must be zero on the unactuated root")
    named_q, named_v, named_tau = (
        dict(zip(simulator.names, values.tolist(), strict=True))
        for values in (q, v, candidate)
    )
    solved, multiplier = adapter.solve_with_multipliers(named_q, named_v, named_tau)
    acceleration = _finite_vector(
        [solved[name] for name in simulator.names], simulator.nv, "solved"
    )
    native, constraint = _invoke_mj_inverse(simulator, q, v, acceleration)

    # State is still (q, v): contact, neck and weld terms belong to it.
    _, contact, _ = adapter.generalized_forces(named_q, named_v)
    jacobian, drift = adapter.evaluate_weld_closure()
    qacc = np.zeros_like(native)
    qacc[simulator.dof_indices] = acceleration
    applied = native + constraint - contact - jacobian.T @ multiplier
    applied -= adapter.neck_limit_torque()
    reconstructed = applied[simulator.dof_indices]

    return InverseDynamicsAudit(
        nv=simulator.nv,
        acceleration_delta=acceleration[actuated] - wanted,
        actuated_coordinates=tuple(simulator.names[i] for i in actuated),
        root_coordinates=tuple(simulator.names[i] for i in root),
        actuator_delta=candidate[actuated] - reconstructed[actuated],
        root_wrench_residual=reconstructed[root],
        weld_acceleration_residual=jacobian @ qacc + drift,
        native_soft_constraint_force=constraint[simulator.dof_indices],
    )


def tracking_controller_mj_inverse(
    simulator: FullBodySimulator,
    time_ref: Sequence[float] | Array,
    q_ref: Array,
    *,
    omega_rad_s: float | Array,
    zeta: float = 1.0,
    balance: tuple[float, float] | None = None,
    root_regulation: tuple[float, float] | None = None,
    acceleration_feedforward: float = 1.0,
) -> Controller:
    """Computed-torque tracking using ``mj_inverse`` instead of the KKT path."""
    return _tracking_controller_from_gains(
        simulator,
        time_ref,
        q_ref,
        _tracking_gains(
            omega_rad_s,
            zeta,
            balance,
            root_regulation,
            inverse_fn=inverse_dynamics_mj_inverse,
        ),
        acceleration_feedforward=acceleration_feedforward,
    )
