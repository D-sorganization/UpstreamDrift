"""MuJoCo ``mj_inverse`` computed-torque backend (MS-16 #10366)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class InverseDynamicsAudit:
    """``mj_inverse`` versus the hard-weld plant, in spec generalized coordinates.

    Every entry is a generalized force in N (slide coordinates) or N*m (hinge
    coordinates) unless stated otherwise. Arrays are read-only.

    Attributes:
        actuated_coordinates: names indexing ``actuator_delta``.
        root_coordinates: names indexing ``root_wrench_residual``.
        actuator_delta: ``tau`` minus the ``mj_inverse`` reconstruction.
        root_wrench_residual: 6-DOF force the unactuated root would need.
        weld_acceleration_residual: ``J a + drift`` (linear m/s^2, then
            angular rad/s^2, world frame).
        native_soft_constraint_force: MuJoCo ``qfrc_constraint`` (all ``nv``),
            the soft/hard model difference already removed from the deltas.
        plant_constraint_model: constraint model behind ``tau``.
        native_constraint_model: constraint model behind ``mj_inverse``.
    """

    actuated_coordinates: tuple[str, ...]
    root_coordinates: tuple[str, ...]
    actuator_delta: Array
    root_wrench_residual: Array
    weld_acceleration_residual: Array
    native_soft_constraint_force: Array
    plant_constraint_model: str = PLANT_CONSTRAINT_MODEL
    native_constraint_model: str = NATIVE_CONSTRAINT_MODEL

    def __post_init__(self) -> None:
        expected = {
            "actuator_delta": (len(self.actuated_coordinates),),
            "root_wrench_residual": (len(self.root_coordinates),),
            "weld_acceleration_residual": (6,),
        }
        for name in (*expected, "native_soft_constraint_force"):
            values = np.array(getattr(self, name), dtype=float)
            shape = expected.get(name, (values.size,))
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
            values.flags.writeable = False
            object.__setattr__(self, name, values)

    @property
    def weld_acceleration_residual_norm(self) -> float:
        """Euclidean norm of ``weld_acceleration_residual``."""
        return float(np.linalg.norm(self.weld_acceleration_residual))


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
    acceleration_spec = np.asarray(acceleration, dtype=float)
    if (
        acceleration_spec.shape != (simulator.nv,)
        or not np.isfinite(acceleration_spec).all()
    ):
        raise ValueError("Acceleration must be finite with model size")

    mj, model, data = adapter._mj, adapter.model, adapter.data
    adapter.generalized_forces(simulator._map(q), simulator._map(v))

    qacc = np.zeros(model.nv, dtype=float)
    qacc[simulator._dof] = acceleration_spec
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


def _finite_vector(values: Array, size: int, name: str) -> Array:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be finite with shape ({size},)")
    return vector


def audit_inverse_dynamics_mj_inverse(
    simulator: FullBodySimulator,
    q: Array,
    v: Array,
    joint_acceleration: Array,
    *,
    tau: Array | None = None,
) -> InverseDynamicsAudit:
    """Audit computed torques against native ``mj_inverse``.

    The plant's hard-weld solve of the computed torques supplies the
    acceleration and weld multiplier. ``mj_inverse`` at that acceleration, less
    contact, neck-limit and weld forces, independently reconstructs the torques.

    Args:
        simulator: full-body simulator on a MuJoCo plant adapter.
        q: coordinates, shape ``(nv,)``, m or rad.
        v: rates, shape ``(nv,)``, m/s or rad/s.
        joint_acceleration: actuated or full-size target, rad/s^2 (m/s^2).
        tau: candidate torques, shape ``(nv,)`` with zero root entries, N*m.
            Defaults to what :func:`inverse_dynamics_mj_inverse` returns.

    Returns:
        Separate actuator, root and weld residuals.

    Raises:
        ValueError: on wrong dimensions, non-finite values, a nonzero root
            torque or a non-MuJoCo plant.
    """
    q = _finite_vector(q, simulator.nv, "q")
    v = _finite_vector(v, simulator.nv, "v")
    if tau is not None:
        tau = _finite_vector(tau, simulator.nv, "tau")
        if np.any(tau[simulator.root] != 0.0):
            raise ValueError("tau must be zero on the unactuated root")
    adapter = simulator.adapter
    if not hasattr(adapter, "solve_with_multipliers"):
        raise ValueError("Audit requires a MuJoCo plant adapter with a weld solve")

    reference = inverse_dynamics_mj_inverse(simulator, q, v, joint_acceleration)
    named_q, named_v, named_tau = (
        dict(zip(simulator.names, values.tolist(), strict=True))
        for values in (q, v, reference)
    )
    solved, multiplier = adapter.solve_with_multipliers(named_q, named_v, named_tau)
    acceleration = np.array([solved[name] for name in simulator.names])
    native, constraint = _invoke_mj_inverse(simulator, q, v, acceleration)

    # State is still (q, v): contact, neck and weld terms belong to it.
    _, contact, _ = adapter.generalized_forces(named_q, named_v)
    jacobian, drift = adapter.evaluate_weld_closure()
    qacc = np.zeros_like(native)
    qacc[simulator._dof] = acceleration
    applied = native + constraint - contact - jacobian.T @ multiplier
    applied -= adapter.neck_limit_torque()
    reconstructed = applied[simulator._dof]

    candidate = reference if tau is None else tau
    actuated, root = simulator.actuated, simulator.root
    return InverseDynamicsAudit(
        actuated_coordinates=tuple(simulator.names[i] for i in actuated),
        root_coordinates=tuple(simulator.names[i] for i in root),
        actuator_delta=candidate[actuated] - reconstructed[actuated],
        root_wrench_residual=reconstructed[root],
        weld_acceleration_residual=jacobian @ qacc + drift,
        native_soft_constraint_force=constraint[simulator._dof],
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
