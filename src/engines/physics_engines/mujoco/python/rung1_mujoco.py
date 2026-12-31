"""WP4 rung 1: diagnostic joint-only inverse-dynamics feedforward on ``mj_step``.

The reference is turned into torques with MuJoCo's discrete ``mj_inverse`` and
replayed open loop with semi-implicit Euler. Root coordinates receive no force.
Equality and contact constraints are stock (compliant) MuJoCo, so the outcome is
a diagnostic measurement, not physical acceptance evidence (#17956).

Measurements, maxima taken over all steps:

* Energy drift (J): ``|E_k - E_0 - sum F . dq|`` with ``E`` MuJoCo's potential
  plus kinetic energy and ``F`` the applied, actuator, constraint, damper and
  fluid generalized forces.
* Contact residual (N): difference between the summed contact normal force of
  the replay and of the inverse solve at the same reference frame.
* Root assist: largest external force on a root DOF or body (N or Nm).
"""

from __future__ import annotations

import copy
import time
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from .escalation_ladder import LadderValidationError, RungOutcome, torque_metrics

Array = NDArray[np.float64]


def _real_array(value: object, ndim: int, name: str) -> Array:
    """Copy *value* into float64, refusing non-real, non-finite or misshaped data."""
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != ndim
        or value.dtype.kind not in "fiu"
        or not np.isfinite(value).all()
    ):
        raise LadderValidationError(f"{name} must be a finite real {ndim}-D array")
    return np.array(value, dtype=np.float64)


def _actuated_dofs(model: Any, root_dofs: object) -> tuple[list[int], list[int]]:
    """Validate the root DOF set and return ``(root, actuated)`` indices."""
    if not isinstance(root_dofs, tuple) or not all(
        type(dof) is int and 0 <= dof < model.nv for dof in root_dofs
    ):
        raise LadderValidationError("root_dofs must be a tuple of DOF indices")
    if len(set(root_dofs)) != len(root_dofs) or len(root_dofs) >= model.nv:
        raise LadderValidationError("root_dofs must be unique and leave a joint")
    return list(root_dofs), [d for d in range(model.nv) if d not in root_dofs]


def _private_plant(model: object, timestamps_s: object, q_ref: object) -> Any:
    """Return ``(model copy, q)`` configured for exact discrete inverse dynamics."""
    scalar = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    if not isinstance(model, mujoco.MjModel) or any(
        kind not in scalar for kind in model.jnt_type
    ):
        raise LadderValidationError("expected an MjModel with hinge/slide joints only")
    times = _real_array(timestamps_s, 1, "timestamps_s")
    q = _real_array(q_ref, 2, "q_ref")
    if times.size < 3 or q.shape != (times.size, model.nv):
        raise LadderValidationError("q_ref must be (frames >= 3, nv)")
    steps = np.diff(times)
    if not (steps > 0).all() or not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
        raise LadderValidationError("timestamps_s must increase uniformly")
    plant = copy.copy(model)
    plant.opt.timestep = float(steps.mean())
    plant.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    plant.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE) | int(
        mujoco.mjtEnableBit.mjENBL_ENERGY
    )
    return plant, q


def _normal_force(model: Any, data: Any) -> float:
    """Total contact normal force (N) of the last constraint solve."""
    total, wrench = 0.0, np.zeros(6)
    for index in range(data.ncon):
        mujoco.mj_contactForce(model, data, index, wrench)
        total += abs(float(wrench[0]))
    return total


def _inverse_feedforward(model: Any, q: Array) -> tuple[Array, Array, Array]:
    """Return generalized torques, reference normal forces and initial velocity."""
    dt = model.opt.timestep
    previous = 3 * q[0] - 3 * q[1] + q[2]  # quadratic extrapolation to t = -dt
    padded = np.vstack([previous, q])
    velocity = np.diff(padded, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    data = mujoco.MjData(model)
    tau = np.empty_like(acceleration)
    normal = np.empty(len(acceleration))
    for k in range(len(acceleration)):
        data.qpos[:], data.qvel[:] = q[k], velocity[k]
        data.qacc[:] = acceleration[k]
        mujoco.mj_inverse(model, data)
        tau[k] = data.qfrc_inverse
        normal[k] = _normal_force(model, data)
    return tau, normal, velocity[0]


def _energy(model: Any, probe: Any, data: Any) -> float:
    probe.qpos[:], probe.qvel[:] = data.qpos, data.qvel
    mujoco.mj_forward(model, probe)
    return float(np.sum(probe.energy))


def run_rung1_id_ff(
    model: Any,
    *,
    timestamps_s: Array,
    q_ref: Array,
    root_dofs: tuple[int, ...],
) -> RungOutcome:
    """Replay inverse-dynamics joint torques open loop and measure the result.

    Every call starts from a fresh ``MjData``; *model* and the arrays are not
    mutated. ``q_ref`` columns are in MuJoCo DOF order. ``tracking_rms_rad``
    covers actuated hinges and root hinges; slides (metres) are excluded.

    Raises:
        LadderValidationError: invalid input, hidden actuator force on an
            actuated joint, or a replay that diverges.
    """
    started = time.process_time()
    plant, q = _private_plant(model, timestamps_s, q_ref)
    root, actuated = _actuated_dofs(plant, root_dofs)
    hinge = plant.jnt_type == mujoco.mjtJoint.mjJNT_HINGE
    angles = plant.jnt_dofadr[hinge]
    if not angles.size:
        raise LadderValidationError("tracking error needs at least one hinge")
    tau_id, normal_ref, v0 = _inverse_feedforward(plant, q)

    data, probe = mujoco.MjData(plant), mujoco.MjData(plant)
    data.qpos[:], data.qvel[:] = q[0], v0
    initial_energy = _energy(plant, probe, data)
    work = drift = assist = contact = 0.0
    errors = np.empty((len(q) - 1, angles.size))
    for k in range(len(q) - 1):
        before = data.qpos.copy()
        data.qfrc_applied[actuated] = tau_id[k, actuated]
        mujoco.mj_step(plant, data)
        if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
            raise LadderValidationError(f"replay diverged at frame {k}")
        if np.any(data.qfrc_actuator[actuated]):
            raise LadderValidationError("unaccounted actuator force on a joint")
        external = data.qfrc_applied[root] + data.qfrc_actuator[root]
        assist = max(
            assist,
            float(np.abs(external).max(initial=0.0)),
            float(np.abs(data.xfrc_applied).max()),
        )
        forces = (
            data.qfrc_applied
            + data.qfrc_actuator
            + data.qfrc_constraint
            + data.qfrc_damper
            + data.qfrc_fluid
        )
        work += float(forces @ (data.qpos - before))
        drift = max(drift, abs(_energy(plant, probe, data) - initial_energy - work))
        contact = max(contact, abs(_normal_force(plant, data) - normal_ref[k]))
        errors[k] = data.qpos[angles] - q[k + 1, angles]

    tau_ff = tau_id[:-1, actuated]
    ff_rms, fb_rms = torque_metrics(tau_ff, np.zeros_like(tau_ff))
    return RungOutcome(
        rung_id="rung1_id_ff",
        tracking_rms_rad=float(np.sqrt(np.mean(np.square(errors)))),
        energy_drift_j=drift,
        contact_residual_n=float(contact),
        root_assist_n=assist,
        elapsed_cpu_s=time.process_time() - started,
        tau_ff_rms_nm=ff_rms,
        tau_fb_rms_nm=fb_rms,
    )
