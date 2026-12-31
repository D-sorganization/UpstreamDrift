"""Descriptive M1 reduction errors. Inverse replay checks consistency only."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import mujoco
import numpy as np

from ..physics.double_pendulum import DoublePendulumDynamics
from .projection import Array
from .reduction import BodyMap, Trajectory, extract
from .synthetic import example


@dataclass(frozen=True)
class ReductionErrors:
    """Signed M1 minus source differences, with columns shoulder then wrist."""

    torque_nm: Array
    acceleration_rad_s2: Array
    out_of_plane_m: Array
    source_model_sha256: str
    export_sha256: str


def _source_torques(
    source: Trajectory, mapping: BodyMap, joints: tuple[str, str], normal: Array
) -> Array:
    """Return source inverse efforts on the two declared positive hinge axes."""
    model = source.model()
    if len(joints) != 2 or len(set(joints)) != 2:
        raise ValueError("Specify two distinct source hinges")
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    for joint, bodies in zip(ids, (mapping.lead, mapping.club), strict=True):
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError("Expected named hinge coordinates for torques in N m")
        if model.body(model.jnt_bodyid[joint]).name not in bodies:
            raise ValueError("Expected lead shoulder followed by club hinge")
    data = mujoco.MjData(model)
    hub, _, wrist, _ = mapping.sites
    sites = [model.site(hub).id, model.site(wrist).id]
    columns = model.jnt_dofadr[ids]
    torques = np.empty((len(source.time_s), 2))
    for i, t in enumerate(source.time_s):
        data.time = t
        data.qpos[:] = source.qpos[i]
        data.qvel[:] = source.qvel[i]
        data.qacc[:] = source.qacc[i]
        mujoco.mj_inverse(model, data)
        axes = data.xaxis[ids]
        offsets = data.site_xpos[sites] - data.xanchor[ids]
        if not np.all(np.linalg.norm(np.cross(offsets, axes), axis=1) <= 1e-9):
            raise ValueError("Hinge axes must pass through the hub and wrist sites")
        if not np.all(axes @ normal > 0):
            raise ValueError("Source hinge axes must agree with the plane normal")
        torques[i] = data.qfrc_inverse[columns]
    if not np.isfinite(torques).all():
        raise ValueError("Source torques must be finite in N m")
    return torques


def measure(
    source: Trajectory, mapping: BodyMap, joints: tuple[str, str]
) -> ReductionErrors:
    """Compare at each projected state, with no refitting or accumulated drift.

    Supply shoulder and wrist hinge names in positive plane convention.
    Returns finite N × 2 torque and acceleration differences and N signed
    tip distances. Efforts are source joint torques, without a fitted map.
    """
    reduced = extract(source, mapping)
    normal = np.asarray(reduced.world_to_plane[2])
    torques = _source_torques(source, mapping, joints, normal)
    engine = DoublePendulumDynamics(reduced.parameters)
    torque_error = np.empty_like(torques)
    acceleration_error = np.empty_like(torques)
    for i, sample in enumerate(reduced.samples):
        state, hub = sample.state, sample.hub
        target = sample.acceleration_rad_s2
        required = engine.inverse_dynamics(state, target, hub=hub)
        torque_error[i] = required - torques[i]
        drift, gain = engine.control_affine(state, hub=hub)
        predicted = np.asarray(drift[2:]) + np.asarray(gain[2:]) @ torques[i]
        acceleration_error[i] = predicted - target
    if not np.isfinite(torque_error).all() or not np.isfinite(acceleration_error).all():
        raise ValueError("Non-finite reduction errors")
    return ReductionErrors(
        torque_error,
        acceleration_error,
        np.array([s.out_of_plane_m for s in reduced.samples]),
        reduced.source_model_sha256,
        sha256(reduced.to_json().encode()).hexdigest(),
    )


def _summary(values: Array) -> dict[str, object]:
    """Summarize signed samples along the time axis, retaining separate joints."""
    return {
        "rms": np.round(np.sqrt(np.mean(values**2, axis=0)), 9).tolist(),
        "max_abs": np.round(np.max(np.abs(values), axis=0), 9).tolist(),
        "signed": np.round(values, 9).tolist(),
    }


def synthetic_report() -> str:
    """Return the deterministic synthetic reduction report, without thresholds."""
    source, mapping = example()
    joints = ("shoulder", "hinge")
    errors = measure(source, mapping, joints)
    record = {
        "schema": "upstreamdrift/m1/reduction-errors/1",
        "inertia_status": "inertia unqualified",
        "source": "synthetic closed chain, inverse replay for consistency only",
        "source_model_sha256": errors.source_model_sha256,
        "export_sha256": errors.export_sha256,
        "columns": joints,
        "sample_count": len(source.time_s),
        "time_s": np.round(source.time_s, 9).tolist(),
        "torque_residual_nm": _summary(errors.torque_nm),
        "one_step_acceleration_error_rad_s2": _summary(errors.acceleration_rad_s2),
        "out_of_plane_m": _summary(errors.out_of_plane_m),
    }
    return json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"


if __name__ == "__main__":
    import sys

    sys.stdout.write(synthetic_report())
