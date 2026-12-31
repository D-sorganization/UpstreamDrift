"""Project prescribed MuJoCo motion into a single inertial swing plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.swing_plane_analysis import fit_plane

from ..physics.double_pendulum import DoublePendulumState, PlanarHub

Array: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class Sample:
    """Prescribed hub, relative joint motion and signed tip distance."""

    time_s: float
    hub: PlanarHub
    state: DoublePendulumState
    acceleration_rad_s2: tuple[float, float]
    out_of_plane_m: float


def _site_motion(
    model: mujoco.MjModel,
    qpos: Array,
    qvel: Array,
    qacc: Array,
    sites: tuple[str, str, str, str],
) -> Array:
    """Return world XYZ by site, derivative order (0, 1, 2) and time."""
    if len(sites) != 4 or len(set(sites)) != 4:
        raise ValueError("Expected four distinct site names")
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in sites]
    if -1 in ids:
        raise ValueError(f"Unknown site {sites[ids.index(-1)]!r}")
    data = mujoco.MjData(model)
    motion = np.empty((4, 3, len(qpos), 3))
    jac = np.empty((3, model.nv))
    jac_dot = np.empty_like(jac)
    for i, (q, v, a) in enumerate(zip(qpos, qvel, qacc, strict=True)):
        data.qpos[:] = q
        data.qvel[:] = v
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_comVel(model, data)
        for j, sid in enumerate(ids):
            point = data.site_xpos[sid]
            mujoco.mj_jacSite(model, data, jac, None, sid)
            mujoco.mj_jacDot(model, data, jac_dot, None, point, model.site_bodyid[sid])
            motion[j, 0, i] = point
            motion[j, 1, i] = jac @ v
            motion[j, 2, i] = jac @ a + jac_dot @ v
    if not np.isfinite(motion).all():
        raise ValueError("Non-finite site kinematics")
    return motion


def _plane(tip: Array, gravity: Array) -> tuple[Array, Array]:
    """Choose a right-handed frame with projected gravity pointing down."""
    centroid, normal = fit_plane(tip)
    # A unique least-squares normal requires a simple smallest singular value.
    s = np.linalg.svd(tip - centroid, compute_uv=False)
    if s[1] - s[2] <= 1e-12 * max(1.0, s[0]):
        raise ValueError("Tip path does not define a unique swing plane")
    if normal[np.argmax(np.abs(normal))] > 0:
        normal = -normal
    right = np.cross(normal, gravity)
    magnitude = np.linalg.norm(right)
    if magnitude <= 1e-12 * np.linalg.norm(gravity):
        raise ValueError("Gravity does not define down in the swing plane")
    right /= magnitude
    return centroid, np.stack((right, np.cross(normal, right), normal))


def _angle(segment: Array) -> Array:
    """Differentiate atan2(x, -y) allowing projected length to vary."""
    (x, y), (vx, vy), (ax, ay) = segment[:, :, :2].transpose(0, 2, 1)
    r2 = x * x + y * y
    if np.any(r2 <= 1e-24):
        raise ValueError("Projected hub marker or link has zero length")
    omega = (x * vy - y * vx) / r2
    alpha = (x * ay - y * ax - 2 * omega * (x * vx + y * vy)) / r2
    return np.stack((np.arctan2(x, -y), omega, alpha))


def project(
    model: mujoco.MjModel,
    time_s: Array,
    qpos: Array,
    qvel: Array,
    qacc: Array,
    sites: tuple[str, str, str, str],
) -> tuple[Array, Array, tuple[Sample, ...], float]:
    """Project validated states using hub, hub-down, wrist and tip sites.

    Return the tip centroid, world-to-plane rows (right, up, normal), one
    sample per time and RMS tip deviation in metres. Each joint must move
    less than half a turn per sample for unambiguous angle unwrapping.
    """
    if len(time_s) < 3 or len(time_s) != len(qpos):
        raise ValueError("Plane projection requires at least three timed states")
    motion = _site_motion(model, qpos, qvel, qacc, sites)
    centroid, axes = _plane(motion[3, 0], model.opt.gravity)
    motion[:, 0] -= centroid
    hub, down, wrist, tip = motion @ axes.T
    beta, arm, club = _angle(down - hub), _angle(wrist - hub), _angle(tip - wrist)
    angles = np.stack((beta, arm - beta, club - arm))
    # Choose the initial principal branch *after* forming relative angles.
    angles[:, 0] = np.unwrap((angles[:, 0] + np.pi) % (2 * np.pi) - np.pi)
    distance = tip[0, :, 2]
    rms = float(np.sqrt(np.mean(distance**2)))
    if not np.isfinite(angles).all() or not np.isfinite(rms):
        raise ValueError("Non-finite projected motion")
    samples = []
    for i, t in enumerate(time_s):
        position, velocity, acceleration = hub[:, i, :2].tolist()
        (b, db, ddb), (q1, dq1, ddq1), (q2, dq2, ddq2) = angles[:, :, i].tolist()
        base = PlanarHub(
            position_m=tuple(position),
            velocity_m_s=tuple(velocity),
            acceleration_m_s2=tuple(acceleration),
            angle_rad=b,
            omega_rad_s=db,
            alpha_rad_s2=ddb,
        )
        state = DoublePendulumState(q1, q2, dq1, dq2)
        samples.append(Sample(float(t), base, state, (ddq1, ddq2), float(distance[i])))
    return centroid, axes, tuple(samples), rms
