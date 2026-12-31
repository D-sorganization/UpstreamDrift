"""Opt-in paired RW3 wrist fit for the anthropometric v2 driver (#17845)."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from src.shared.python.anatomical_angles.full_body_v1 import side_chain
from src.shared.python.biomechanics.conventions import finite_scalar
from src.shared.python.motion_matching.full_body_v2 import separate_v2_hands
from src.shared.python.motion_matching.wrist_scapula_rom import wrist_scapula_range_rad
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

from .full_body_mjcf import export_full_body_mjcf
from .rw3_sensor_ik import Array, RW3SensorIK, _array

_PAIRS = (("L", "grip1"), ("R", "grip2"))


def _joints(side: str) -> tuple[str, str, str]:
    arm = side_chain(side)
    return arm.forearm_axial, arm.wrist_x, arm.wrist_y


def grip_model(spec: Mapping[str, Any], anchors_m: Mapping[str, object]) -> mj.MjModel:
    """Place digitized local hand and club points (compiled body frames, metres)."""
    pairs = (("LMCa", "LMCb"), ("RMCa", "RMCb"), ("grip1", "grip2"))
    keys = {name for pair in pairs for name in pair}
    if not isinstance(anchors_m, Mapping) or set(anchors_m) != keys:
        raise ValueError("Expected four hand landmarks and two club stations")
    points = {name: _array(anchors_m[name], (3,)) for name in keys}
    for a, b in pairs:
        span = np.linalg.norm(points[a] - points[b])
        if not np.isfinite(span) or span < 1e-8:
            raise ValueError(f"Degenerate span {a} to {b}")
    doc = separate_v2_hands(spec)
    xml, _ = export_full_body_mjcf(json.dumps(doc, allow_nan=False).encode())
    scene = mj.MjSpec.from_string(xml)
    # Transparent sites still contribute to auto-framing.
    original = scene.compile()
    scene.stat.center = original.stat.center
    scene.stat.extent = original.stat.extent
    scene.delete(scene.equality("native_grip"))
    for side, station in _PAIRS:
        binding = doc["grip_bushing"][side]
        mc = side + "MC"
        points[mc] = points[mc + "a"] / 2 + points[mc + "b"] / 2
        for key in (mc + "a", mc + "b", mc, station):
            body = binding["club_body" if key == station else "hand_body"]
            scene.body(body).add_site(
                name=key, pos=points[key], size=[0.002] * 3, rgba=[0] * 4
            )
        scene.add_equality(
            name=side + "Grip",
            type=mj.mjtEq.mjEQ_CONNECT,
            objtype=mj.mjtObj.mjOBJ_SITE,
            name1=mc,
            name2=station,
            solref=[0.02, 1.0],
            solimp=[0.8, 0.95, 0.01, 0.5, 2.0],
        )
        axial, *wrist = _joints(side)
        for name in (axial, *wrist):
            joint = scene.joint(name)
            joint.limited = 1
            joint.range = (
                np.deg2rad(_array(doc["coordinate_ranges_deg"][name], (2,)))
                if name == axial
                else wrist_scapula_range_rad(name)
            )
    model = scene.compile()
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    for side, _ in _PAIRS:
        ids = [model.joint(name).id for name in _joints(side)]
        if (
            model.nq != model.nv
            or not np.all(model.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE)
            or not np.isclose(abs(np.linalg.det(data.xaxis[ids])), 1)
        ):
            raise ValueError("Expected scalar model with orthogonal neutral wrist axes")
    return model


def grip_slip(model: mj.MjModel, q: Array) -> tuple[Array, Array]:
    """Stack left then right hand minus club displacement and tangent in world SI."""
    d = mj.MjData(model)
    d.qpos[:] = _array(q, (model.nq,))
    mj.mj_fwdPosition(model, d)
    if mj.mj_isSparse(model):
        raise ValueError("Expected dense v2 driver constraint Jacobian")
    ids = [model.equality(side + "Grip").id for side, _ in _PAIRS]
    rows = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & np.isin(d.efc_id, ids)
    jac = d.efc_J.reshape(-1, model.nv)[rows]
    return _array(d.efc_pos[rows], (6,)), _array(jac, (6, model.nv))


@dataclass(frozen=True)
class ROM:
    """Signed clearance to nearer limit and absolute excursion counts."""

    margin_deg: Array
    near_limit: NDArray[np.bool_]
    above_20: int
    above_30: int


def _coordinates(m: mj.MjModel) -> dict[str, int]:
    return {n: m.joint(n).id for side, _ in _PAIRS for n in _joints(side)}


def wrist_audit(model: mj.MjModel, qs: Array) -> dict[str, ROM]:
    """Audit native joint excursions without applying barbell thresholds to golf."""
    if np.ndim(qs) != 2 or not len(qs):
        raise ValueError("Expected one or more poses")
    q = _array(qs, (len(qs), model.nq))
    audit = {}
    for name, j in _coordinates(model).items():
        values = q[:, model.jnt_qposadr[j]]
        lo, hi = model.jnt_range[j]
        margin = _array(np.rad2deg(np.minimum(values - lo, hi - values)), (len(q),))
        audit[name] = ROM(
            margin,
            margin <= 2 + 1e-12,
            int(np.sum(abs(values) > np.deg2rad(20))),
            int(np.sum(abs(values) > np.deg2rad(30))),
        )
    return audit


class RW3GripIK(RW3SensorIK):
    """Refine the six distal rotations at fixed upstream and club poses."""

    def fit_wrists(
        self,
        q: Array,
        stream: RW3Trajectory,
        index: int,
        covariance: Mapping[str, Array],
        *,
        slip_sigma_m: float,
    ) -> Array:
        """Minimize the WP-3 objective plus six mechanical slip residuals."""
        sigma = finite_scalar(slip_sigma_m, "slip_sigma_m")
        if sigma <= 0:
            raise ValueError("Slip uncertainty must be positive")
        m = self._model
        joints = list(_coordinates(m).values())
        ids = m.jnt_qposadr[joints]
        cols = m.jnt_dofadr[joints]
        pose = _array(q, (m.nq,)).copy()

        def evaluate(x: Array) -> tuple[Array, Array]:
            pose[ids] = x
            sensor = self.linearize(pose, stream, index, covariance)
            gap, jac = grip_slip(m, pose)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return np.r_[sensor.residual, gap / sigma], np.vstack(
                    (sensor.jacobian, jac / sigma)
                )[:, cols]

        def residual(x: Array) -> Array:
            return evaluate(x)[0]

        def derivative(x: Array) -> Array:
            return evaluate(x)[1]

        # TRF scales its initial radius with a nonzero seed, even roundoff.
        lo, hi = m.jnt_range[joints].T
        seed = np.array(pose[ids], dtype=float, copy=True)
        if np.linalg.norm(seed) < 1e-7:
            seed.fill(0.0)
        seed = np.clip(seed, lo, hi)
        result = least_squares(
            residual,
            seed,
            jac=derivative,
            bounds=(lo, hi),
        )
        if not result.success or not np.isfinite(result.cost):
            raise RuntimeError("Wrist refinement failed")
        pose[ids] = _array(result.x, (6,))
        return pose
