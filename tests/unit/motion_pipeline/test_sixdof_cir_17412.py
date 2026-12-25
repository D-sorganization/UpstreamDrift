"""Unit tests for CIR RigidBody6DOFTrajectory and SO(3) projections (#17412)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from src.shared.python.motion_pipeline.contracts import Calibration
from src.shared.python.motion_pipeline.sixdof import (
    RigidBody6DOFTrajectory,
    RigidBodyPose,
    RigidBodyPoseFrame,
    SensorToSegmentCalibration,
    geodesic_angle_rad,
    require_sensor_to_segment_calibration,
)
from src.shared.python.motion_pipeline.sources.base import LoadedPayload

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
_BASE_POSE = {
    "qw": 1.0,
    "qx": 0.0,
    "qy": 0.0,
    "qz": 0.0,
    "tx": 0.0,
    "ty": 0.0,
    "tz": 0.95,
}


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av, bw, bv = a[0], a[1:], b[0], b[1:]
    return np.array([aw * bw - av @ bv, *(aw * bv + bw * av + np.cross(av, bv))])


def _qexp(w: np.ndarray, t: float) -> np.ndarray:
    n = float(np.linalg.norm(w))
    return np.array([math.cos(0.5 * n * t), *(math.sin(0.5 * n * t) * w / n)])


def _p(qw: float, qz: float, tx: float = 0.0) -> RigidBodyPose:
    return RigidBodyPose(**(_BASE_POSE | {"qw": qw, "qz": qz, "tx": tx}))


def _cal() -> dict[str, SensorToSegmentCalibration]:
    return {"pelvis": SensorToSegmentCalibration(segment="pelvis", **_BASE_POSE)}


def _traj(wz: float = 2.0, flip: bool = False) -> RigidBody6DOFTrajectory:
    dt, n = 0.01, 11
    frames = []
    for i in range(n):
        s, h = (-1.0 if flip and i >= n // 2 else 1.0), 0.5 * wz * i * dt
        p = _p(s * math.cos(h), s * math.sin(h), 0.1 * i * dt)
        frames.append(RigidBodyPoseFrame(timestamp=i * dt, poses={"pelvis": p}))
    return RigidBody6DOFTrajectory(
        id="s", fps=100.0, frames=frames, sensor_to_segment_calibration=_cal()
    )


def test_hemisphere_continuity_and_non_commuting_world_omega() -> None:
    """Flips preserve caller frames; non-commuting path pins world-frame omega."""
    traj = _traj(wz=2.5, flip=True)
    assert traj.up_axis == "+Z" and RigidBody6DOFTrajectory in LoadedPayload.__args__
    for prev, curr in zip(traj.frames, traj.frames[1:], strict=False):
        a, b = prev.poses["pelvis"], curr.poses["pelvis"]
        assert a.qw * b.qw + a.qx * b.qx + a.qy * b.qy + a.qz * b.qz >= 0.0
    w1, w2, dt = np.array([1.5, 0.0, 0.0]), np.array([0.0, 1.2, 0.8]), 0.005
    raw = []
    for i in range(21):
        q = _qmul(_qexp(w1, i * dt), _qexp(w2, i * dt))
        p = RigidBodyPose(
            **dict(zip(("qw", "qx", "qy", "qz"), map(float, q), strict=True)),
            tx=0.2 * i * dt,
            ty=-0.1 * i * dt,
            tz=0.95,
        )
        raw.append(RigidBodyPoseFrame(timestamp=i * dt, poses={"pelvis": p}))
    jt = RigidBody6DOFTrajectory(id="nc", fps=200.0, frames=raw).to_joint_trajectory()
    assert jt.metadata.get("omega_frame") == "world"
    q1 = _qexp(w1, 10 * dt)
    w2w = _qmul(_qmul(q1, np.array([0.0, *w2])), np.array([q1[0], *-q1[1:]]))[1:]
    mid = jt.frames[10]
    assert mid.qdot is not None and np.linalg.norm(mid.q[3:6]) > 0.01
    np.testing.assert_allclose(mid.qdot[:3], [0.2, -0.1, 0.0], atol=1e-4)
    np.testing.assert_allclose(mid.qdot[3:6], w1 + w2w, atol=2e-3)
    pair = [
        RigidBodyPoseFrame(timestamp=0.0, poses={"pelvis": _p(1.0, 0.0)}),
        RigidBodyPoseFrame(timestamp=0.01, poses={"pelvis": _p(-1.0, 0.0)}),
    ]
    al = RigidBody6DOFTrajectory(id="h", fps=100.0, frames=pair)
    assert al.frames[1].poses["pelvis"].qw == 1.0 and pair[1].poses["pelvis"].qw == -1.0
    with pytest.raises(ValueError, match="hemisphere"):
        RigidBody6DOFTrajectory(
            id="h2", fps=100.0, frames=pair, enforce_hemisphere=False
        )


def test_virtual_marker_triad_round_trip_and_guards() -> None:
    """Triads preserve pose, arm length, and up_axis; reject occluded/collinear."""
    traj = _traj(wz=1.7)
    markers = traj.to_marker_trajectory(triad_length_m=0.10)
    m0 = markers.frames[0].markers
    o0, x0 = m0["pelvis_O"], m0["pelvis_X"]
    assert set(m0) == {"pelvis_O", "pelvis_X", "pelvis_Y"}
    assert math.dist((o0.x, o0.y, o0.z), (x0.x, x0.y, x0.z)) == pytest.approx(0.10)
    fn = RigidBody6DOFTrajectory.from_virtual_marker_triads
    rec = fn(
        markers,
        segment_names=["pelvis"],
        fps=100.0,
        sensor_to_segment_calibration=_cal(),
    )
    for of, rf in zip(traj.frames, rec.frames, strict=True):
        o, r = of.poses["pelvis"], rf.poses["pelvis"]
        assert math.dist((o.tx, o.ty, o.tz), (r.tx, r.ty, r.tz)) <= 1e-12
        assert geodesic_angle_rad(o.as_quat_tuple(), r.as_quat_tuple()) <= 1e-12
    cal_y = Calibration(id="c", source_fps=100.0, world_up_axis="+Y")
    ym = markers.model_copy(update={"calibration": cal_y})
    assert fn(ym, segment_names=["pelvis"], fps=100.0).up_axis == "+Y"
    occ = markers.model_copy(deep=True)
    occ.frames[0].markers["pelvis_X"].occluded = True
    with pytest.raises(ValueError, match="occluded"):
        fn(occ, segment_names=["pelvis"], fps=100.0)
    col = markers.model_copy(deep=True)
    col.frames[0].markers["pelvis_Y"] = (
        col.frames[0]
        .markers["pelvis_X"]
        .model_copy(
            update={"name": "pelvis_Y", "x": col.frames[0].markers["pelvis_O"].x + 0.2}
        )
    )
    with pytest.raises(ValueError, match="collinear|degenerate"):
        fn(col, segment_names=["pelvis"], fps=100.0)


def test_sixdof_strict_validation_and_calibration_fail_closed() -> None:
    """Reject string/bool coercion, norm drift, dup times, and missing calibration."""
    for bad in (1.00011, 0.99989, 2.0):
        with pytest.raises(ValueError, match="norm"):
            _p(bad, 0.0)
    for kw in ({"tx": "1.5"}, {"tx": True}, {"qw": "1"}, {"qw": False}):
        with pytest.raises(ValidationError):
            RigidBodyPose(**(_BASE_POSE | kw))
    bf = {"timestamp": 0.0, "poses": {"pelvis": _p(1.0, 0.0)}}
    for kw in (
        {"timestamp": "0.5"},
        {"timestamp": True},
        {"frame_index": "3"},
        {"frame_index": True},
        {"analog_channels": {"a": "1.0"}},
        {"analog_channels": {"a": True}},
    ):
        with pytest.raises(ValidationError):
            RigidBodyPoseFrame(**(bf | kw))
    ip = RigidBodyPose(qw=1, qx=0, qy=0, qz=0, tx=0, ty=0, tz=0)
    gf = RigidBodyPoseFrame(timestamp=0, frame_index=0, poses={"pelvis": ip})
    for kw in (
        {"fps": "100"},
        {"fps": True},
        {"enforce_hemisphere": "no"},
        {"enforce_hemisphere": 1},
    ):
        with pytest.raises(ValidationError):
            RigidBody6DOFTrajectory(**({"id": "s", "fps": 100, "frames": [gf]} | kw))
    with pytest.raises(ValueError, match="monotonic|increasing"):
        RigidBody6DOFTrajectory(id="d", fps=100.0, frames=[gf, gf.model_copy()])
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_sensor_to_segment_calibration(
            RigidBody6DOFTrajectory(id="u", fps=100.0, frames=[gf])
        )
    assert require_sensor_to_segment_calibration(_traj()) == _cal()
