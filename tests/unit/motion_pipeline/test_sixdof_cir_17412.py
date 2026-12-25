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


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av, bw, bv = a[0], a[1:], b[0], b[1:]
    return np.array([aw * bw - np.dot(av, bv), *(aw * bv + bw * av + np.cross(av, bv))])


def _qexp(w: np.ndarray, t: float) -> np.ndarray:
    n = float(np.linalg.norm(w))
    return (
        np.array([1.0, 0.0, 0.0, 0.0])
        if n == 0.0
        else np.array([math.cos(0.5 * n * t), *(math.sin(0.5 * n * t) * w / n)])
    )


def _pose(qw: float, qz: float, tx: float = 0.0, tz: float = 0.95) -> RigidBodyPose:
    return RigidBodyPose(qw=qw, qx=0.0, qy=0.0, qz=qz, tx=tx, ty=0.0, tz=tz)


def _make_traj(
    *, omega_z: float = 2.0, n: int = 11, dt: float = 0.01,
    flip_mid: bool = False, with_cal: bool = True,
) -> RigidBody6DOFTrajectory:
    frames = [
        RigidBodyPoseFrame(
            timestamp=i * dt, frame_index=i,
            poses={"pelvis": _pose((-1.0 if (flip_mid and i >= n // 2) else 1.0) * math.cos(0.5 * omega_z * i * dt), (-1.0 if (flip_mid and i >= n // 2) else 1.0) * math.sin(0.5 * omega_z * i * dt), 0.1 * i * dt)},
            analog_channels={"club_speed_mps": 40.0 + i},
        )
        for i in range(n)
    ]
    cal = {"pelvis": SensorToSegmentCalibration(segment="pelvis", qw=1.0, qx=0.0, qy=0.0, qz=0.0, tx=0.0, ty=0.0, tz=0.0, method="static_trial")} if with_cal else None
    return RigidBody6DOFTrajectory(id="synth_6dof", fps=1.0 / dt, frames=frames, sensor_to_segment_calibration=cal)


def test_hemisphere_continuity_and_non_commuting_world_omega() -> None:
    """Flips do not mutate caller frames; non-commuting path pins world-frame omega."""
    traj = _make_traj(omega_z=2.5, n=21, dt=0.005, flip_mid=True)
    assert traj.up_axis == "+Z" and RigidBody6DOFTrajectory in LoadedPayload.__args__
    for prev, curr in zip(traj.frames, traj.frames[1:], strict=False):
        p, c = prev.poses["pelvis"], curr.poses["pelvis"]
        assert p.qw * c.qw + p.qx * c.qx + p.qy * c.qy + p.qz * c.qz >= 0.0
    w1, w2, dt = np.array([1.5, 0.0, 0.0]), np.array([0.0, 1.2, 0.8]), 0.005
    raw = [RigidBodyPoseFrame(timestamp=i * dt, frame_index=i, poses={"pelvis": RigidBodyPose(qw=float(q[0]), qx=float(q[1]), qy=float(q[2]), qz=float(q[3]), tx=0.2 * i * dt, ty=-0.1 * i * dt, tz=0.95)}) for i in range(21) for q in [_qmul(_qexp(w1, i * dt), _qexp(w2, i * dt))]]
    jtraj = RigidBody6DOFTrajectory(id="nc", fps=1.0 / dt, frames=raw).to_joint_trajectory()
    assert jtraj.metadata.get("omega_frame") == "world"
    t_mid = 10 * dt
    q1 = _qexp(w1, t_mid)
    w2_world = _qmul(_qmul(q1, np.array([0.0, *w2])), np.array([q1[0], -q1[1], -q1[2], -q1[3]]))[1:]
    mid = jtraj.frames[10]
    assert mid.qdot is not None and np.linalg.norm(mid.q[3:6]) > 0.01
    np.testing.assert_allclose(mid.qdot[0:3], [0.2, -0.1, 0.0], atol=1e-4)
    np.testing.assert_allclose(mid.qdot[3:6], w1 + w2_world, atol=2e-3)
    pair = [RigidBodyPoseFrame(timestamp=0.0, poses={"pelvis": _pose(1.0, 0.0)}), RigidBodyPoseFrame(timestamp=0.01, poses={"pelvis": _pose(-1.0, 0.0)})]
    aligned = RigidBody6DOFTrajectory(id="h", fps=100.0, frames=pair, enforce_hemisphere=True)
    assert aligned.frames[1].poses["pelvis"].qw == 1.0 and pair[1].poses["pelvis"].qw == -1.0
    with pytest.raises(ValueError, match="hemisphere"):
        RigidBody6DOFTrajectory(id="h2", fps=100.0, frames=pair, enforce_hemisphere=False)


def test_virtual_marker_triad_round_trip_and_guards() -> None:
    """Triads preserve pose, arm length, and up_axis; reject occluded or collinear markers."""
    traj = _make_traj(omega_z=1.7, n=9, dt=0.01)
    markers = traj.to_marker_trajectory(triad_length_m=0.10)
    m0 = markers.frames[0].markers
    assert set(m0) == {"pelvis_O", "pelvis_X", "pelvis_Y"}
    assert math.dist((m0["pelvis_O"].x, m0["pelvis_O"].y, m0["pelvis_O"].z), (m0["pelvis_X"].x, m0["pelvis_X"].y, m0["pelvis_X"].z)) == pytest.approx(0.10, abs=1e-12)
    rec = RigidBody6DOFTrajectory.from_virtual_marker_triads(markers, segment_names=["pelvis"], fps=traj.fps, sensor_to_segment_calibration=traj.sensor_to_segment_calibration)
    for of, rf in zip(traj.frames, rec.frames, strict=True):
        o, r = of.poses["pelvis"], rf.poses["pelvis"]
        assert math.dist((o.tx, o.ty, o.tz), (r.tx, r.ty, r.tz)) <= 1e-12
        assert geodesic_angle_rad(o.as_quat_tuple(), r.as_quat_tuple()) <= 1e-12
    y_markers = markers.model_copy(update={"calibration": Calibration(id="c", source_fps=100.0, world_up_axis="+Y")})
    assert RigidBody6DOFTrajectory.from_virtual_marker_triads(y_markers, segment_names=["pelvis"], fps=100.0).up_axis == "+Y"
    occ = markers.model_copy(deep=True)
    occ.frames[0].markers["pelvis_X"].occluded = True
    with pytest.raises(ValueError, match="occluded"):
        RigidBody6DOFTrajectory.from_virtual_marker_triads(occ, segment_names=["pelvis"], fps=100.0)
    col = markers.model_copy(deep=True)
    col.frames[0].markers["pelvis_Y"] = col.frames[0].markers["pelvis_X"].model_copy(update={"name": "pelvis_Y", "x": col.frames[0].markers["pelvis_O"].x + 0.2})
    with pytest.raises(ValueError, match="collinear|degenerate"):
        RigidBody6DOFTrajectory.from_virtual_marker_triads(col, segment_names=["pelvis"], fps=100.0)


def test_sixdof_strict_validation_and_calibration_fail_closed() -> None:
    """Reject string/bool coercion, norm drift, duplicate times, and missing calibration."""
    for bad in (1.00011, 0.99989, 2.0):
        with pytest.raises(ValueError, match="norm"):
            _pose(bad, 0.0)
    for kw in ({"tx": "1.5"}, {"tx": True}, {"qw": "1"}, {"qw": False}):
        with pytest.raises(ValidationError):
            RigidBodyPose(**({"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx": 0.0, "ty": 0.0, "tz": 0.0} | kw))
    base_f = {"timestamp": 0.0, "poses": {"pelvis": _pose(1.0, 0.0)}}
    for kw in ({"timestamp": "0.5"}, {"timestamp": True}, {"frame_index": "3"}, {"frame_index": True}, {"analog_channels": {"a": "1.0"}}, {"analog_channels": {"a": True}}):
        with pytest.raises(ValidationError):
            RigidBodyPoseFrame(**(base_f | kw))
    good_f = RigidBodyPoseFrame(timestamp=0, frame_index=0, poses={"pelvis": RigidBodyPose(qw=1, qx=0, qy=0, qz=0, tx=0, ty=0, tz=0)})
    for kw in ({"fps": "100"}, {"fps": True}, {"enforce_hemisphere": "no"}, {"enforce_hemisphere": 1}):
        with pytest.raises(ValidationError):
            RigidBody6DOFTrajectory(**({"id": "s", "fps": 100, "frames": [good_f]} | kw))
    with pytest.raises(ValueError, match="monotonic|increasing"):
        RigidBody6DOFTrajectory(id="dup", fps=100.0, frames=[good_f, good_f.model_copy()])
    with pytest.raises(ValueError, match="monotonic|increasing"):
        RigidBody6DOFTrajectory(id="rev", fps=100.0, frames=[good_f.model_copy(update={"timestamp": 0.02}), good_f.model_copy(update={"timestamp": 0.01})])
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_sensor_to_segment_calibration(_make_traj(with_cal=False))
    good = _make_traj(with_cal=True)
    assert require_sensor_to_segment_calibration(good) == good.sensor_to_segment_calibration
