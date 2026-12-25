"""Unit tests for CIR RigidBody6DOFTrajectory and SO(3) projections (#17412)."""

from __future__ import annotations

import math

import pytest

from src.shared.python.motion_pipeline.contracts import RigidBody6DOFTrajectory
from src.shared.python.motion_pipeline.sixdof import (
    RigidBodyPose,
    RigidBodyPoseFrame,
    SensorToSegmentCalibration,
    geodesic_angle_rad,
    require_sensor_to_segment_calibration,
)
from src.shared.python.motion_pipeline.sources.base import LoadedPayload

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _pose(
    qw: float, qz: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.95
) -> RigidBodyPose:
    return RigidBodyPose(qw=qw, qx=0.0, qy=0.0, qz=qz, tx=tx, ty=ty, tz=tz)


def _make_traj(
    *,
    omega_z: float = 2.0,
    num_frames: int = 11,
    dt: float = 0.01,
    flip_mid: bool = False,
    with_cal: bool = True,
) -> RigidBody6DOFTrajectory:
    frames: list[RigidBodyPoseFrame] = []
    for idx in range(num_frames):
        t_s = idx * dt
        s = -1.0 if (flip_mid and idx >= num_frames // 2) else 1.0
        half = 0.5 * omega_z * t_s
        p = _pose(s * math.cos(half), s * math.sin(half), 0.1 * t_s, -0.05 * t_s)
        frames.append(
            RigidBodyPoseFrame(
                timestamp=t_s,
                frame_index=idx,
                poses={"pelvis": p},
                analog_channels={"club_speed_mps": 40.0 + idx},
            )
        )
    cal = (
        {
            "pelvis": SensorToSegmentCalibration(
                segment="pelvis",
                qw=1.0,
                qx=0.0,
                qy=0.0,
                qz=0.0,
                tx=0.0,
                ty=0.0,
                tz=0.0,
                method="static_trial",
            )
        }
        if with_cal
        else None
    )
    return RigidBody6DOFTrajectory(
        id="synth_6dof", fps=1.0 / dt, frames=frames, sensor_to_segment_calibration=cal
    )


def test_hemisphere_continuity_and_so3_angular_velocity() -> None:
    """Antipodal flips are hemisphere-continuous and omega = 2 * q_dot * q* recovers rate."""
    traj = _make_traj(omega_z=2.5, num_frames=21, dt=0.005, flip_mid=True)
    assert isinstance(traj, RigidBody6DOFTrajectory) and traj.up_axis == "+Z"
    assert RigidBody6DOFTrajectory in LoadedPayload.__args__
    for prev, curr in zip(traj.frames, traj.frames[1:], strict=False):
        p, c = prev.poses["pelvis"], curr.poses["pelvis"]
        assert p.qw * c.qw + p.qx * c.qx + p.qy * c.qy + p.qz * c.qz >= 0.0
    jtraj = traj.to_joint_trajectory()
    assert jtraj.num_frames == traj.num_frames
    mid = jtraj.frames[10]
    assert mid.qdot is not None
    assert mid.qdot[3] == pytest.approx(0.0, abs=1e-3)
    assert mid.qdot[4] == pytest.approx(0.0, abs=1e-3)
    assert mid.qdot[5] == pytest.approx(2.5, abs=5e-3)


def test_virtual_marker_triad_round_trip() -> None:
    """100 mm virtual marker triads (SEG_O, SEG_X, SEG_Y) round-trip SE(3) poses exactly."""
    traj = _make_traj(omega_z=1.7, num_frames=9, dt=0.01)
    markers = traj.to_marker_trajectory(triad_length_m=0.10)
    assert set(markers.frames[0].markers) == {"pelvis_O", "pelvis_X", "pelvis_Y"}
    rec = RigidBody6DOFTrajectory.from_virtual_marker_triads(
        markers,
        segment_names=["pelvis"],
        fps=traj.fps,
        sensor_to_segment_calibration=traj.sensor_to_segment_calibration,
    )
    for orig_f, rec_f in zip(traj.frames, rec.frames, strict=True):
        o, r = orig_f.poses["pelvis"], rec_f.poses["pelvis"]
        assert math.dist((o.tx, o.ty, o.tz), (r.tx, r.ty, r.tz)) <= 1e-12
        assert geodesic_angle_rad(o.as_quat_tuple(), r.as_quat_tuple()) <= 1e-12


def test_sixdof_dbc_and_calibration_fail_closed() -> None:
    """Invalid quaternion norms, non-monotonic times, and missing calibration fail closed."""
    with pytest.raises(ValueError, match="norm"):
        _pose(2.0, 0.0)
    f0 = RigidBodyPoseFrame(timestamp=0.02, poses={"pelvis": _pose(1.0, 0.0, tz=1.0)})
    with pytest.raises(ValueError, match="monotonic|increasing"):
        RigidBody6DOFTrajectory(
            id="bad", fps=100.0, frames=[f0, f0.model_copy(update={"timestamp": 0.01})]
        )
    with pytest.raises(ValueError, match="hemisphere"):
        RigidBody6DOFTrajectory(
            id="bad_hemi",
            fps=100.0,
            enforce_hemisphere=False,
            frames=[
                f0.model_copy(update={"timestamp": 0.0}),
                RigidBodyPoseFrame(
                    timestamp=0.01, poses={"pelvis": _pose(-1.0, 0.0, tz=1.0)}
                ),
            ],
        )
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_sensor_to_segment_calibration(_make_traj(with_cal=False))
    good = _make_traj(with_cal=True)
    assert (
        require_sensor_to_segment_calibration(good)
        == good.sensor_to_segment_calibration
    )
