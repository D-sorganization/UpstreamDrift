"""Red-first unit tests for CIR RigidBody6DOFTrajectory and ConversionProvenanceReport (#17412)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.motion_pipeline.contracts import RigidBody6DOFTrajectory
from src.shared.python.motion_pipeline.provenance import (
    ConversionProvenanceReport,
    validate_conversion_provenance,
)
from src.shared.python.motion_pipeline.sixdof import (
    RigidBodyPose,
    RigidBodyPoseFrame,
    SensorToSegmentCalibration,
    geodesic_angle_rad,
    require_sensor_to_segment_calibration,
)
from src.shared.python.motion_pipeline.sources.base import LoadedPayload

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _z_quat(angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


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
        qw, qx, qy, qz = _z_quat(omega_z * t_s)
        if flip_mid and idx >= num_frames // 2:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        frames.append(
            RigidBodyPoseFrame(
                timestamp=t_s,
                frame_index=idx,
                poses={
                    "pelvis": RigidBodyPose(
                        qw=qw,
                        qx=qx,
                        qy=qy,
                        qz=qz,
                        tx=0.1 * t_s,
                        ty=-0.05 * t_s,
                        tz=0.95,
                    )
                },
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
        id="synth_6dof",
        fps=1.0 / dt,
        frames=frames,
        sensor_to_segment_calibration=cal,
    )


def test_hemisphere_continuity_and_so3_angular_velocity() -> None:
    """Antipodal flips are hemisphere-continuous and omega = 2 * q_dot * q* recovers rate."""
    traj = _make_traj(omega_z=2.5, num_frames=21, dt=0.005, flip_mid=True)
    assert isinstance(traj, RigidBody6DOFTrajectory)
    assert traj.up_axis == "+Z"
    assert RigidBody6DOFTrajectory in LoadedPayload.__args__

    # Adjacent quaternions satisfy q_t . q_{t-1} >= 0 after normalization.
    for prev, curr in zip(traj.frames, traj.frames[1:], strict=False):
        p = prev.poses["pelvis"]
        c = curr.poses["pelvis"]
        dot = p.qw * c.qw + p.qx * c.qx + p.qy * c.qy + p.qz * c.qz
        assert dot >= 0.0

    joint_traj = traj.to_joint_trajectory()
    assert joint_traj.num_frames == traj.num_frames
    # Check interior frame angular velocity (omega_z = 2.5 rad/s, indices 3..5 = wx, wy, wz).
    mid = joint_traj.frames[10]
    assert mid.qdot is not None
    assert mid.qdot[3] == pytest.approx(0.0, abs=1e-3)
    assert mid.qdot[4] == pytest.approx(0.0, abs=1e-3)
    assert mid.qdot[5] == pytest.approx(2.5, abs=5e-3)


def test_virtual_marker_triad_round_trip() -> None:
    """100 mm virtual marker triads (SEG_O, SEG_X, SEG_Y) round-trip SE(3) poses exactly."""
    traj = _make_traj(omega_z=1.7, num_frames=9, dt=0.01)
    markers = traj.to_marker_trajectory(triad_length_m=0.10)
    assert set(markers.frames[0].markers) == {"pelvis_O", "pelvis_X", "pelvis_Y"}

    recovered = RigidBody6DOFTrajectory.from_virtual_marker_triads(
        markers,
        segment_names=["pelvis"],
        fps=traj.fps,
        sensor_to_segment_calibration=traj.sensor_to_segment_calibration,
    )
    for orig_f, rec_f in zip(traj.frames, recovered.frames, strict=True):
        o, r = orig_f.poses["pelvis"], rec_f.poses["pelvis"]
        trans_err = math.dist((o.tx, o.ty, o.tz), (r.tx, r.ty, r.tz))
        ang_err = geodesic_angle_rad((o.qw, o.qx, o.qy, o.qz), (r.qw, r.qx, r.qy, r.qz))
        assert trans_err <= 1e-12
        assert ang_err <= 1e-12


def test_sixdof_dbc_and_calibration_fail_closed() -> None:
    """Invalid quaternion norms, non-monotonic times, and missing calibration fail closed."""
    with pytest.raises(ValueError, match="norm"):
        RigidBodyPose(qw=2.0, qx=0.0, qy=0.0, qz=0.0, tx=0.0, ty=0.0, tz=0.0)

    f0 = RigidBodyPoseFrame(
        timestamp=0.02,
        poses={
            "pelvis": RigidBodyPose(
                qw=1.0, qx=0.0, qy=0.0, qz=0.0, tx=0.0, ty=0.0, tz=1.0
            )
        },
    )
    f1 = f0.model_copy(update={"timestamp": 0.01})
    with pytest.raises(ValueError, match="monotonic|increasing"):
        RigidBody6DOFTrajectory(id="bad", fps=100.0, frames=[f0, f1])

    with pytest.raises(ValueError, match="hemisphere"):
        RigidBody6DOFTrajectory(
            id="bad_hemi",
            fps=100.0,
            enforce_hemisphere=False,
            frames=[
                f0.model_copy(update={"timestamp": 0.0}),
                RigidBodyPoseFrame(
                    timestamp=0.01,
                    poses={
                        "pelvis": RigidBodyPose(
                            qw=-1.0, qx=0.0, qy=0.0, qz=0.0, tx=0.0, ty=0.0, tz=1.0
                        )
                    },
                ),
            ],
        )

    no_cal = _make_traj(with_cal=False)
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        require_sensor_to_segment_calibration(no_cal)
    assert require_sensor_to_segment_calibration(_make_traj(with_cal=True)) == {
        "pelvis": _make_traj(with_cal=True).sensor_to_segment_calibration["pelvis"]  # type: ignore[index]
    }


def test_conversion_provenance_report_validation() -> None:
    """ConversionProvenanceReport validates strictly and rejects forged lossy metadata."""
    report = ConversionProvenanceReport(
        source_format="rw3",
        target_format="c3d",
        input_sha256="a" * 64,
        output_sha256="b" * 64,
        allow_lossy=False,
        has_sensor_to_segment_calibration=True,
        max_translation_error_m=1e-7,
        max_rotation_error_rad=1e-6,
    )
    validated = validate_conversion_provenance(report.model_dump())
    assert validated.schema_version == "1.0"
    assert np.isfinite(validated.max_rotation_error_rad or 0.0)

    with pytest.raises(ValueError, match="lossy|allow_lossy"):
        ConversionProvenanceReport(
            source_format="rw3",
            target_format="bvh",
            input_sha256="a" * 64,
            output_sha256="b" * 64,
            allow_lossy=False,
            dropped_channels=["analog_club_speed"],
            has_sensor_to_segment_calibration=False,
        )
