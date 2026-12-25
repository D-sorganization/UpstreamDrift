"""6DOF rigid-body trajectory CIR contracts and SO(3) projections (#17412)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    JointDef,
    JointStateFrame,
    JointTrajectory,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    SkeletonRig,
    StrictPhysicalModel,
    UpAxis,
)
from src.shared.python.pose_interchange.se3 import (
    matrix_to_quat,
    quat_log,
    quat_to_matrix,
)

QUAT_NORM_TOL = 1e-4


def geodesic_angle_rad(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> float:
    """Return the geodesic SO(3) angle ``2 * arccos(|<q1, q2>|)`` in radians."""
    dot = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]
    return 2.0 * math.acos(min(1.0, abs(dot)))


def _check_se3(
    qw: float, qx: float, qy: float, qz: float, tx: float, ty: float, tz: float
) -> None:
    vals = (qw, qx, qy, qz)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Quaternion components must be finite.")
    norm = math.sqrt(sum(v * v for v in vals))
    if abs(norm - 1.0) > QUAT_NORM_TOL:
        raise ValueError(
            f"Quaternion norm must be 1 within {QUAT_NORM_TOL}, got {norm:.6g}."
        )
    if not all(math.isfinite(v) for v in (tx, ty, tz)):
        raise ValueError("SE(3) translation must be finite.")


def _quat_omega(q: np.ndarray, q_dot: np.ndarray) -> tuple[float, float, float]:
    """Compute world-frame angular velocity ``omega = vec(2 * q_dot * q*)``."""
    a_w, a_v = float(q_dot[0]), q_dot[1:]
    b_w, b_v = float(q[0]), -q[1:]
    vec = 2.0 * (a_w * b_v + b_w * a_v + np.cross(a_v, b_v))
    return (float(vec[0]), float(vec[1]), float(vec[2]))


class SensorToSegmentCalibration(StrictPhysicalModel):
    """Rigid transform mapping a sensor frame onto an anatomical segment frame."""

    segment: str = Field(..., min_length=1)
    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float
    method: str = Field(default="unknown", min_length=1)
    calibrated_at_utc: str | None = None

    @model_validator(mode="after")
    def _validate_pose(self) -> SensorToSegmentCalibration:
        _check_se3(self.qw, self.qx, self.qy, self.qz, self.tx, self.ty, self.tz)
        return self


class RigidBodyPose(StrictPhysicalModel):
    """SE(3) rigid-body segment pose in SI meters and unit quaternion."""

    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float

    @model_validator(mode="after")
    def _validate_pose(self) -> RigidBodyPose:
        _check_se3(self.qw, self.qx, self.qy, self.qz, self.tx, self.ty, self.tz)
        return self

    def as_quat_tuple(self) -> tuple[float, float, float, float]:
        """Return scalar-first unit quaternion ``(qw, qx, qy, qz)``."""
        return (self.qw, self.qx, self.qy, self.qz)


class RigidBodyPoseFrame(StrictPhysicalModel):
    """Single timestamped frame of rigid-body SE(3) poses and analog channels."""

    timestamp: float = Field(..., ge=0.0)
    poses: dict[str, RigidBodyPose] = Field(..., min_length=1)
    analog_channels: dict[str, float] = Field(default_factory=dict)
    frame_index: int | None = Field(default=None, ge=0)

    @field_validator("timestamp")
    @classmethod
    def _finite_timestamp(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Timestamp must be finite.")
        return v

    @field_validator("analog_channels")
    @classmethod
    def _finite_analog(cls, v: dict[str, float]) -> dict[str, float]:
        for name, val in v.items():
            if not math.isfinite(val):
                raise ValueError(f"Analog channel {name!r} must be finite.")
        return v


class RigidBody6DOFTrajectory(StrictPhysicalModel):
    """Canonical CIR 6DOF trajectory (SI m/rad, right-handed Z-up, ADR-0058/0059)."""

    id: str = Field(..., min_length=1)
    fps: float = Field(..., gt=0.0)
    frames: list[RigidBodyPoseFrame] = Field(..., min_length=1)
    up_axis: UpAxis = "+Z"
    handedness: Literal["right_handed"] = "right_handed"
    units_length: Literal["meters"] = "meters"
    units_angle: Literal["radians"] = "radians"
    enforce_hemisphere: bool = True
    resampling_method: str | None = None
    gap_handling: str | None = None
    sensor_to_segment_calibration: dict[str, SensorToSegmentCalibration] | None = None
    calibration: Calibration | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_and_align(self) -> RigidBody6DOFTrajectory:
        if not math.isfinite(self.fps):
            raise ValueError("fps must be finite and > 0.")
        for prev, curr in itertools.pairwise(self.frames):
            if curr.timestamp <= prev.timestamp:
                raise ValueError("Timestamps must be strictly increasing (monotonic).")
        segments = set(self.frames[0].poses)
        for frame in self.frames[1:]:
            if set(frame.poses) != segments:
                raise ValueError("All frames must share identical segment keys.")
        for seg in sorted(segments):
            for idx in range(1, len(self.frames)):
                p, c = self.frames[idx - 1].poses[seg], self.frames[idx].poses[seg]
                if p.qw * c.qw + p.qx * c.qx + p.qy * c.qy + p.qz * c.qz < 0.0:
                    if not self.enforce_hemisphere:
                        raise ValueError(
                            f"Quaternion hemisphere discontinuity on {seg!r} at {idx}."
                        )
                    self.frames[idx].poses[seg] = c.model_copy(
                        update={"qw": -c.qw, "qx": -c.qx, "qy": -c.qy, "qz": -c.qz}
                    )
        return self

    @property
    def num_frames(self) -> int:
        """Return frame count."""
        return len(self.frames)

    @property
    def segment_names(self) -> tuple[str, ...]:
        """Return sorted segment names."""
        return tuple(sorted(self.frames[0].poses))

    def to_joint_trajectory(self) -> JointTrajectory:
        """Project to JointTrajectory with unwrapped SO(3) ``omega = 2*q_dot*q*``."""
        segs = self.segment_names
        times = np.array([f.timestamp for f in self.frames], dtype=np.float64)
        n = len(times)
        pos = {
            s: np.array(
                [[f.poses[s].tx, f.poses[s].ty, f.poses[s].tz] for f in self.frames]
            )
            for s in segs
        }
        quat = {
            s: np.array([f.poses[s].as_quat_tuple() for f in self.frames]) for s in segs
        }
        dp = {
            s: np.gradient(pos[s], times, axis=0) if n > 1 else np.zeros((1, 3))
            for s in segs
        }
        dq = {
            s: np.gradient(quat[s], times, axis=0) if n > 1 else np.zeros((1, 4))
            for s in segs
        }
        jframes: list[JointStateFrame] = []
        for idx in range(n):
            q_vec: list[float] = []
            qd_vec: list[float] = []
            for s in segs:
                q_vec.extend(float(v) for v in pos[s][idx])
                q_vec.extend(float(v) for v in quat_log(quat[s][idx]))
                qd_vec.extend(float(v) for v in dp[s][idx])
                qd_vec.extend(_quat_omega(quat[s][idx], dq[s][idx]))
            jframes.append(
                JointStateFrame(
                    timestamp=float(times[idx]), q=q_vec, qdot=qd_vec, frame_index=idx
                )
            )
        jdefs = {}
        for s in segs:
            jdefs[f"{s}_pos"] = JointDef(name=f"{s}_pos", axes=["X", "Y", "Z"])
            jdefs[f"{s}_rot"] = JointDef(
                name=f"{s}_rot", parent=f"{s}_pos", axes=["X", "Y", "Z"]
            )
        rig = SkeletonRig(
            id=f"{self.id}_rig",
            joints=jdefs,
            root_joint=f"{segs[0]}_pos",
            up_axis=self.up_axis,
        )
        return JointTrajectory(
            id=self.id,
            skeleton=rig,
            frames=jframes,
            metadata={"source_type": "RigidBody6DOFTrajectory", "units": "si_rad_m"},
        )

    def to_marker_trajectory(self, triad_length_m: float = 0.10) -> MarkerTrajectory:
        """Emit deterministic 100 mm virtual marker triads ``(SEG_O, SEG_X, SEG_Y)``."""
        if not math.isfinite(triad_length_m) or triad_length_m <= 0.0:
            raise ValueError("triad_length_m must be finite and > 0.")
        mframes: list[MarkerFrame] = []
        for idx, frame in enumerate(self.frames):
            markers: dict[str, Marker] = {}
            for seg in self.segment_names:
                p = frame.poses[seg]
                o = np.array([p.tx, p.ty, p.tz], dtype=np.float64)
                rot = quat_to_matrix(p.as_quat_tuple())
                for suffix, pt in (
                    ("O", o),
                    ("X", o + triad_length_m * rot[:, 0]),
                    ("Y", o + triad_length_m * rot[:, 1]),
                ):
                    name = f"{seg}_{suffix}"
                    markers[name] = Marker(
                        name=name, x=float(pt[0]), y=float(pt[1]), z=float(pt[2])
                    )
            mframes.append(
                MarkerFrame(timestamp=frame.timestamp, markers=markers, frame_index=idx)
            )
        return MarkerTrajectory(
            id=self.id,
            frames=mframes,
            calibration=self.calibration,
            metadata={"triad_length_m": triad_length_m},
        )

    @classmethod
    def from_virtual_marker_triads(
        cls,
        markers: MarkerTrajectory,
        *,
        segment_names: list[str],
        fps: float,
        sensor_to_segment_calibration: dict[str, SensorToSegmentCalibration]
        | None = None,
    ) -> RigidBody6DOFTrajectory:
        """Recover SE(3) poses from non-collinear ``(SEG_O, SEG_X, SEG_Y)`` triads."""
        if not segment_names:
            raise ValueError("segment_names must be non-empty.")
        frames: list[RigidBodyPoseFrame] = []
        for idx, mf in enumerate(markers.frames):
            poses: dict[str, RigidBodyPose] = {}
            for seg in segment_names:
                mo, mx, my = (mf.markers[f"{seg}_{k}"] for k in ("O", "X", "Y"))
                o = np.array([mo.x, mo.y, mo.z], dtype=np.float64)
                ex_raw = np.array([mx.x, mx.y, mx.z], dtype=np.float64) - o
                ey_raw = np.array([my.x, my.y, my.z], dtype=np.float64) - o
                ex = ex_raw / float(np.linalg.norm(ex_raw))
                ey_o = ey_raw - float(np.dot(ey_raw, ex)) * ex
                ey = ey_o / float(np.linalg.norm(ey_o))
                q = matrix_to_quat(np.column_stack((ex, ey, np.cross(ex, ey))))
                poses[seg] = RigidBodyPose(
                    qw=float(q[0]),
                    qx=float(q[1]),
                    qy=float(q[2]),
                    qz=float(q[3]),
                    tx=float(o[0]),
                    ty=float(o[1]),
                    tz=float(o[2]),
                )
            frames.append(
                RigidBodyPoseFrame(timestamp=mf.timestamp, poses=poses, frame_index=idx)
            )
        return cls(
            id=markers.id,
            fps=fps,
            frames=frames,
            sensor_to_segment_calibration=sensor_to_segment_calibration,
            calibration=markers.calibration,
        )


def require_sensor_to_segment_calibration(
    trajectory: RigidBody6DOFTrajectory,
) -> dict[str, SensorToSegmentCalibration]:
    """Fail closed if a lossy import omitted sensor-to-segment calibration frames."""
    cal = trajectory.sensor_to_segment_calibration
    if not cal:
        raise ValueError(
            "Missing sensor-to-segment calibration frames; refusing "
            "inverse_dynamics / bio consumption (fail-closed)."
        )
    missing = set(trajectory.segment_names) - set(cal)
    if missing:
        raise ValueError(
            f"Missing sensor-to-segment calibration for segment(s): {sorted(missing)}."
        )
    return cal
