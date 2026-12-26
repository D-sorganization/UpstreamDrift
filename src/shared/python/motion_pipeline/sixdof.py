"""6DOF rigid-body trajectory CIR contracts and SO(3) projections (#17412)."""

from __future__ import annotations

import itertools
import math
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, model_validator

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

QUAT_NORM_TOL = 1e-4
#: Least ``cos(y)`` at which the X and Z hinges of a segment can be told apart.
HINGE_SINGULAR_COS = 1e-3
StrictFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
StrictInt = Annotated[int, Field(strict=True)]
StrictBool = Annotated[bool, Field(strict=True)]


def geodesic_angle_rad(
    q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]
) -> float:
    """Return the geodesic SO(3) angle ``2 * arccos(|<q1, q2>|)`` in radians."""
    dot = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]
    return 2.0 * math.acos(min(1.0, abs(dot)))


def _check_se3(
    qw: float, qx: float, qy: float, qz: float, tx: float, ty: float, tz: float
) -> None:
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if abs(norm - 1.0) > QUAT_NORM_TOL:
        raise ValueError(f"Quaternion norm must be 1 within {QUAT_NORM_TOL}: {norm}.")
    del tx, ty, tz


def _quat_omega(q: np.ndarray, q_dot: np.ndarray) -> tuple[float, float, float]:
    """Compute world-frame angular velocity ``omega = vec(2 * q_dot * q*)``."""
    a_w, a_v, b_w, b_v = float(q_dot[0]), q_dot[1:], float(q[0]), -q[1:]
    vec = 2.0 * (a_w * b_v + b_w * a_v + np.cross(a_v, b_v))
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _hinge_angles(quats: np.ndarray, segment: str) -> np.ndarray:
    """Return continuous ``Rx(x) @ Ry(y) @ Rz(z)`` angles (rad), one row per frame.

    These are the angles a ``JointDef`` with axes X, Y, Z turns its hinges by. Of
    the two solutions per frame, the one nearest the previous frame is kept.
    """
    from src.shared.python.pose_interchange.se3 import (
        matrix_to_euler_xyz_deg,
        quat_to_matrix,
    )

    angles: list[np.ndarray] = []
    for idx, quat in enumerate(quats):
        rot = quat_to_matrix(quat)
        if math.hypot(rot[0, 0], rot[0, 1]) <= HINGE_SINGULAR_COS:
            raise ValueError(
                f"Segment {segment!r} at frame {idx} is turned 90 degrees about Y, "
                "where its X and Z hinge angles are not unique."
            )
        first = np.radians(matrix_to_euler_xyz_deg(rot))
        if not angles:
            angles.append(first)
            continue
        other = np.array([first[0] + math.pi, math.pi - first[1], first[2] + math.pi])
        turn, last = 2.0 * math.pi, angles[-1]
        near = [a + turn * np.round((last - a) / turn) for a in (first, other)]
        angles.append(min(near, key=lambda a: float(np.abs(a - last).sum())))
    return np.array(angles)


class SensorToSegmentCalibration(StrictPhysicalModel):
    """Rigid transform mapping a sensor frame onto an anatomical segment frame."""

    segment: str = Field(..., min_length=1)
    qw: StrictFloat
    qx: StrictFloat
    qy: StrictFloat
    qz: StrictFloat
    tx: StrictFloat
    ty: StrictFloat
    tz: StrictFloat
    method: str = Field(default="unknown", min_length=1)
    calibrated_at_utc: str | None = None

    @model_validator(mode="after")
    def _validate_pose(self) -> SensorToSegmentCalibration:
        _check_se3(self.qw, self.qx, self.qy, self.qz, self.tx, self.ty, self.tz)
        return self


class RigidBodyPose(StrictPhysicalModel):
    """SE(3) rigid-body segment pose in SI meters and unit quaternion."""

    qw: StrictFloat
    qx: StrictFloat
    qy: StrictFloat
    qz: StrictFloat
    tx: StrictFloat
    ty: StrictFloat
    tz: StrictFloat

    @model_validator(mode="after")
    def _validate_pose(self) -> RigidBodyPose:
        _check_se3(self.qw, self.qx, self.qy, self.qz, self.tx, self.ty, self.tz)
        return self

    def as_quat_tuple(self) -> tuple[float, float, float, float]:
        """Return scalar-first unit quaternion ``(qw, qx, qy, qz)``."""
        return (self.qw, self.qx, self.qy, self.qz)


class RigidBodyPoseFrame(StrictPhysicalModel):
    """Single timestamped frame of rigid-body SE(3) poses and analog channels."""

    timestamp: StrictFloat = Field(..., ge=0.0)
    poses: dict[str, RigidBodyPose] = Field(..., min_length=1)
    analog_channels: dict[str, StrictFloat] = Field(default_factory=dict)
    frame_index: StrictInt | None = Field(default=None, ge=0)


class RigidBody6DOFTrajectory(StrictPhysicalModel):
    """Canonical CIR 6DOF trajectory (SI m/rad, right-handed Z-up, ADR-0058/0059)."""

    id: str = Field(..., min_length=1)
    fps: StrictFloat = Field(..., gt=0.0)
    frames: list[RigidBodyPoseFrame] = Field(..., min_length=1)
    up_axis: UpAxis = "+Z"
    handedness: Literal["right_handed"] = "right_handed"
    units_length: Literal["meters"] = "meters"
    units_angle: Literal["radians"] = "radians"
    enforce_hemisphere: StrictBool = True
    resampling_method: str | None = None
    gap_handling: str | None = None
    sensor_to_segment_calibration: dict[str, SensorToSegmentCalibration] | None = None
    calibration: Calibration | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_and_align(self) -> RigidBody6DOFTrajectory:
        for prev, curr in itertools.pairwise(self.frames):
            if curr.timestamp <= prev.timestamp:
                raise ValueError("Timestamps must be strictly increasing (monotonic).")
        segs = set(self.frames[0].poses)
        if any(set(f.poses) != segs for f in self.frames[1:]):
            raise ValueError("All frames must share identical segment keys.")
        aligned = [f.model_copy(update={"poses": dict(f.poses)}) for f in self.frames]
        for seg in sorted(segs):
            for idx in range(1, len(aligned)):
                p, c = aligned[idx - 1].poses[seg], aligned[idx].poses[seg]
                if p.qw * c.qw + p.qx * c.qx + p.qy * c.qy + p.qz * c.qz < 0.0:
                    if not self.enforce_hemisphere:
                        raise ValueError(
                            f"Quaternion hemisphere discontinuity on {seg!r} at {idx}."
                        )
                    aligned[idx].poses[seg] = c.model_copy(
                        update={"qw": -c.qw, "qx": -c.qx, "qy": -c.qy, "qz": -c.qz}
                    )
        self.frames = aligned
        return self

    @property
    def num_frames(self) -> int:
        """Return frame count."""
        return len(self.frames)

    @property
    def segment_names(self) -> tuple[str, ...]:
        """Return sorted segment names."""
        return tuple(sorted(self.frames[0].poses))

    def _segment_quats(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return the timestamps and each segment's ``(N, 4)`` quaternions."""
        times = np.array([f.timestamp for f in self.frames], dtype=np.float64)
        return times, {
            s: np.array([f.poses[s].as_quat_tuple() for f in self.frames])
            for s in self.segment_names
        }

    def world_angular_velocity(self) -> dict[str, np.ndarray]:
        """Return each segment's ``(N, 3)`` world ``omega = 2*q_dot*q*`` (rad/s)."""
        times, quats = self._segment_quats()
        rates = {
            s: np.gradient(q, times, axis=0) if len(times) > 1 else np.zeros_like(q)
            for s, q in quats.items()
        }
        return {
            s: np.array(
                [_quat_omega(q, dq) for q, dq in zip(quats[s], rates[s], strict=True)]
            )
            for s in quats
        }

    def to_joint_trajectory(self) -> JointTrajectory:
        """Project segment orientations onto a rig of X, Y, Z hinges.

        Each segment is a root joint of its own; ``q`` holds its continuous hinge
        angles (rad) and ``qdot`` their rates. ``JointDef`` axes are rotations, so
        translation is not carried over and ``metadata["dropped"]`` says so. Raises
        ``ValueError`` for a segment turned 90 degrees about Y.
        """
        times, quats = self._segment_quats()
        q = np.hstack([_hinge_angles(quats[s], s) for s in quats])
        qdot = np.gradient(q, times, axis=0) if len(times) > 1 else np.zeros_like(q)
        frames = [
            JointStateFrame(
                timestamp=float(times[i]),
                q=q[i].tolist(),
                qdot=qdot[i].tolist(),
                frame_index=i,
            )
            for i in range(len(times))
        ]
        rig = SkeletonRig(
            id=f"{self.id}_rig",
            joints={s: JointDef(name=s, axes=["X", "Y", "Z"]) for s in quats},
            root_joint=self.segment_names[0],
            up_axis=self.up_axis,
        )
        meta = {
            "source_type": "RigidBody6DOFTrajectory",
            "units": "rad",
            "dropped": ["translation"],
        }
        return JointTrajectory(id=self.id, skeleton=rig, frames=frames, metadata=meta)

    def to_marker_trajectory(self, triad_length_m: float = 0.10) -> MarkerTrajectory:
        """Emit deterministic 100 mm virtual marker triads ``(SEG_O, SEG_X, SEG_Y)``."""
        from src.shared.python.pose_interchange.se3 import quat_to_matrix

        if not math.isfinite(triad_length_m) or triad_length_m <= 0.0:
            raise ValueError("triad_length_m must be finite and > 0.")
        mframes = []
        for idx, frame in enumerate(self.frames):
            markers: dict[str, Marker] = {}
            for seg in self.segment_names:
                p = frame.poses[seg]
                o = np.array([p.tx, p.ty, p.tz], dtype=np.float64)
                rot = quat_to_matrix(p.as_quat_tuple())
                for sfx, pt in (
                    ("O", o),
                    ("X", o + triad_length_m * rot[:, 0]),
                    ("Y", o + triad_length_m * rot[:, 1]),
                ):
                    name = f"{seg}_{sfx}"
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
            metadata={"triad_length_m": triad_length_m, "up_axis": self.up_axis},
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
        from src.shared.python.pose_interchange.se3 import matrix_to_quat

        if not segment_names:
            raise ValueError("segment_names must be non-empty.")
        frames = []
        for idx, mf in enumerate(markers.frames):
            poses: dict[str, RigidBodyPose] = {}
            for seg in segment_names:
                mo, mx, my = (mf.markers[f"{seg}_{k}"] for k in ("O", "X", "Y"))
                if mo.occluded or mx.occluded or my.occluded:
                    raise ValueError(f"Marker occluded in triad for {seg!r} at {idx}.")
                o = np.array([mo.x, mo.y, mo.z], dtype=np.float64)
                ex_r = np.array([mx.x, mx.y, mx.z], dtype=np.float64) - o
                ey_r = np.array([my.x, my.y, my.z], dtype=np.float64) - o
                nx, ny_r = float(np.linalg.norm(ex_r)), float(np.linalg.norm(ey_r))
                if nx <= 1e-9 or ny_r <= 1e-9:
                    raise ValueError(f"degenerate triad for {seg!r} at {idx}.")
                ex = ex_r / nx
                ey_o = ey_r - float(np.dot(ey_r, ex)) * ex
                ny = float(np.linalg.norm(ey_o))
                if ny <= 1e-6 * ny_r:
                    raise ValueError(f"collinear triad for {seg!r} at {idx}.")
                ey = ey_o / ny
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
        cal = markers.calibration
        up: UpAxis = cal.world_up_axis if cal else markers.metadata.get("up_axis", "+Z")
        return cls(
            id=markers.id,
            fps=fps,
            frames=frames,
            up_axis=up,
            sensor_to_segment_calibration=sensor_to_segment_calibration,
            calibration=markers.calibration,
        )


def require_sensor_to_segment_calibration(
    trajectory: RigidBody6DOFTrajectory,
) -> dict[str, SensorToSegmentCalibration]:
    """Fail closed if a lossy import omitted sensor-to-segment calibration frames."""
    cal = trajectory.sensor_to_segment_calibration
    if not cal:
        raise ValueError("Missing sensor-to-segment calibration frames (fail-closed).")
    missing = set(trajectory.segment_names) - set(cal)
    if missing:
        raise ValueError(f"Missing sensor-to-segment calibration: {sorted(missing)}.")
    return cal
