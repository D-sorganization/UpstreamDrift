"""
Canonical Intermediate Representation (CIR) for Motion Capture Pipeline.

This module defines the Pydantic v2 contracts that every pipeline stage reads/writes.
It unifies engine-specific dataclasses and API models into a single canonical representation.

Models:
- Calibration: Camera intrinsics/extrinsics, unit system, source FPS, world-up axis
- KeypointFrame: 2D or 3D keypoints with confidences
- KeypointSequence: Timestamped sequence of KeypointFrame
- MarkerFrame / MarkerTrajectory: Labeled 3D markers
- CanonicalObservations: Unified marker/keypoint observations for ingestion
- SkeletonRig: Joints, parents, T-pose offsets, axes, limits
- JointStateFrame / JointTrajectory: q, qdot, qddot, time
- MotionTrajectory: Skeleton + joint trajectory + metadata
- MotionMatchingRequest / MotionMatchingResult: Solver inputs/outputs
"""

from __future__ import annotations

import itertools
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    ValidationInfo,
)

from .pose_contracts import (
    Matrix as Matrix,
    NeutralFrame,
    RotationMatrix as RotationMatrix,
    SensorFrame as SensorFrame,
    check_rotation,
    reject_boolean,
)

# =============================================================================
# Type Aliases
# =============================================================================

ArrayLike = list[float] | np.ndarray
SchemaName = Literal["BODY_25", "MediaPipe_33", "COCO_17", "OpenPose_25", "custom"]
Axis = Literal["X", "Y", "Z", "+X", "-X", "+Y", "-Y", "+Z", "-Z"]
UpAxis = Literal["+Y", "+Z", "+X", "-Y", "-Z", "-X"]


# =============================================================================
# Strict Base
# =============================================================================


class StrictPhysicalModel(BaseModel):
    """Base for core physical-state and configuration contracts.

    Unknown fields are rejected so schema drift fails loudly instead of
    being silently dropped during validation.
    """

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Calibration
# =============================================================================


class CameraIntrinsics(BaseModel):
    """Camera intrinsic parameters."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    fx: float = Field(..., description="Focal length x (pixels)", gt=0)
    fy: float = Field(..., description="Focal length y (pixels)", gt=0)
    cx: float = Field(..., description="Principal point x (pixels)")
    cy: float = Field(..., description="Principal point y (pixels)")
    k1: float = Field(default=0.0, description="Radial distortion coefficient 1")
    k2: float = Field(default=0.0, description="Radial distortion coefficient 2")
    p1: float = Field(default=0.0, description="Tangential distortion coefficient 1")
    p2: float = Field(default=0.0, description="Tangential distortion coefficient 2")
    k3: float = Field(default=0.0, description="Radial distortion coefficient 3")

    @field_validator("fx", "fy", "cx", "cy", mode="before")
    @classmethod
    def check_finite(cls, v: Any) -> Any:
        """Coerce each intrinsic to float and reject non-finite values."""
        try:
            val = float(v)
        except (TypeError, ValueError):
            return v
        if not np.isfinite(val):
            raise ValueError("Value must be finite")
        return v


class CameraExtrinsics(BaseModel):
    """Camera extrinsic parameters (world-to-camera transform)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rotation: list[list[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        description="3x3 rotation matrix (world-to-camera)",
    )
    translation: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Translation vector (world-to-camera, meters)",
    )

    @field_validator("rotation")
    @classmethod
    def check_rotation_shape(cls, v: list[list[float]]) -> list[list[float]]:
        """Validate a 3x3 finite rotation matrix with orthonormal rows."""
        return check_rotation(v)

    @field_validator("translation")
    @classmethod
    def check_translation_shape(cls, v: list[float]) -> list[float]:
        """Validate a length-3 translation vector."""
        if len(v) != 3:
            raise ValueError("Translation must be length 3")
        return v


class Calibration(BaseModel):
    """Multi-camera calibration data."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique calibration identifier")
    cameras: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Camera ID -> {intrinsics, extrinsics}",
    )
    unit_system: Literal["meters", "millimeters", "pixels"] = Field(
        default="meters", description="Unit system for 3D coordinates"
    )
    source_fps: Annotated[float, BeforeValidator(reject_boolean)] = Field(
        ..., description="Source capture frame rate (Hz)", gt=0
    )
    world_up_axis: UpAxis = Field(
        default="+Y", description="World coordinate system up axis"
    )
    calibrated_at: datetime = Field(
        default_factory=datetime.now, description="Calibration timestamp"
    )

    @field_validator("source_fps")
    @classmethod
    def check_fps_finite(cls, v: float) -> float:
        """Reject a non-finite source frame rate."""
        if not np.isfinite(v):
            raise ValueError("FPS must be finite")
        return v

    @model_validator(mode="after")
    def check_cameras_have_intrinsics(self) -> Calibration:
        """Require every camera entry to carry intrinsics."""
        for cam_id, cam_data in self.cameras.items():
            if "intrinsics" not in cam_data:
                raise ValueError(f"Camera {cam_id} missing intrinsics")
        return self


# =============================================================================
# Keypoint Data
# =============================================================================


def _coordinate(value: object) -> object:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean coordinate")
    return value


class Keypoint(BaseModel):
    """Single keypoint with optional confidence."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    x: float = Field(..., description="X coordinate (pixels or normalized)")
    y: float = Field(..., description="Y coordinate (pixels or normalized)")
    z: float | None = Field(default=None, description="Z coordinate (if 3D)")
    confidence: float = Field(
        default=1.0, description="Confidence score [0, 1]", ge=0, le=1
    )
    name: str | None = Field(default=None, description="Keypoint name (e.g., 'nose')")

    @field_validator("confidence", mode="before")
    @classmethod
    def check_confidence(cls, value: object) -> float:
        """Reject boolean and out-of-range scores before coercion and after mutation."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError("confidence must be numeric")
        if not value >= 0:
            raise ValueError("confidence must be greater than or equal to 0")
        if not value <= 1:
            raise ValueError("confidence must be less than or equal to 1")
        return float(value)

    _numeric = field_validator("x", "y", "z", mode="before")(_coordinate)

    @field_validator("x", "y", "z")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        """Reject non-finite coordinates."""
        if v is not None and not np.isfinite(v):
            raise ValueError("Coordinate must be finite")
        return v


class KeypointFrame(BaseModel):
    """Single frame of keypoints (2D or 3D)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    timestamp: float = Field(..., description="Frame timestamp (seconds)", ge=0)
    keypoints: list[Keypoint] = Field(
        ..., description="List of keypoints", min_length=1
    )
    schema_name: SchemaName = Field(..., description="Keypoint schema used")
    frame_index: int | None = Field(default=None, description="Frame index in sequence")

    @field_validator("timestamp")
    @classmethod
    def check_timestamp_finite(cls, v: float) -> float:
        """Reject a non-finite frame timestamp."""
        if not np.isfinite(v):
            raise ValueError("Timestamp must be finite")
        return v

    def check_keypoint_depth_consistency(self) -> bool:
        """Return True iff all keypoints are consistently 2D (no z) or 3D (with z).

        The invariant is relaxed from a construction-time error to a query method so
        that callers can construct mixed frames and validate them explicitly — e.g.
        when reading partial / in-progress frames from live streams.
        """
        has_z = [kp.z is not None for kp in self.keypoints]
        return all(has_z) or not any(has_z)


class KeypointSequence(BaseModel):
    """Timestamped sequence of keypoint frames."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique sequence identifier")
    frames: list[KeypointFrame] = Field(
        ..., description="Sequence of keypoint frames", min_length=1
    )
    calibration: Calibration | None = Field(
        default=None, description="Associated calibration data"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @model_validator(mode="after")
    def check_monotonic_timestamps(self) -> KeypointSequence:
        """Require frame timestamps to be non-decreasing."""
        timestamps = [f.timestamp for f in self.frames]
        if timestamps != sorted(timestamps):
            raise ValueError("Timestamps must be monotonically increasing")
        return self

    @model_validator(mode="after")
    def check_consistent_schema(self) -> KeypointSequence:
        """Require every frame to share one schema name."""
        schemas = {f.schema_name for f in self.frames}
        if len(schemas) > 1:
            raise ValueError(f"Inconsistent schemas: {schemas}")
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the sequence."""
        return len(self.frames)

    @property
    def num_keypoints(self) -> int:
        """Return the keypoint count of the first frame, or 0."""
        return len(self.frames[0].keypoints) if self.frames else 0

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


# =============================================================================
# Marker Data
# =============================================================================


class Marker(BaseModel):
    """Single 3D marker with label and confidence."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., description="Marker name/label")
    x: float = Field(..., description="X position (meters)")
    y: float = Field(..., description="Y position (meters)")
    z: float = Field(..., description="Z position (meters)")
    residual: float | None = Field(
        default=None, description="Residual error (mm)", ge=0
    )
    occluded: bool = Field(default=False, description="Marker is occluded")

    _numeric = field_validator("x", "y", "z", mode="before")(_coordinate)

    @field_validator("x", "y", "z", "residual")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        """Reject non-finite marker values."""
        if v is not None and not np.isfinite(v):
            raise ValueError("Value must be finite")
        return v


class MarkerFrame(BaseModel):
    """Single frame of 3D markers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    timestamp: float = Field(..., description="Frame timestamp (seconds)", ge=0)
    markers: dict[str, Marker] = Field(
        default_factory=dict, description="Marker name -> Marker data"
    )
    frame_index: int | None = Field(default=None, description="Frame index in sequence")

    @field_validator("timestamp")
    @classmethod
    def check_timestamp_finite(cls, v: float) -> float:
        """Reject a non-finite frame timestamp."""
        if not np.isfinite(v):
            raise ValueError("Timestamp must be finite")
        return v

    @property
    def marker_names(self) -> list[str]:
        """Return the marker names in this frame."""
        return list(self.markers.keys())

    @property
    def num_markers(self) -> int:
        """Return the number of markers in this frame."""
        return len(self.markers)


class MarkerTrajectory(BaseModel):
    """Time series of marker frames."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique trajectory identifier")
    frames: list[MarkerFrame] = Field(
        ..., description="Sequence of marker frames", min_length=1
    )
    calibration: Calibration | None = Field(
        default=None, description="Associated calibration data"
    )
    subject_id: str | None = Field(default=None, description="Subject identifier")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    rotations: list[dict[str, RotationMatrix]] | None = None
    neutral_frame: NeutralFrame | None = None
    sensor_frames: dict[str, SensorFrame | None] | None = None

    @property
    def marker_trajectory(self) -> MarkerTrajectory:
        """Expose the native marker channel without a lossy projection."""
        return self

    @model_validator(mode="after")
    def check_pose_alignment(self) -> MarkerTrajectory:
        """Allow missing orientations, but never misalign origins and axes."""
        if self.rotations is not None:
            for frame, poses in zip(self.frames, self.rotations, strict=True):
                if not poses.keys() <= frame.markers.keys():
                    raise ValueError("Rotation without a matching segment origin")
        if self.sensor_frames and set(self.sensor_frames).difference(self.marker_names):
            raise ValueError("Unknown sensor segment")
        return self

    @model_validator(mode="after")
    def check_monotonic_timestamps(self) -> MarkerTrajectory:
        # Single pass, no sort + no full-list copy (issue #8926): a
        # trajectory is monotonic iff every consecutive pair is ordered.
        """Require frame timestamps to be non-decreasing."""
        timestamps = (f.timestamp for f in self.frames)
        if not all(a <= b for a, b in itertools.pairwise(timestamps)):
            raise ValueError("Timestamps must be monotonically increasing")
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the trajectory."""
        return len(self.frames)

    @property
    def marker_names(self) -> list[str]:
        """Return marker names from the first frame, or an empty list."""
        return self.frames[0].marker_names if self.frames else []

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


# =============================================================================
# Canonical Observations
# =============================================================================


class CanonicalObservationFrame(BaseModel):
    """Single canonical observation frame.

    Frames may carry 3D markers, keypoints, or both. The model is intentionally
    capture-system neutral so source adapters can preserve raw observations
    before IK or engine-specific conversion.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    timestamp: float = Field(..., description="Frame timestamp (seconds)", ge=0)
    markers: dict[str, Marker] = Field(
        default_factory=dict,
        description="OpenSim-aligned marker name -> marker data",
    )
    keypoints: list[Keypoint] = Field(
        default_factory=list,
        description="Capture-system keypoints in source schema order",
    )
    frame_index: int | None = Field(default=None, description="Frame index")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Frame-level provenance"
    )

    @field_validator("timestamp")
    @classmethod
    def check_timestamp_finite(cls, v: float) -> float:
        """Reject a non-finite frame timestamp."""
        if not np.isfinite(v):
            raise ValueError("Timestamp must be finite")
        return v

    @model_validator(mode="after")
    def check_has_observations(self) -> CanonicalObservationFrame:
        """Require at least one marker or keypoint observation."""
        if not self.markers and not self.keypoints:
            raise ValueError(
                "CanonicalObservationFrame requires markers, keypoints, or both"
            )
        return self

    @property
    def marker_names(self) -> list[str]:
        """Return the marker names in this frame."""
        return list(self.markers.keys())


class CanonicalObservations(BaseModel):
    """Canonical, engine-neutral observation stream.

    This is the ingestion boundary for markerless systems such as OpenCap:
    adapters normalize units and marker names here, while downstream IK stages
    still receive the source observations without engine-specific state.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique observation-stream identifier")
    frames: list[CanonicalObservationFrame] = Field(
        ..., description="Canonical observation frames", min_length=1
    )
    calibration: Calibration | None = Field(
        default=None, description="Associated calibration data"
    )
    marker_set_name: str | None = Field(
        default=None, description="Marker-set identifier after normalization"
    )
    keypoint_schema: SchemaName | None = Field(
        default=None, description="Keypoint schema when keypoints are present"
    )
    subject: dict[str, Any] | None = Field(
        default=None, description="Subject metadata from source session"
    )
    source_provenance: dict[str, Any] = Field(
        default_factory=dict, description="Source data provenance"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @model_validator(mode="after")
    def check_monotonic_timestamps(self) -> CanonicalObservations:
        """Require frame timestamps to be non-decreasing."""
        timestamps = [f.timestamp for f in self.frames]
        if timestamps != sorted(timestamps):
            raise ValueError("Timestamps must be monotonically increasing")
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the sequence."""
        return len(self.frames)

    @property
    def marker_names(self) -> list[str]:
        """Return marker names from the first frame, or an empty list."""
        return self.frames[0].marker_names if self.frames else []

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


# =============================================================================
# Skeleton Rig
# =============================================================================


class JointLimit(StrictPhysicalModel):
    """Joint limit specification."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    lower: float | None = Field(default=None, description="Lower limit (radians)")
    upper: float | None = Field(default=None, description="Upper limit (radians)")
    soft_lower: float | None = Field(default=None, description="Soft lower limit")
    soft_upper: float | None = Field(default=None, description="Soft upper limit")

    @field_validator("lower", "upper", "soft_lower", "soft_upper")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        """Reject non-finite limit values."""
        if v is not None and not np.isfinite(v):
            raise ValueError("Limit must be finite")
        return v

    @model_validator(mode="after")
    def check_limit_order(self) -> JointLimit:
        """Require lower <= upper when both limits are set."""
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError("Lower limit must be <= upper limit")
        return self


class JointDef(StrictPhysicalModel):
    """Joint definition in skeleton rig."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., description="Joint name", min_length=1)
    parent: str | None = Field(default=None, description="Parent joint name")
    children: list[str] = Field(default_factory=list, description="Child joint names")
    tpose_offset: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="T-pose offset from parent (meters)",
        min_length=3,
        max_length=3,
    )
    axes: list[Axis] = Field(
        default_factory=lambda: ["X", "Y", "Z"],  # type: ignore[arg-type]
        description="Joint rotation axes",
        min_length=1,
        max_length=3,
    )
    limits: list[JointLimit] = Field(
        default_factory=list,
        description="Joint limits (one per DOF)",
    )
    semantic_label: str | None = Field(
        default=None, description="Semantic label (e.g., 'right_knee')"
    )

    @field_validator("tpose_offset")
    @classmethod
    def check_offset_shape(cls, v: list[float]) -> list[float]:
        """Validate a length-3 T-pose offset."""
        if len(v) != 3:
            raise ValueError("T-pose offset must be length 3")
        return v

    # NOTE: axes length is validated by the field itself (min_length=1, max_length=3).
    # A separate validator requiring exactly 3 axes would contradict the field spec and
    # reject valid single-axis joints (e.g. a hinge with axes=["X"]).

    @model_validator(mode="after")
    def _invariant_axes_match_limits(self) -> JointDef:
        """Number of axes should match number of limits (if limits provided)."""
        if self.limits and len(self.axes) != len(self.limits):
            raise ValueError(
                "axes_match_limits: number of axes must equal number of limits"
            )
        return self


class SkeletonRig(StrictPhysicalModel):
    """Skeleton rig definition."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique rig identifier")
    joints: dict[str, JointDef] = Field(
        ..., description="Joint name -> Joint definition", min_length=1
    )
    root_joint: str = Field(..., description="Root joint name")
    up_axis: UpAxis = Field(default="+Y", description="Skeleton up axis")
    scale: float = Field(default=1.0, description="Global scale factor", gt=0)
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @model_validator(mode="after")
    def check_root_exists(self) -> SkeletonRig:
        """Require the root joint name to name a known joint."""
        if self.root_joint not in self.joints:
            raise ValueError(f"Root joint '{self.root_joint}' not found in joints")
        return self

    @model_validator(mode="after")
    def check_parent_child_consistency(self) -> SkeletonRig:
        """Verify parent-child relationships are consistent."""
        for joint_name, joint in self.joints.items():
            # Check children reference valid joints
            for child in joint.children:
                if child not in self.joints:
                    raise ValueError(f"Joint {joint_name} has invalid child {child}")
            # Check parent references valid joint
            if joint.parent is not None and joint.parent not in self.joints:
                raise ValueError(
                    f"Joint {joint_name} has invalid parent {joint.parent}"
                )
        return self

    @property
    def num_joints(self) -> int:
        """Return the number of joints in the rig."""
        return len(self.joints)

    @property
    def num_dofs(self) -> int:
        """Return the total number of joint axes (degrees of freedom)."""
        return sum(len(j.axes) for j in self.joints.values())

    def get_joint_chain(self, joint_name: str) -> list[str]:
        """Get the chain of joints from root to specified joint."""
        if joint_name not in self.joints:
            raise ValueError(f"Joint {joint_name} not found")
        chain = [joint_name]
        current = self.joints[joint_name].parent
        while current is not None:
            chain.insert(0, current)
            current = self.joints[current].parent
        return chain


# =============================================================================
# Joint States
# =============================================================================


class JointStateFrame(StrictPhysicalModel):
    """Single frame of joint states."""

    # extra="forbid" (#16522): a misspelled kwarg such as ``qd=`` must raise
    # instead of being silently dropped and losing generalized velocities.
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    timestamp: float = Field(..., description="Frame timestamp (seconds)", ge=0)
    q: list[float] = Field(..., description="Joint positions", min_length=1)
    qdot: list[float] | None = Field(default=None, description="Joint velocities")
    qddot: list[float] | None = Field(default=None, description="Joint accelerations")
    frame_index: int | None = Field(default=None, description="Frame index")

    @field_validator("timestamp")
    @classmethod
    def check_timestamp_finite(cls, v: float) -> float:
        """Reject a non-finite frame timestamp."""
        if not np.isfinite(v):
            raise ValueError("Timestamp must be finite")
        return v

    @field_validator("q", "qdot", "qddot")
    @classmethod
    def check_finite_values(cls, v: list[float] | None) -> list[float] | None:
        """Reject non-finite generalized positions or derivatives."""
        if v is not None and not all(np.isfinite(x) for x in v):
            raise ValueError("All values must be finite")
        return v

    @model_validator(mode="after")
    def _invariant_matching_dimensions(self) -> JointStateFrame:
        """q, qdot, qddot should have same length if all present."""
        lengths = [len(self.q)]
        if self.qdot is not None:
            lengths.append(len(self.qdot))
        if self.qddot is not None:
            lengths.append(len(self.qddot))
        if len(set(lengths)) != 1:
            raise ValueError(
                "matching_dimensions: q, qdot, qddot must have identical length"
            )
        return self

    @property
    def num_dofs(self) -> int:
        """Return the number of generalized coordinates."""
        return len(self.q)


class JointTrajectory(StrictPhysicalModel):
    """Time series of joint states."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique trajectory identifier")
    skeleton: SkeletonRig = Field(..., description="Associated skeleton rig")
    frames: list[JointStateFrame] = Field(
        ..., description="Sequence of joint states", min_length=1
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @property
    def joint_trajectory(self) -> JointTrajectory:
        """Expose the native joint channel without a lossy projection."""
        return self

    @model_validator(mode="after")
    def check_monotonic_timestamps(self) -> JointTrajectory:
        """Require frame timestamps to be non-decreasing."""
        timestamps = [f.timestamp for f in self.frames]
        if timestamps != sorted(timestamps):
            raise ValueError("Timestamps must be monotonically increasing")
        return self

    @model_validator(mode="after")
    def check_dof_consistency(self) -> JointTrajectory:
        """All frames should have same DOF count as skeleton."""
        expected_dofs = self.skeleton.num_dofs
        for frame in self.frames:
            if frame.num_dofs != expected_dofs:
                raise ValueError(
                    f"Frame has {frame.num_dofs} DOFs, expected {expected_dofs}"
                )
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the trajectory."""
        return len(self.frames)

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


# =============================================================================
# Motion Trajectory (High-level CIR)
# =============================================================================


class MotionTrajectory(StrictPhysicalModel):
    """High-level motion representation combining skeleton, trajectory, and metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique motion identifier")
    skeleton: SkeletonRig = Field(..., description="Skeleton rig")
    trajectory: JointTrajectory = Field(..., description="Joint trajectory")
    marker_reference: MarkerTrajectory | None = Field(
        default=None, description="Optional reference marker trajectory"
    )
    subject: dict[str, Any] | None = Field(
        default=None,
        description="Subject metadata (height, mass, age, etc.)",
    )
    sport: str | None = Field(default=None, description="Sport type (e.g., 'golf')")
    club: str | None = Field(default=None, description="Club/equipment used")
    source_provenance: dict[str, Any] = Field(
        default_factory=dict,
        description="Source data provenance (file paths, capture system, etc.)",
    )
    created_at: datetime = Field(
        default_factory=datetime.now, description="Creation timestamp"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @property
    def joint_trajectory(self) -> JointTrajectory:
        """Expose the native joint channel without a lossy projection."""
        return self.trajectory

    @model_validator(mode="after")
    def check_trajectory_skeleton_match(self) -> MotionTrajectory:
        """Trajectory skeleton should match main skeleton."""
        if self.trajectory.skeleton.id != self.skeleton.id:
            raise ValueError("Trajectory skeleton does not match main skeleton")
        return self

    @property
    def duration(self) -> float:
        """Return the underlying trajectory duration in seconds."""
        return self.trajectory.duration

    @property
    def num_frames(self) -> int:
        """Return the underlying trajectory frame count."""
        return self.trajectory.num_frames


# =============================================================================
# Motion Matching
# =============================================================================


class MotionMatchingRequest(StrictPhysicalModel):
    """Motion matching solver request."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(..., description="Unique request identifier")
    target_trajectory: MotionTrajectory | None = Field(
        default=None, description="Target trajectory to match"
    )
    target_markers: MarkerTrajectory | None = Field(
        default=None, description="Target marker trajectory"
    )
    target_keypoints: KeypointSequence | None = Field(
        default=None, description="Target keypoint sequence"
    )
    skeleton: SkeletonRig = Field(..., description="Skeleton to use for matching")
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Matching constraints (weights, tolerances, etc.)",
    )
    solver_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Solver-specific configuration",
    )

    @model_validator(mode="after")
    def check_has_target(self) -> MotionMatchingRequest:
        """Must have at least one target specification."""
        has_target = (
            self.target_trajectory is not None
            or self.target_markers is not None
            or self.target_keypoints is not None
        )
        if not has_target:
            raise ValueError(
                "Must specify at least one target (trajectory, markers, or keypoints)"
            )
        return self


class TorqueFrame(StrictPhysicalModel):
    """Single frame of generalized joint torques."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    timestamp: float = Field(..., description="Frame timestamp (seconds)")
    tau: list[float] = Field(..., description="Generalized joint torques (N*m)")

    @field_validator("timestamp")
    @classmethod
    def _timestamp_finite(cls, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("timestamp must be finite")
        return v

    @field_validator("tau")
    @classmethod
    def _tau_finite(cls, v: list[float]) -> list[float]:
        if not all(np.isfinite(x) for x in v):
            raise ValueError("tau values must be finite")
        return v


class TorqueTrajectory(StrictPhysicalModel):
    """Time series of generalized joint torques.

    Distinct from :class:`JointTrajectory`: torques have different
    invariants (any sign, no q/qdot/qddot semantics) and align with
    a rig's joint name list rather than its DOF list.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    frames: list[TorqueFrame] = Field(..., description="Per-frame torques")
    rig_joint_names: list[str] = Field(
        ..., description="Joint names corresponding to tau entries"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @model_validator(mode="after")
    def _invariant_consistent(self) -> TorqueTrajectory:
        if not self.frames:
            raise ValueError("TorqueTrajectory must have at least one frame")
        n = len(self.rig_joint_names)
        for i, f in enumerate(self.frames):
            if len(f.tau) != n:
                raise ValueError(
                    f"frame {i} tau length {len(f.tau)} != rig_joint_names length {n}"
                )
        ts = [f.timestamp for f in self.frames]
        if any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
            raise ValueError("timestamps must be strictly monotonic")
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the trajectory."""
        return len(self.frames)

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


class MuscleActivationFrame(StrictPhysicalModel):
    """Single frame of muscle activations in [0, 1]."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    timestamp: float = Field(..., description="Frame timestamp (seconds)")
    activations: list[float] = Field(..., description="Muscle activations [0, 1]")

    @field_validator("timestamp")
    @classmethod
    def _timestamp_finite(cls, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("timestamp must be finite")
        return v

    @field_validator("activations")
    @classmethod
    def _activations_in_unit_interval(cls, v: list[float]) -> list[float]:
        if not all(np.isfinite(a) and 0.0 <= a <= 1.0 for a in v):
            raise ValueError("activations must lie in [0, 1] and be finite")
        return v


class MuscleActivationTrajectory(StrictPhysicalModel):
    """Time series of muscle activations.

    Distinct from :class:`JointTrajectory`: activation values are bounded
    to [0, 1] and align with muscle names, not DOFs.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    frames: list[MuscleActivationFrame] = Field(
        ..., description="Per-frame activations"
    )
    muscle_names: list[str] = Field(
        ..., description="Muscle names corresponding to activation entries"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @model_validator(mode="after")
    def _invariant_consistent(self) -> MuscleActivationTrajectory:
        if not self.frames:
            raise ValueError("MuscleActivationTrajectory must have at least one frame")
        n = len(self.muscle_names)
        for i, f in enumerate(self.frames):
            if len(f.activations) != n:
                raise ValueError(
                    f"frame {i} activation length {len(f.activations)} != "
                    f"muscle_names length {n}"
                )
        ts = [f.timestamp for f in self.frames]
        if any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
            raise ValueError("timestamps must be strictly monotonic")
        return self

    @property
    def num_frames(self) -> int:
        """Return the number of frames in the trajectory."""
        return len(self.frames)

    @property
    def duration(self) -> float:
        """Return the span in seconds between the first and last frame."""
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp


#: Current ``MotionMatchingResult`` schema version. v2 enforces the
#: payload-on-success invariant; v1 (legacy) documents predate it and
#: are migrated forward on load with the invariant relaxed.
MOTION_MATCHING_RESULT_SCHEMA_VERSION: int = 2


class MotionMatchingResult(StrictPhysicalModel):
    """Motion matching solver result."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request_id: str = Field(..., description="Associated request identifier")
    success: bool = Field(..., description="Whether matching succeeded")
    matched_trajectory: MotionTrajectory | None = Field(
        default=None, description="Matched joint trajectory"
    )
    torques: TorqueTrajectory | None = Field(
        default=None,
        description="Generalized joint torques (distinct from JointTrajectory)",
    )
    activations: MuscleActivationTrajectory | None = Field(
        default=None,
        description="Muscle activations in [0, 1] (distinct from JointTrajectory)",
    )
    error_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Error metrics (RMSE, max error, etc.)",
    )
    iterations: int | None = Field(default=None, description="Solver iterations")
    solve_time: float | None = Field(
        default=None, description="Solve time (seconds)", ge=0
    )
    message: str | None = Field(default=None, description="Status message")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )
    schema_version: int = Field(
        default=MOTION_MATCHING_RESULT_SCHEMA_VERSION,
        description=(
            "Document schema version. v1 (legacy) results predate the "
            "successful-payload invariant; v2 enforces it. Absent on "
            "legacy documents and migrated to 1 on load."
        ),
        ge=1,
    )

    @field_validator("solve_time")
    @classmethod
    def check_solve_time_finite(cls, v: float | None) -> float | None:
        """Reject a non-finite solve time."""
        if v is not None and not np.isfinite(v):
            raise ValueError("Solve time must be finite")
        return v

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_document(cls, data: Any, info: ValidationInfo) -> Any:
        """Migrate v1 (legacy) serialized documents forward.

        Legacy documents have no ``schema_version`` field. They are tagged
        as ``schema_version=1`` so the post-validator can recognize them
        and relax the payload-on-success invariant. In-process construction
        (where ``data`` is already a model instance, or where the caller
        explicitly sets ``schema_version``) is left untouched.
        """
        if (
            isinstance(data, dict)
            and "schema_version" not in data
            and info.mode == "json"
        ):
            # Shallow copy so we never mutate the caller's dict.
            data = {**data, "schema_version": 1}
        return data

    @model_validator(mode="after")
    def _invariant_has_payload_when_successful(self) -> MotionMatchingResult:
        """Successful results must carry at least one payload.

        trajectory, torques, muscle activations, or scalar error
        metrics. Failed results may carry only a message. Either
        ``torques`` or ``activations`` is sufficient — the two are not
        interchangeable.

        The invariant is relaxed for ``schema_version < 2`` (legacy
        documents) so that previously serialized successful results
        without a payload still load. Newly-created results default to
        the current schema version and are checked strictly.
        """
        if (
            self.success
            and self.schema_version >= MOTION_MATCHING_RESULT_SCHEMA_VERSION
        ):
            has_payload = (
                self.matched_trajectory is not None
                or self.torques is not None
                or self.activations is not None
                or bool(self.error_metrics)
            )
            if not has_payload:
                raise ValueError(
                    "Successful MotionMatchingResult must include at least one "
                    "of: matched_trajectory, torques, activations, error_metrics"
                )
        return self


# =============================================================================
# Serialization Helpers
# =============================================================================


def serialize_model(model: BaseModel) -> str:
    """Serialize a Pydantic model to JSON string."""
    return model.model_dump_json(indent=2)


def deserialize_model(json_str: str, model_class: type[BaseModel]) -> BaseModel:
    """Deserialize a JSON string to a Pydantic model."""
    return model_class.model_validate_json(json_str)


def save_model(model: BaseModel, path: str | Path) -> None:
    """Save a Pydantic model to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(serialize_model(model))


def load_model(json_path: str | Path, model_class: type) -> BaseModel:
    """Load a Pydantic model from a JSON file."""
    with open(json_path) as f:
        return deserialize_model(f.read(), model_class)


# =============================================================================
# Backward Compatibility Shims (Deprecated)
# =============================================================================
# These re-exports provide backward compatibility with existing code.
# New code should import directly from this module.


__all__ = [
    # Strict base
    "StrictPhysicalModel",
    # Core types
    "Calibration",
    "CameraIntrinsics",
    "CameraExtrinsics",
    # Keypoint types
    "Keypoint",
    "KeypointFrame",
    "KeypointSequence",
    # Marker types
    "Marker",
    "MarkerFrame",
    "MarkerTrajectory",
    "CanonicalObservationFrame",
    "CanonicalObservations",
    # Skeleton types
    "JointDef",
    "JointLimit",
    "SkeletonRig",
    # Joint state types
    "JointStateFrame",
    "JointTrajectory",
    # Torque + muscle-activation types
    "TorqueFrame",
    "TorqueTrajectory",
    "MuscleActivationFrame",
    "MuscleActivationTrajectory",
    # High-level types
    "MotionTrajectory",
    "MotionMatchingRequest",
    "MotionMatchingResult",
    "MOTION_MATCHING_RESULT_SCHEMA_VERSION",
    # Serialization
    "serialize_model",
    "deserialize_model",
    "save_model",
    "load_model",
]
