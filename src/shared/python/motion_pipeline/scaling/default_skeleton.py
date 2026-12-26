"""Default skeleton inference and keypoint-to-marker conversion for MotionPipeline."""

from __future__ import annotations

import math

from ..contracts import (
    JointDef,
    JointLimit,
    KeypointSequence,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    SkeletonRig,
)

_DEFAULT_ROOT_NAME = "root"
_FALLBACK_ROOT_NAME = "_pipeline_root"


def _require_finite_coord(value: object, label: str) -> float:
    """Validate that a coordinate is a finite real number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{label} must be a finite real number, got {type(value).__name__}"
        )
    coord = float(value)
    if not math.isfinite(coord):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return coord


def keypoints_to_marker_trajectory(sequence: KeypointSequence) -> MarkerTrajectory:
    """Convert a non-empty :class:`KeypointSequence` into a :class:`MarkerTrajectory`."""
    if not isinstance(sequence, KeypointSequence):
        raise TypeError(
            f"sequence must be a KeypointSequence, got {type(sequence).__name__}"
        )
    if not sequence.frames:
        raise ValueError("KeypointSequence must contain at least one frame")

    marker_frames: list[MarkerFrame] = []
    for frame in sequence.frames:
        used: set[str] = set()
        markers: dict[str, Marker] = {}
        for idx, kp in enumerate(frame.keypoints):
            if kp.confidence <= 0.0:
                continue  # not detected; the source adapters omit these too
            base = kp.name or f"{frame.schema_name.lower()}_{idx}"
            label = f"{base}_{idx}" if base in used else base
            used.add(label)
            x = _require_finite_coord(kp.x, f"{label}.x")
            y = _require_finite_coord(kp.y, f"{label}.y")
            z = 0.0 if kp.z is None else _require_finite_coord(kp.z, f"{label}.z")
            markers[label] = Marker(name=label, x=x, y=y, z=z)
        marker_frames.append(
            MarkerFrame(
                timestamp=frame.timestamp,
                markers=markers,
                frame_index=frame.frame_index,
            )
        )

    return MarkerTrajectory(
        id=f"{sequence.id}-markers",
        frames=marker_frames,
        calibration=sequence.calibration,
        metadata={
            **sequence.metadata,
            "source_schema": sequence.frames[0].schema_name,
            "converted_from": "KeypointSequence",
        },
    )


def build_default_skeleton(
    observations: MarkerTrajectory | KeypointSequence,
) -> SkeletonRig:
    """Build a root-anchored rig aligned to each marker's first observation.

    The joints only rotate, so this rig can't follow markers that move apart or
    travel; read the result's ``marker_fit`` before you use its angles or torques.
    """
    if isinstance(observations, KeypointSequence):
        marker_traj = keypoints_to_marker_trajectory(observations)
    elif isinstance(observations, MarkerTrajectory):
        marker_traj = observations
    else:
        raise TypeError(
            "observations must be a MarkerTrajectory or KeypointSequence, "
            f"got {type(observations).__name__}"
        )

    if not marker_traj.frames:
        raise ValueError("Cannot build default skeleton from empty trajectory")
    first_seen: dict[str, Marker] = {}
    for frame in marker_traj.frames:
        for name, marker in frame.markers.items():
            if not marker.occluded:
                first_seen.setdefault(name, marker)
    if not first_seen:
        raise ValueError("Cannot build default skeleton from empty marker frames")

    marker_names = list(first_seen)
    root_name = (
        _FALLBACK_ROOT_NAME
        if _DEFAULT_ROOT_NAME in first_seen
        else _DEFAULT_ROOT_NAME
    )
    limit_pi = JointLimit(lower=-math.pi, upper=math.pi)
    joints: dict[str, JointDef] = {
        root_name: JointDef(
            name=root_name,
            parent=None,
            children=marker_names,
            tpose_offset=[0.0, 0.0, 0.0],
            axes=["X", "Y", "Z"],
            limits=[limit_pi, limit_pi, limit_pi],
        )
    }
    for name, m in first_seen.items():
        offset = [
            _require_finite_coord(m.x, f"{name}.x"),
            _require_finite_coord(m.y, f"{name}.y"),
            _require_finite_coord(m.z, f"{name}.z"),
        ]
        joints[name] = JointDef(
            name=name,
            parent=root_name,
            children=[],
            tpose_offset=offset,
            axes=["Z"],
            limits=[limit_pi],
            semantic_label=name,
        )

    return SkeletonRig(
        id=f"{marker_traj.id}-default-rig",
        joints=joints,
        root_joint=root_name,
        metadata={
            "inferred_default": True,
            "source_id": observations.id,
            "marker_count": len(marker_names),
        },
    )
