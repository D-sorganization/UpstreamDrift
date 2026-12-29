"""Default skeleton inference and keypoint-to-marker conversion for MotionPipeline."""

from __future__ import annotations

import math

from ..contracts import (
    JointDef,
    JointLimit,
    Keypoint,
    KeypointSequence,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    SkeletonRig,
)
from .body_models import BODY_MODELS, PELVIS, BodyModel, build_body_model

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


def _detector_names(schema: str) -> dict[int, str]:
    """Use the same detector order as the pose and multi-camera adapters."""
    if schema == "COCO_17":
        from src.shared.python.pose_estimation.rtmpose_onnx_estimator import (
            COCO17_KEYPOINTS,
        )

        return dict(enumerate(COCO17_KEYPOINTS))
    from ..sources.pose2sim_adapter import (
        BODY_25_KEYPOINT_MAP,
        MEDIAPIPE_33_LANDMARK_MAP,
    )

    if schema in {"BODY_25", "OpenPose_25"}:
        return BODY_25_KEYPOINT_MAP
    if schema == "MediaPipe_33":
        return MEDIAPIPE_33_LANDMARK_MAP
    return {}


def keypoints_to_marker_trajectory(
    sequence: KeypointSequence, rig: SkeletonRig | None = None
) -> MarkerTrajectory:
    """Name detector points for inference, retaining index labels for supplied rigs."""
    if not isinstance(sequence, KeypointSequence):
        raise TypeError(
            f"sequence must be a KeypointSequence, got {type(sequence).__name__}"
        )
    if not sequence.frames:
        raise ValueError("KeypointSequence must contain at least one frame")

    names: dict[int, str] = {}
    if rig is None or rig.metadata.get("inferred_default"):
        names = _detector_names(sequence.frames[0].schema_name)
    # A shortened list may have lost arbitrary indices during ingestion.
    # Keep a single label convention throughout the recording.
    if names and any(len(frame.keypoints) != len(names) for frame in sequence.frames):
        names = {}
    marker_frames: list[MarkerFrame] = []
    for frame in sequence.frames:
        markers: dict[str, Marker] = {}
        for idx, kp in enumerate(frame.keypoints):
            if Keypoint.check_confidence(kp.confidence) == 0:
                continue  # not detected; the source adapters omit these too
            base = kp.name or names.get(idx) or f"{frame.schema_name.lower()}_{idx}"
            label = f"{base}_{idx}" if base in markers else base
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


def _has_positive_bone_lengths(rig: SkeletonRig, model: BodyModel) -> bool:
    """Require strictly positive, finite bone lengths for anatomical segments."""
    has_bone = False
    for name, joint in rig.joints.items():
        if joint.parent is None:
            continue
        if name == "mid_hip" and joint.parent == PELVIS:
            continue
        if name in model.centres and model.centres[name] == model.centres.get(
            joint.parent
        ):
            continue
        length = math.hypot(*joint.tpose_offset)
        if not math.isfinite(length) or length <= 0.0:
            return False
        has_bone = True
    return has_bone


def _articulated_rig(
    trajectory: MarkerTrajectory, observed: set[str]
) -> SkeletonRig | None:
    """Use a single neutral pose so offsets never mix different capture times."""
    metadata = trajectory.metadata
    for key in ("source_schema", "marker_set_name", "source_marker_set", "schema"):
        if key in metadata:
            schema = metadata[key]
            if not isinstance(schema, str) or not schema.strip():
                raise ValueError(f"Invalid marker schema in {key}")
            schema = schema.strip()
            break
    else:
        schema = "plug-in-gait"
        if not observed.issuperset(BODY_MODELS[schema].centres[PELVIS]):
            return None
    model = BODY_MODELS.get(schema.lower())
    if model is None:
        return None

    # Keep the generic rig if a frame would lose its only IK targets.
    modelled = observed.intersection(model.parents)
    for frame in trajectory.frames:
        if not any(
            name in modelled and not marker.occluded
            for name, marker in frame.markers.items()
        ):
            return None
    required = modelled.union(model.centres[PELVIS])
    for index, frame in enumerate(trajectory.frames):
        if not all(
            name in frame.markers and not frame.markers[name].occluded
            for name in required
        ):
            continue
        reference = trajectory.model_copy(update={"frames": [frame]})
        rig = build_body_model(reference, schema)
        if not _has_positive_bone_lengths(rig, model):
            continue
        rig.metadata.update(
            reference_frame=index,
            unmodelled_markers=sorted(observed.difference(model.parents)),
        )
        return rig
    return None


def build_default_skeleton(
    observations: MarkerTrajectory | KeypointSequence,
) -> SkeletonRig:
    """Infer a schema-specific rig, falling back to first-seen marker offsets.

    Both models have fixed roots. Check ``marker_fit`` before using a result.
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

    provenance = {
        "inferred_default": True,
        "source_id": observations.id,
        "marker_count": len(first_seen),
    }
    rig = _articulated_rig(marker_traj, set(first_seen))
    if rig is not None:
        rig.metadata.update(provenance)
        return rig

    marker_names = list(first_seen)
    root_name = (
        _FALLBACK_ROOT_NAME if _DEFAULT_ROOT_NAME in first_seen else _DEFAULT_ROOT_NAME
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
        metadata=provenance,
    )
