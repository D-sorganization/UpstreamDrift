"""Motion capture pipeline package.

Public re-exports of the Canonical Intermediate Representation (CIR) types
and the source adapter framework. New code should import from this package
rather than from individual submodules where possible.
"""

from __future__ import annotations

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    CameraExtrinsics,
    CameraIntrinsics,
    JointDef,
    JointLimit,
    JointStateFrame,
    JointTrajectory,
    Keypoint,
    KeypointFrame,
    KeypointSequence,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    MotionMatchingRequest,
    MotionMatchingResult,
    MotionTrajectory,
    MuscleActivationFrame,
    MuscleActivationTrajectory,
    SkeletonRig,
    StrictPhysicalModel,
    TorqueFrame,
    TorqueTrajectory,
)

from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    THREEJS_YUP_FRAME,
    CoordinateFrameSpec,
    ViewerFrameState,
    infer_anatomical_axes,
    init_viewer_frame_state,
    resolve_coordinate_frame,
    verify_proper_rotation,
)

__all__ = [
    "CANONICAL_ZUP_FRAME",
    "Calibration",
    "CameraExtrinsics",
    "CameraIntrinsics",
    "CoordinateFrameSpec",
    "JointDef",
    "JointLimit",
    "JointStateFrame",
    "JointTrajectory",
    "Keypoint",
    "KeypointFrame",
    "KeypointSequence",
    "Marker",
    "MarkerFrame",
    "MarkerTrajectory",
    "MotionMatchingRequest",
    "MotionMatchingResult",
    "MotionTrajectory",
    "MuscleActivationFrame",
    "MuscleActivationTrajectory",
    "SkeletonRig",
    "StrictPhysicalModel",
    "THREEJS_YUP_FRAME",
    "TorqueFrame",
    "TorqueTrajectory",
    "ViewerFrameState",
    "infer_anatomical_axes",
    "init_viewer_frame_state",
    "resolve_coordinate_frame",
    "verify_proper_rotation",
]
