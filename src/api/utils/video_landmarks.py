"""JSON-safe image observations for the video preview. No detector imports."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from src.shared.python.pose_estimation.interface import PoseEstimationResult
    from src.shared.python.pose_estimation.registry import EstimatorInfo


def detection_fields(
    pose: PoseEstimationResult, estimator: EstimatorInfo
) -> dict[str, Any]:
    """Preserve finite detector vectors and radians without inferring confidence.

    Off-screen XY can be valid. Missing or invalid confidence stays absent.
    Never infer a coordinate system from the magnitude of a point.
    """
    points: dict[str, list[float]] = {}
    scores: dict[str, float] = {}
    supplied = getattr(pose, "raw_confidences", None) or {}
    for name, raw in (pose.raw_keypoints or {}).items():
        point = np.asarray(raw, dtype=float)
        if point.ndim != 1 or point.size < 2 or not np.isfinite(point).all():
            continue
        points[name] = point.tolist()
        score = supplied.get(name)
        if score is None and estimator.third_is_score and point.size > 2:
            score = point[2]
        if score is not None and 0 <= score <= 1:
            scores[name] = float(score)

    return {
        "coordinate_system": estimator.coordinate_system,
        "keypoints": points,
        "keypoint_confidence": scores,
        "joint_angles": {
            name: float(value)
            for name, value in pose.joint_angles.items()
            if math.isfinite(value)
        },
    }
