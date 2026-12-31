"""The common measured-marker definition for local and bundled optical comparisons."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel
from src.shared.python.pose_estimation.joint_angle_utils import compute_joint_angles

Array: TypeAlias = NDArray[np.float64]
SIDES = ("Right", "Left")
SITES = ("ShoulderBack", "ElbowOut", "WristTop")
ARM_LABELS = tuple(side[0] + site for side in SIDES for site in SITES)


def marker_angles(shoulder: Array, elbow: Array, wrist: Array) -> Array:
    """Return included angles in radians, preserving missing or collapsed rays as NaN."""
    if (
        shoulder.ndim != 2
        or shoulder.shape[1] != 3
        or not (shoulder.shape == elbow.shape == wrist.shape)
    ):
        raise ValueError("Expected matching (samples, 3) marker positions")
    angles = np.full(len(shoulder), np.nan)
    # The canonical joint utility measures the unsigned interior angle. Either
    # side uses the same triplet geometry, with the middle point as the vertex.
    keys = ("right_shoulder", "right_elbow", "right_wrist")
    for index, points in enumerate(zip(shoulder, elbow, wrist, strict=True)):
        if np.isfinite(points).all():
            result = compute_joint_angles(dict(zip(keys, points, strict=True)))
            angles[index] = result.get("right_elbow_flexion", np.nan)
    return angles


def _arm(markers: dict[str, Array], side: str) -> MetricChannel:
    prefix = side[0]
    labels = [prefix + name for name in SITES]
    shoulder, elbow, wrist = (markers[key] for key in labels)
    return MetricChannel(
        marker_angles(shoulder, elbow, wrist),
        "rad",
        "Unsigned 3D included angle at the middle marker of " + " / ".join(labels),
        frame="marker triplet",
        label=side + " arm angle",
    )


def arm_report(
    times: Array, markers: dict[str, Array], indices: dict[str, int], source: str
) -> dict[str, Any]:
    """Serialize two scalar channels in degrees. Input positions are in the native Z-up frame."""
    report = GolfMetrics(
        times=times,
        channels={side[0].lower() + "_elbow": _arm(markers, side) for side in SIDES},
        summaries={},
        unavailable={},
        events=indices,
        source=source,
        calibration_id="unavailable",
        world_frame="native capture Z up",
    ).to_dict()
    # Keep SI until the presentation boundary. Preserve nulls from to_dict.
    for channel in report["channels"].values():
        channel["unit"] = "deg"
        channel["values"] = [
            None if v is None else float(np.rad2deg(v)) for v in channel["values"]
        ]
    # Use the GolfMetrics wire shape. Its default calibrated segment convention
    # would mislabel these uncorrected marker readings.
    report["provenance"]["convention"] = (
        "3D surface marker angles in degrees, straight = 180°"
    )
    return report
