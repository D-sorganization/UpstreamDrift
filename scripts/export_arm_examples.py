"""Reproduce the two optical arm examples used by Compare Two Swings.

Run as python -m scripts.export_arm_examples driver (or iron) and redirect
stdout to a new JSON file. No user path or owner capture is accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.golf_trajectory import GolfMetrics, MetricChannel
from src.shared.python.motion_matching.tour_capture_contract import (
    capture_kind,
    load_tour_capture,
)
from src.shared.python.motion_matching.turn_receipt import capture_turn_inputs
from src.shared.python.pose_estimation.joint_angle_utils import compute_joint_angles
from src.shared.python.tour_baselines import SWING_EVENTS_DRIVER, SWING_EVENTS_IRON

Array: TypeAlias = NDArray[np.float64]
_ROOT = Path(__file__).resolve().parents[1]
_BASELINES = {"driver": SWING_EVENTS_DRIVER, "iron": SWING_EVENTS_IRON}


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
    labels = [prefix + name for name in ("ShoulderBack", "ElbowOut", "WristTop")]
    shoulder, elbow, wrist = (markers[key] for key in labels)
    return MetricChannel(
        marker_angles(shoulder, elbow, wrist),
        "rad",
        "Unsigned 3D included angle at the middle marker of " + " / ".join(labels),
        frame="marker triplet",
        label=side + " arm angle",
    )


def export_example(club: str) -> dict[str, Any]:
    """Build the local trace document from a verified repository capture, without positions."""
    if club not in _BASELINES:
        raise ValueError("Choose driver or iron")
    capture = load_tour_capture(_ROOT / "data" / f"C3D_TA_{club.title()}.c3d")
    if capture_kind(capture.source_sha256 or "") != club:
        raise ValueError("Capture identity does not match the requested example")
    inputs = capture_turn_inputs(capture)
    events = inputs.events
    indices = {
        "address": int(events.address_idx),
        "top": int(events.top_idx),
        "impact": int(events.impact_idx),
        "tour_baseline_impact": _BASELINES[club].impact.frame_index,
        "finish": int(events.finish_idx),
    }
    label = "Driver" if club == "driver" else "7-iron"
    report = GolfMetrics(
        times=inputs.t,
        channels={
            side[0].lower() + "_elbow": _arm(inputs.markers, side)
            for side in ("Right", "Left")
        },
        summaries={},
        unavailable={},
        events=indices,
        source=f"Tour Average · {label} · one optical trial at {capture.rate_hz:g} Hz",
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


def main() -> None:
    """Write one strict JSON document to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("club", choices=tuple(_BASELINES))
    args = parser.parse_args()
    print(json.dumps(export_example(args.club), allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
