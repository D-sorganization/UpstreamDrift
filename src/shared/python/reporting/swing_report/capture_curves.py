"""Every reported quantity as one curve with its error slope (#17825).

The manifest's event values are read off these curves, so a plot and a table
can never disagree. ``slope`` is the first-order error in channel units per
radian of segment orientation error; multiply it by the declared limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from src.shared.python.anatomical_angles.wrist_release import WristRelease
from src.shared.python.biomechanics.conventions import (
    ORDER_CONVENTIONS,
    FunctionalSwingPlane,
    SegmentRotation,
    SequenceConvention,
    project_segment,
)
from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.biomechanics.x_factor_conventions import XFactorConvention

from .capture import SwingCapture

#: Proximal to distal. ``lead_upper_arm`` stands for the lead arm.
SEQUENCE_SEGMENTS: tuple[str, ...] = ("pelvis", "thorax", "lead_upper_arm", "club")
AXIAL_ROLL_SEGMENTS: tuple[str, ...] = ("lead_upper_arm", "lead_forearm", "club")
ARM_ROLES: tuple[str, ...] = ("lead", "trail")
WRIST_COMPONENTS: tuple[str, ...] = ("flexion", "ulnar_deviation", "pronation")
LONG_AXIS = (0.0, 1.0, 0.0)
_TINY = 1e-300


@dataclass(frozen=True)
class Curve:
    """Values and error slope at each capture frame; missing frames are NaN."""

    units: str
    values: Array
    slope: Array


def rate_error(times: Array) -> Array:
    """Rate error (1/s) per radian of orientation error, for each frame.

    Interior frames average two increments that share the middle orientation, so
    its error partly cancels; end frames use a single increment.
    """
    before, after = np.diff(times)[:-1], np.diff(times)[1:]
    ratio = np.maximum(after / before, before / after)
    gain = np.empty(len(times))
    gain[1:-1] = 2 * ratio / (before + after)
    gain[[0, -1]] = 2 / (times[1] - times[0]), 2 / (times[-1] - times[-2])
    return gain


def _middle_cosine(proximal: Array, distal: Array) -> Array:
    """Cosine of the middle ZXY angle, where the outer two lose precision."""
    sine = np.einsum("ni,ni->n", proximal[:, :, 2], distal[:, :, 1])
    return np.maximum(np.sqrt(np.clip(1 - sine**2, 0.0, 1.0)), _TINY)


def _degrees(units: str, values: Array, slope: Array) -> Curve:
    return Curve(units, np.rad2deg(values), np.rad2deg(slope))


def _segment_curves(
    capture: SwingCapture, plane: FunctionalSwingPlane
) -> dict[str, Curve]:
    """Sequence projections, and roll about the long axis of the arm and club."""
    gain = rate_error(capture.times_s)
    curves = {}
    for name in dict.fromkeys(SEQUENCE_SEGMENTS + AXIAL_ROLL_SEGMENTS):
        if name not in capture.rotations:
            continue
        segment = SegmentRotation(capture.rotations[name], np.array(LONG_AXIS))
        found = project_segment(capture.times_s, segment, plane)
        if name in SEQUENCE_SEGMENTS:
            for convention in ORDER_CONVENTIONS:
                curves[f"sequence_{convention.value}_{name}"] = _degrees(
                    "deg/s", found.series(convention), gain
                )
        if name in AXIAL_ROLL_SEGMENTS:
            # The long axis turns too, which adds the segment's own speed.
            curves[f"axial_roll_{name}"] = _degrees(
                "deg/s",
                found.series(SequenceConvention.AXIAL_ROLL),
                gain + found.series(SequenceConvention.NORM),
            )
    return curves


def _x_factor_curves(
    capture: SwingCapture, x_factor_deg: Mapping[XFactorConvention, Array]
) -> dict[str, Curve]:
    if not x_factor_deg:
        return {}
    pelvis, thorax = capture.rotations["pelvis"], capture.rotations["thorax"]
    # A steep lateral axis has a short horizontal shadow, which magnifies error.
    shadows = [
        np.maximum(np.linalg.norm(r[:, :2, 2], axis=1), _TINY) for r in (pelvis, thorax)
    ]
    slopes = {
        XFactorConvention.HORIZONTAL_PROJECTION: 1 / shadows[0] + 1 / shadows[1],
        XFactorConvention.CARDAN_AXIAL: 2 / _middle_cosine(pelvis, thorax),
    }
    return {
        f"x_factor_{convention.value}": Curve(
            "deg", values, np.rad2deg(slopes[convention])
        )
        for convention, values in x_factor_deg.items()
    }


def _arm_curves(
    role: str, arm: WristRelease, rotations: tuple[Array, Array, Array], gain: Array
) -> dict[str, Curve]:
    """Angles, rates and helical rate from humerus, forearm and hand rotations."""
    humerus, forearm, hand = rotations
    wrist = 1 / _middle_cosine(forearm, hand)
    elbow = 1 / _middle_cosine(humerus, forearm)
    helical = arm.helical_rate_rad_s
    components = {
        "flexion": (arm.flexion_rad, arm.flexion_rate_rad_s, wrist, helical),
        "ulnar_deviation": (
            arm.ulnar_deviation_rad,
            arm.ulnar_deviation_rate_rad_s,
            np.ones(len(gain)),
            helical,
        ),
        "pronation": (
            arm.pronation_rad,
            arm.pronation_rate_rad_s,
            elbow,
            np.abs(arm.pronation_rate_rad_s),
        ),
    }
    curves = {
        f"{role}_helical_rate": _degrees("deg/s", helical, 2 * gain),
    }
    for name, (angle, rate, scale, turning) in components.items():
        curves[f"{role}_{name}"] = _degrees("deg", angle, 2 * scale)
        # Rate error plus the turn of the joint axes the rate is read on.
        curves[f"{role}_{name}_rate"] = _degrees(
            "deg/s", rate, scale * (2 * gain + 2 * scale * turning)
        )
    return curves


def arm_rotations(capture: SwingCapture, role: str) -> tuple[Array, Array, Array]:
    """Humerus, forearm and hand rotations of one arm; an absent one is NaN."""
    absent = np.full((len(capture.times_s), 3, 3), np.nan)
    upper, fore, hand = (
        capture.rotations.get(f"{role}_{part}", absent)
        for part in ("upper_arm", "forearm", "hand")
    )
    return upper, fore, hand


def capture_curves(
    capture: SwingCapture,
    plane: FunctionalSwingPlane,
    x_factor_deg: Mapping[XFactorConvention, Array],
    wrists: Mapping[str, WristRelease],
) -> Mapping[str, Curve]:
    """Return every curve of one capture, keyed like the manifest's metrics.

    An event metric is named ``<curve>_<event>``. A segment that was not
    captured has no sequence or roll curve; a missing arm segment gives NaN.
    """
    gain = rate_error(capture.times_s)
    curves = _segment_curves(capture, plane) | _x_factor_curves(capture, x_factor_deg)
    for role, arm in wrists.items():
        curves |= _arm_curves(role, arm, arm_rotations(capture, role), gain)
    return MappingProxyType(curves)
