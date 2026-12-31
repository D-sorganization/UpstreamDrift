"""Arm scale from a capture's shoulder, elbow and wrist marker distances (#15258).

The three markers sit on the skin outside the joints they name, so the
marker-to-marker distance is longer than the joint-to-joint length a model
needs. The geometry assumed here, every offset a setting:

* the shoulder marker sits ``shoulder_marker_above_joint_m`` beyond the
  shoulder joint centre along the upper arm's line;
* the elbow marker sits ``elbow_marker_from_joint_m`` to the side of the elbow
  joint centre, at right angles to both arm segments;
* the wrist marker sits ``wrist_marker_from_joint_m`` off the wrist joint
  centre, at right angles to the forearm and to the elbow marker's offset.

With one wrist marker on each forearm the capture cannot fix these offsets
itself, so the result carries the range the scale takes when each offset is
wrong by ``offset_doubt_m``. This is an estimate with stated assumptions, not
a measurement of the joint centres.

#15296 corrected two defects of the first version: each side is now sized
over its own valid frames, because the driver capture loses the trail
acromion marker outside the last 128 of 654 frames and one shared window
throttled the lead arm to it; and the upper arm and forearm scales are
reported apart, because the marker chords ask for a separate forearm scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.anthropometry import segment_parameters

Array = NDArray[np.float64]
SIDES = ("L", "R")


@dataclass(frozen=True)
class ArmMarkerSettings:
    """Marker names (without the ``L``/``R`` prefix) and skin-to-joint offsets."""

    shoulder_marker: str = "ShoulderTop"
    elbow_marker: str = "ElbowOut"
    wrist_marker: str = "WristTop"
    shoulder_marker_above_joint_m: float = 0.04
    elbow_marker_from_joint_m: float = 0.035
    wrist_marker_from_joint_m: float = 0.025
    #: How far each offset may be wrong; sets ``ArmSizing.arm_scale_range``.
    offset_doubt_m: float = 0.015

    def __post_init__(self) -> None:
        offsets = (
            self.shoulder_marker_above_joint_m,
            self.elbow_marker_from_joint_m,
            self.wrist_marker_from_joint_m,
            self.offset_doubt_m,
        )
        if any(not np.isfinite(v) or v < 0.0 for v in offsets):
            raise ValueError("every marker offset must be finite and non-negative")


@dataclass(frozen=True)
class ArmSizing:
    """Joint-to-joint arm lengths, per-segment scales and marker spread per side.

    Every ``L``/``R``-keyed field is estimated over that side's own valid
    marker frames (``frames_used``). ``marker_spread_m`` is the standard
    deviation over those frames of each marker distance (upper arm, forearm):
    a large value means the markers do not ride one rigid segment pair.
    """

    upper_arm_m: dict[str, float]
    forearm_m: dict[str, float]
    upper_arm_scale: dict[str, float]
    forearm_scale: dict[str, float]
    arm_scale: float
    arm_scale_range: tuple[float, float]
    marker_spread_m: dict[str, tuple[float, float]]
    frames_used: dict[str, int]

    def segment_scale_settings(self) -> dict[str, float]:
        """The ``upper_arm_scale`` and ``forearm_scale`` subject settings.

        Each is the mean of the two sides, as in ``arm_scale``: a subject has
        one length per segment for both arms, so a left-right difference stays
        in the per-side errors of ``evaluate_arm_sizing_against_preset``.
        """
        return {
            "upper_arm_scale": sum(self.upper_arm_scale.values()) / len(SIDES),
            "forearm_scale": sum(self.forearm_scale.values()) / len(SIDES),
        }


def _lengths(
    upper_d: float, fore_d: float, s: ArmMarkerSettings
) -> tuple[float, float]:
    elbow, wrist = s.elbow_marker_from_joint_m, s.wrist_marker_from_joint_m
    upper_sq = upper_d**2 - elbow**2
    fore_sq = fore_d**2 - elbow**2 - wrist**2
    if upper_sq <= 0.0 or fore_sq <= 0.0:
        raise ValueError("a marker offset is longer than the marker distance")
    return float(np.sqrt(upper_sq)) - s.shoulder_marker_above_joint_m, float(
        np.sqrt(fore_sq)
    )


def _scale_range(
    distances: dict[str, tuple[float, float]], s: ArmMarkerSettings, reference: float
) -> tuple[float, float]:
    names = (
        "shoulder_marker_above_joint_m",
        "elbow_marker_from_joint_m",
        "wrist_marker_from_joint_m",
    )
    scales = []
    for signs in product((-1.0, 1.0), repeat=len(names)):
        moved = replace(
            s,
            **{
                name: max(0.0, getattr(s, name) + sign * s.offset_doubt_m)
                for name, sign in zip(names, signs, strict=True)
            },
        )
        total = sum(sum(_lengths(*distances[side], moved)) for side in SIDES)
        scales.append(total / (len(SIDES) * reference))
    return min(scales), max(scales)


def arm_marker_columns(
    points: Array,
    mask: NDArray[np.bool_],
    labels: Sequence[str],
    settings: ArmMarkerSettings,
) -> dict[str, NDArray[np.intp]]:
    """Shoulder, elbow and wrist marker columns per side, in that order.

    Preconditions: ``points`` is ``(frames, markers, 3)`` and ``mask``
    ``(frames, markers)`` in ``labels`` order, and the six arm markers are
    present (``ValueError`` otherwise).
    """
    if points.shape != (*mask.shape, 3) or mask.shape[1:] != (len(labels),):
        raise ValueError("points, valid and labels disagree in shape")
    s = settings
    trio = {
        side: [side + n for n in (s.shoulder_marker, s.elbow_marker, s.wrist_marker)]
        for side in SIDES
    }
    missing = [name for names in trio.values() for name in names if name not in labels]
    if missing:
        raise ValueError(f"capture lacks arm markers: {missing}")
    order = list(labels)
    return {
        side: np.array([order.index(name) for name in trio[side]], dtype=np.intp)
        for side in SIDES
    }


def arm_scale_from_markers(
    points_m: Array,
    valid: NDArray[np.bool_],
    labels: Sequence[str],
    stature_m: float,
    mass_kg: float,
    settings: ArmMarkerSettings | None = None,
) -> ArmSizing:
    """Arm scales against de Leva, upper arm and forearm apart, from markers.

    Each side uses the median distance over the frames where that side's
    three markers are valid; the two sides keep separate windows so a marker
    lost on one arm does not shorten the other arm's data (#15296).
    Preconditions: ``points_m`` is ``(frames, markers, 3)`` and ``valid``
    ``(frames, markers)`` in ``labels`` order; the six arm markers are
    present; every side has at least one valid frame (``ValueError``
    otherwise). Postcondition: ``arm_scale`` lies inside ``arm_scale_range``.
    """
    s = settings or ArmMarkerSettings()
    points, mask = np.asarray(points_m, dtype=float), np.asarray(valid, dtype=bool)
    columns = arm_marker_columns(points, mask, labels, s)
    distances: dict[str, tuple[float, float]] = {}
    frames_used: dict[str, int] = {}
    spread: dict[str, tuple[float, float]] = {}
    for side in SIDES:
        cols = columns[side]
        frames = mask[:, cols].all(axis=1)
        if not frames.any():
            raise ValueError(f"no frame has the {side} arm markers valid")
        arm = points[frames][:, cols]
        upper_d = np.linalg.norm(arm[:, 0] - arm[:, 1], axis=-1)
        fore_d = np.linalg.norm(arm[:, 1] - arm[:, 2], axis=-1)
        distances[side] = (float(np.median(upper_d)), float(np.median(fore_d)))
        frames_used[side] = int(frames.sum())
        spread[side] = (float(upper_d.std()), float(fore_d.std()))
    length = {
        name: segment_parameters(stature_m, mass_kg, name).length_m
        for name in ("upper_arm", "forearm")
    }
    reference = length["upper_arm"] + length["forearm"]
    lengths = {side: _lengths(*distances[side], s) for side in SIDES}
    return ArmSizing(
        upper_arm_m={side: lengths[side][0] for side in SIDES},
        forearm_m={side: lengths[side][1] for side in SIDES},
        upper_arm_scale={
            side: lengths[side][0] / length["upper_arm"] for side in SIDES
        },
        forearm_scale={side: lengths[side][1] / length["forearm"] for side in SIDES},
        arm_scale=sum(sum(pair) for pair in lengths.values())
        / (len(SIDES) * reference),
        arm_scale_range=_scale_range(distances, s, reference),
        marker_spread_m=spread,
        frames_used=frames_used,
    )
