"""Wrist angles derived from RW3 digitized landmarks (#18583).

RW3 captures hold no wrist-angle channel and no forearm sensor. The forearm
axis is drawn from the elbow landmarks (upper-arm sensor) to the wrist
landmarks (hand sensor), so every angle is derived and forearm rotation is
inferred. Convention, assumptions and limits: docs/motion_pipeline/rw3_wrist.md.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .rw3_wrist import WristSeries, _basis, _unit, decompose_wrist
from .wrist import SIDE_SIGN, check_side
from .wrist_rom import wrist_array

if TYPE_CHECKING:
    from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

Array = NDArray[np.float64]
Pose = tuple[Array, Array]
"""Sensor positions (N, 3) in metres and rotations (N, 3, 3), axes as columns."""


@dataclass(frozen=True)
class DerivedWrist:
    """Derived angles plus the elbow-to-wrist distance of each sample.

    The distance is not used to compute any angle. Its spread over a capture is
    a check of the landmark reading that the calculation does not fit.
    """

    series: WristSeries
    forearm_length_m: tuple[float, ...]
    source: Literal["derived_from_digitized_landmarks"] = field(
        default="derived_from_digitized_landmarks", init=False
    )


def _place(pose: Pose, local_m: Array) -> Array:
    """World positions (N, K, 3) of K sensor-fixed points."""
    position = wrist_array(pose[0], "sensor positions")
    rotation = wrist_array(pose[1], "sensor rotations")
    if position.ndim != 2 or rotation.shape != (len(position), 3, 3):
        raise ValueError("Expected (N, 3) positions and (N, 3, 3) rotations")
    return position[:, None] + local_m @ np.swapaxes(rotation, 1, 2)


def derived_wrist(
    arm_pose: Pose,
    hand_pose: Pose,
    side: str,
    landmarks_m: tuple[object, object],
    *,
    neutral_rad: float,
    epicondylar_rad: float,
) -> DerivedWrist:
    """Derive one wrist from upper-arm and hand sensor poses.

    ``landmarks_m`` holds sensor-local metres: upper arm rows ``ELa, ELb`` and
    hand rows ``WRa, WRb, MCa, MCb``, where ``a`` is on the radial side.
    Raises ``ValueError`` for wrong shapes, non-finite or coincident points.
    """
    sign = SIDE_SIGN[check_side(side)][1]
    arm = wrist_array(landmarks_m[0], "elbow landmarks")
    hand = wrist_array(landmarks_m[1], "hand landmarks")
    if arm.shape != (2, 3) or hand.shape != (4, 3):
        raise ValueError("Expected two elbow and four hand landmarks")
    elbows = _place(arm_pose, arm)
    hands = _place(hand_pose, hand)
    if len(elbows) != len(hands):
        raise ValueError("Expected paired arm and hand samples")
    wrist, knuckle = hands[:, :2].mean(axis=1), hands[:, 2:].mean(axis=1)
    forearm_axis = elbows.mean(axis=1) - wrist
    forearm = _basis(forearm_axis, sign * (elbows[:, 0] - elbows[:, 1]))
    transverse = _unit(hands[:, 0] - hands[:, 1]) + _unit(hands[:, 2] - hands[:, 3])
    series = decompose_wrist(
        forearm,
        _basis(wrist - knuckle, sign * transverse),
        side,
        neutral_rad=neutral_rad,
        epicondylar_rad=epicondylar_rad,
    )
    return DerivedWrist(series, tuple(np.linalg.norm(forearm_axis, axis=1).tolist()))


def rw3_derived_wrist(
    stream: "RW3Trajectory",
    side: str,
    points_m: Mapping[str, object],
    *,
    neutral_rad: float,
    epicondylar_rad: float,
) -> DerivedWrist:
    """Derive one side from a loaded capture and ``load_digitize_points`` output."""
    prefix = check_side(side)
    arm, hand = prefix + "UprArm", prefix + "Hand"

    def pose(name: str) -> Pose:
        try:
            markers = [frame.markers[name] for frame in stream.frames]
            rotations = [row[name] for row in stream.rotations]
        except KeyError as exc:
            raise ValueError("Missing segment") from exc
        if any(m.occluded for m in markers):
            raise ValueError("Cannot infer through occlusion")
        return (
            np.asarray([(m.x, m.y, m.z) for m in markers], dtype=float),
            np.asarray(rotations, dtype=float),
        )

    if arm not in points_m or hand not in points_m:
        raise ValueError("Missing digitized landmarks")
    return derived_wrist(
        pose(arm),
        pose(hand),
        side,
        (points_m[arm], points_m[hand]),
        neutral_rad=neutral_rad,
        epicondylar_rad=epicondylar_rad,
    )


def wrist_difference_rms(
    reference: WristSeries, estimate: WristSeries
) -> tuple[float, float, float]:
    """RMS wrapped difference (radians) of flexion, deviation and pronation.

    Samples with an undefined angle in either series are left out of that
    channel. A channel with no shared sample is rejected.
    """
    if reference.side != estimate.side or len(reference.samples) != len(
        estimate.samples
    ):
        raise ValueError("Expected the same side and sample count")
    result = []
    for channel in range(3):
        squares = [
            math.remainder(a - b, 2 * math.pi) ** 2
            for x, y in zip(reference.samples, estimate.samples, strict=True)
            if (a := x.angles_rad[channel]) is not None
            and (b := y.angles_rad[channel]) is not None
        ]
        if not squares:
            raise ValueError("No shared samples to compare")
        result.append(math.sqrt(sum(squares) / len(squares)))
    return result[0], result[1], result[2]
