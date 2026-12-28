"""Common-support comparison of angular velocities in one laboratory frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .golf_trajectory import Array, GolfTrajectory, angular_velocity


@dataclass(frozen=True, slots=True)
class DirectionSample:
    """One native sample. Nulls distinguish withheld information from zero."""

    index: int
    time_ms: float
    first_dps: float | None = None
    second_dps: float | None = None
    relative_dps: float | None = None
    speed_gap_dps: float | None = None
    angle_deg: float | None = None


def _sample(
    index: int, offset: float, first: Array, second: Array, floor_dps: float
) -> DirectionSample:
    """Compare simultaneous world rates, suppressing ill-defined directions."""
    a = float(np.linalg.norm(first))
    b = float(np.linalg.norm(second))
    relative = float(np.linalg.norm(second - first))
    if not all(math.isfinite(v) for v in (a, b, relative)):
        return DirectionSample(index, offset)
    angle = None
    if min(a, b) > 1e-9 and min(a, b) >= floor_dps:
        u, v = first / a, second / b
        angle = math.degrees(
            math.atan2(float(np.linalg.norm(np.cross(u, v))), float(u @ v))
        )
    return DirectionSample(index, offset, a, b, relative, abs(a - b), angle)


def direction_samples(
    swing: GolfTrajectory,
    pair: tuple[str, str],
    anchor: int,
    *,
    max_step_ms: float,
    floor_dps: float = 0.0,
) -> tuple[DirectionSample, ...]:
    """Measure rotation directions and speed gaps on the original clock.

    Both segments need three consecutive resolved observations around each
    sample. Require each adjacent interval to fit the caller's capture budget.
    Use the same world basis for subtraction. A constant local mounting change
    cancels in each spatial increment. Rotations must resolve below pi per step.
    The caller chooses the event and the minimum speed for an angle in deg/s.
    """
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or pair[0] == pair[1]
        or any(name not in swing.segments for name in pair)
    ):
        raise ValueError("Select two different segments in the same trial")
    if (
        isinstance(anchor, bool)
        or not isinstance(anchor, (int, np.integer))
        or not 0 <= anchor < len(swing.times)
    ):
        raise ValueError("Anchor must be a valid sample index")
    if (
        isinstance(max_step_ms, (bool, np.bool_))
        or isinstance(floor_dps, (bool, np.bool_))
        or not math.isfinite(max_step_ms)
        or max_step_ms <= 0
        or not math.isfinite(floor_dps)
        or floor_dps < 0
    ):
        raise ValueError(
            "Specify a finite positive step limit and nonnegative speed floor"
        )

    clock = swing.times
    poses = [swing.segments[name].rotations for name in pair]
    rates = [np.rad2deg(angular_velocity(clock, r)) for r in poses]
    present = np.isfinite(np.stack(poses)).all(axis=(0, 2, 3))
    present = np.asarray(present, dtype=bool)
    short = np.diff(clock) * 1000 <= max_step_ms + 1e-9
    supported = np.zeros(len(clock), dtype=bool)
    supported[1:-1] = (
        present[:-2] & present[1:-1] & present[2:] & short[:-1] & short[1:]
    )
    result = []
    for index, time in enumerate(clock):
        offset = float((time - clock[anchor]) * 1000)
        row = (
            _sample(index, offset, rates[0][index], rates[1][index], floor_dps)
            if supported[index]
            else DirectionSample(index, offset)
        )
        result.append(row)
    return tuple(result)
