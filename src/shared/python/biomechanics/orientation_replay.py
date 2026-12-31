"""Unsigned orientation change on a swing's native clock.

Compare a segment to itself at a chosen instant, optionally removing a
moving base first. Constant world and local frame rotations cancel. No
anatomical axis, turn direction or winding number is inferred.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .golf_trajectory import Array, GolfTrajectory

# Round-off allowance for subtracting timestamps in seconds and displaying ms.
_EPS_MS = 1e-9


@dataclass(frozen=True)
class OrientationView:
    """Select a segment in world coordinates or in a second segment's frame."""

    segment: str
    relative_to: str | None = None

    def __post_init__(self) -> None:
        """Reject blank or repeated frame names."""
        if not self.segment.strip() or (
            self.relative_to is not None
            and (not self.relative_to.strip() or self.relative_to == self.segment)
        ):
            raise ValueError("Use distinct, nonblank segment names")


@dataclass(frozen=True)
class OrientationTrace:
    """Observed sample times and shortest angles, with an explicit gap policy."""

    time_ms: tuple[float, ...]
    degrees: tuple[float | None, ...]
    anchor_ms: float | None
    max_gap_ms: float
    reason: str | None = None


def _nearest(times: Array, requested: float, tolerance: float) -> int | None:
    """Choose the earlier of two equidistant samples within half a cadence."""
    if requested < times[0] - _EPS_MS or requested > times[-1] + _EPS_MS:
        return None
    distance = np.abs(times - requested)
    minimum = distance.min()
    if minimum > tolerance + _EPS_MS:
        return None
    return int(np.flatnonzero(distance <= minimum + _EPS_MS)[0])


def _changes(frames: Array, pin: int) -> tuple[float | None, ...]:
    """Compute SO(3) distance, preserving missing samples at their own times."""
    valid = np.isfinite(frames).all(axis=(1, 2))
    differences = frames[valid] @ frames[pin].T
    values = np.full(len(frames), np.nan)
    values[valid] = np.degrees(Rotation.from_matrix(differences).magnitude())
    values[pin] = 0.0
    return tuple(float(v) if np.isfinite(v) else None for v in values)


def orientation_trace(
    swing: GolfTrajectory,
    view: OrientationView,
    event_index: int,
    *,
    anchor_ms: float = 0,
    window_ms: tuple[float, float] = (-250, 100),
) -> OrientationTrace:
    """Measure departure from an observed pose relative to an explicit event.

    Times and the requested pin are in milliseconds from the event. The pin
    must fall within the recorded window and within half the median sample
    interval of an observation. Missing frames are never substituted. The
    returned gap limit is for drawing continuous lines, not filling gaps.
    """
    if (
        isinstance(event_index, bool)
        or not isinstance(event_index, (int, np.integer))
        or not 0 <= event_index < len(swing.times)
    ):
        raise ValueError("Choose an observed event index")
    start, end = window_ms
    if (
        not np.isfinite([start, end, anchor_ms]).all()
        or not start <= 0 <= end
        or start >= end
        or not start <= anchor_ms <= end
    ):
        raise ValueError("A finite window must include both event and anchor")
    cadence = float(np.median(np.diff(swing.times)) * 1000)
    offsets = (swing.times - swing.times[event_index]) * 1000
    keep = (offsets >= start - _EPS_MS) & (offsets <= end + _EPS_MS)
    times = offsets[keep]
    clock = tuple(float(t) for t in times)
    max_gap = 1.5 * cadence

    def unavailable(reason: str) -> OrientationTrace:
        return OrientationTrace(clock, (None,) * len(clock), None, max_gap, reason)

    pin = _nearest(times, anchor_ms, cadence / 2)
    if pin is None:
        return unavailable("No observation near the requested anchor")
    for key in (view.segment, view.relative_to):
        if key is not None and key not in swing.segments:
            return unavailable(f"Missing segment: {key}")

    frames = swing.segments[view.segment].rotations[keep]
    if view.relative_to is not None:
        base = swing.segments[view.relative_to].rotations[keep]
        frames = base.transpose(0, 2, 1) @ frames
    if not np.isfinite(frames[pin]).all():
        return unavailable("Missing orientation at the anchor")
    return OrientationTrace(clock, _changes(frames, pin), clock[pin], max_gap)
