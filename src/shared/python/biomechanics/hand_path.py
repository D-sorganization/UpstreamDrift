"""Hand midpoint paths measured from selected sites on a golf trajectory.

Positions are SI. The fixed stance frame has a rightward horizontal axis
from left to right foot and an explicit up axis. A translated view can
subtract the instantaneous waist site without rotating the frame.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from typing import TypeAlias

import numpy as np

from .golf_trajectory import Array, GolfTrajectory

Point: TypeAlias = tuple[float, float, float]
MaybePoint: TypeAlias = Point | None


@dataclass(frozen=True)
class HandMarkers:
    """Explicit site names. The two distal sites need not be joint centers."""

    left: str
    right: str
    left_foot: str
    right_foot: str
    waist: str
    upper: str
    head: str

    def __post_init__(self) -> None:
        """Disallow ambiguous anatomy and accidentally reusing a marker."""
        keys = astuple(self)
        if not all(isinstance(k, str) and k.strip() for k in keys) or len(
            set(keys)
        ) != len(keys):
            raise ValueError("Supply distinct, named positions for each site")


@dataclass(frozen=True)
class HandSample:
    """A native observation in metres, with elapsed time from the event."""

    index: int
    time_ms: float
    left: MaybePoint
    right: MaybePoint
    left_foot: MaybePoint
    right_foot: MaybePoint
    waist: MaybePoint
    upper: MaybePoint
    head: MaybePoint
    midpoint: MaybePoint
    reach_m: float | None


@dataclass(frozen=True)
class HandPath:
    """Stance-aligned positions and the provenance required to interpret them."""

    source: str
    calibration: str
    world: str
    sites: HandMarkers
    event: str
    event_index: int
    stance_index: int
    stance_width_m: float
    gap_ms: float
    samples: tuple[HandSample, ...]


def _stance(
    swing: GolfTrajectory, sites: HandMarkers, index: int
) -> tuple[Array, Array, float]:
    """Fix a right-handed orthonormal basis at a caller-selected observation."""
    left = swing.segments[sites.left_foot].positions[index]
    right = swing.segments[sites.right_foot].positions[index]
    up = swing.up_axis_world / np.linalg.norm(swing.up_axis_world)
    baseline = right - left
    horizontal = baseline - up * np.dot(baseline, up)
    width = float(np.linalg.norm(horizontal))
    if not np.isfinite(width) or width < 1e-6:
        raise ValueError("The stance needs two finite, horizontally separated feet")
    origin = (left + right) / 2
    head = swing.segments[sites.head].positions[index] - origin
    rise = float(np.dot(head, up))
    # An observed head must stand over the feet. NaN skips the comparison.
    if rise <= np.linalg.norm(head - rise * up):
        raise ValueError("Check the up axis: the head must stand above the feet")
    across = horizontal / width
    basis = np.column_stack((across, np.cross(up, across), up))
    return origin, basis, width


def _point(value: Array) -> MaybePoint:
    """Suppress incomplete points without inventing coordinates."""
    if not np.isfinite(value).all():
        return None
    return (float(value[0]), float(value[1]), float(value[2]))


def _sample(positions: Array, index: int, offset: float) -> HandSample:
    """Compute the midpoint only from a simultaneous bilateral observation."""
    left, right, lf, rf, waist, upper, head = positions
    center = (left + right) / 2
    distance = float(np.linalg.norm(center - waist))
    return HandSample(
        index,
        offset,
        _point(left),
        _point(right),
        _point(lf),
        _point(rf),
        _point(waist),
        _point(upper),
        _point(head),
        _point(center),
        distance if np.isfinite(distance) else None,
    )


def hand_path(
    swing: GolfTrajectory,
    sites: HandMarkers,
    *,
    stance_index: int,
    event_index: int,
    event: str,
    window_ms: tuple[float, float] = (-350, 100),
) -> HandPath:
    """Project observations once and keep the original, zero-based frame indices.

    Time zero and the frame used to set the stance are independent. A waist
    dropout cannot invalidate the world-frame midpoint. Intervals longer than
    1.5 times the median sample spacing must not be connected in the viewer.
    """
    start, end = window_ms
    if not np.isfinite(window_ms).all() or not start <= 0 <= end or start >= end:
        raise ValueError("Use an increasing finite window spanning the event")
    if not event.strip():
        raise ValueError("Name the shared event")
    for index in (stance_index, event_index):
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(swing.times)
        ):
            raise ValueError("Choose observed stance and event indices")
    names = astuple(sites)
    for name in names:
        if name not in swing.segments:
            raise ValueError(f"Missing site: {name}")
    origin, basis, width = _stance(swing, sites, stance_index)
    offsets = (swing.times - swing.times[event_index]) * 1000
    selected = np.flatnonzero((offsets >= start - 1e-9) & (offsets <= end + 1e-9))
    xyz = np.stack([swing.segments[name].positions[selected] for name in names], axis=1)
    positions = (xyz - origin) @ basis
    samples = tuple(
        _sample(np.asarray(points, dtype=np.float64), int(i), float(offsets[i]))
        for i, points in zip(selected, positions, strict=True)
    )
    return HandPath(
        swing.source,
        swing.calibration_id,
        swing.world_frame,
        sites,
        event,
        int(event_index),
        int(stance_index),
        width,
        float(np.median(np.diff(swing.times)) * 1500),
        samples,
    )
