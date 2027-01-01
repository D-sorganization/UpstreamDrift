"""Shared geometry for the shaft-fit cameras, independent of Blender or NumPy.

Use the measured chain columns from club_fitting.shaft_shape.ShaftShape.points_m
and the corresponding rigid grip pose in the same sample. The twin preserves
the chain's arc length. Neither visual channel magnifies displacement.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

Vec = tuple[float, ...]
Line = tuple[Vec, ...]
EVENTS = ("peak_load", "reversal", "first_contact")


def _finite(x: float) -> bool:
    return type(x) in (int, float) and abs(x) <= 1e6


def _vector(point: Vec) -> None:
    if type(point) is not tuple or len(point) != 3 or not all(map(_finite, point)):
        raise ValueError("Expected a finite XYZ tuple")


def _move(a: Vec, b: Vec, scale: float) -> Vec:
    return tuple(x + scale * y for x, y in zip(a, b, strict=True))


def _between(a: Vec, b: Vec, fraction: float) -> Vec:
    if fraction == 0:
        return a
    if fraction == 1:
        return b
    return tuple(x + fraction * (y - x) for x, y in zip(a, b, strict=True))


@dataclass(frozen=True, slots=True)
class GripPose:
    """Live position in metres and orthonormal along, lead and toe-down axes."""

    grip_m: Vec
    shaft_axis: Vec
    lead_axis: Vec
    droop_axis: Vec

    def __post_init__(self) -> None:
        _vector(self.grip_m)
        axes = self.shaft_axis, self.lead_axis, self.droop_axis
        for i, axis in enumerate(axes):
            _vector(axis)
            for j, other in enumerate(axes[: i + 1]):
                dot = math.fsum(x * y for x, y in zip(axis, other, strict=True))
                if abs(dot - int(i == j)) > 1e-6:
                    raise ValueError("Expected an orthonormal grip basis")


@dataclass(frozen=True, slots=True)
class ShaftFrame:
    """Grip-relative chain in metres. Positive lead is forward, droop toe-down."""

    points_m: Line
    closure_deg: float
    event: str | None = None

    def __post_init__(self) -> None:
        if type(self.points_m) is not tuple or len(self.points_m) < 2:
            raise ValueError("Expected at least two shaft samples")
        for point in self.points_m:
            _vector(point)
        if self.points_m[0] != (0, 0, 0) or any(
            a[0] >= b[0] for a, b in pairwise(self.points_m)
        ):
            raise ValueError("Shaft must advance from the grip to the tip")
        if not _finite(self.closure_deg) or abs(self.closure_deg) > 180:
            raise ValueError("Expected a signed closure angle in degrees")
        if self.event is not None and self.event not in EVENTS:
            raise ValueError("Unknown shaft event")


@dataclass(frozen=True, slots=True)
class RibbonPatch:
    view: Literal["FO", "DTL"]
    corners_m: Line
    tone: Literal["amber", "teal"]
    alpha: float


@dataclass(frozen=True, slots=True)
class ShaftGeometry:
    rigid_m: Line
    live_m: Line
    tick_m: Line
    ribbons: tuple[RibbonPatch, ...]


def _patches(
    frame: ShaftFrame, rigid: Line, live: Line, arc: list[float]
) -> tuple[RibbonPatch, ...]:
    """Split every sign reversal, including a crossing within one shaft link."""
    result = []
    for i, (p, q) in enumerate(pairwise(frame.points_m)):
        for column, sign in ((1, 1), (2, -1)):
            # Positive lead is teal in FO. Positive toe-down is amber in DTL.
            a, b = sign * p[column], sign * q[column]
            if a == b == 0:
                continue
            cuts = (0.0, a / (a - b), 1.0) if (a < 0 < b or b < 0 < a) else (0.0, 1.0)
            for start, end in pairwise(cuts):
                mid = (start + end) * 0.5
                fraction = (arc[i] + mid * (arc[i + 1] - arc[i])) / arc[-1]
                corners = (
                    _between(rigid[i], rigid[i + 1], start),
                    _between(rigid[i], rigid[i + 1], end),
                    _between(live[i], live[i + 1], end),
                    _between(live[i], live[i + 1], start),
                )
                result.append(
                    RibbonPatch(
                        "FO" if column == 1 else "DTL",
                        corners,
                        "teal" if a + mid * (b - a) > 0 else "amber",
                        0.12 + 0.62 * fraction,
                    )
                )
    return tuple(result)


def shaft_geometry(frame: ShaftFrame, pose: GripPose) -> ShaftGeometry:
    """Build a matched twin, two signed ribbons and a 90 mm face-normal tick.

    Positive closure rotates the lead axis about the grip-to-tip shaft axis
    by the right-hand rule. The tick originates at the measured tip.
    """
    if not isinstance(frame, ShaftFrame) or not isinstance(pose, GripPose):
        raise ValueError("Expected a shaft frame and its matching grip pose")
    arc = [0.0]
    points = frame.points_m
    for a, b in pairwise(points):
        arc.append(arc[-1] + math.dist(a, b))
    shaft, lead = pose.shaft_axis, pose.lead_axis
    rigid = tuple(_move(pose.grip_m, shaft, s) for s in arc)
    live = tuple(
        _move(_move(_move(pose.grip_m, shaft, s), lead, x), pose.droop_axis, y)
        for s, x, y in points
    )
    cross = tuple(
        shaft[i] * lead[j] - shaft[j] * lead[i] for i, j in ((1, 2), (2, 0), (0, 1))
    )
    angle = math.radians(frame.closure_deg)
    tip = _move(
        _move(live[-1], lead, 0.09 * math.cos(angle)), cross, 0.09 * math.sin(angle)
    )
    return ShaftGeometry(
        rigid, live, (live[-1], tip), _patches(frame, rigid, live, arc)
    )


def freeze_timeline(
    frames: Sequence[ShaftFrame], *, hold_frames: int
) -> tuple[int, ...]:
    """Return one source-index sequence for both cameras and the figure.

    Supply the three measured event tags once each, in temporal order.
    Each receives exactly hold_frames additional exposures.
    """
    if type(hold_frames) is not int or not 0 <= hold_frames <= 3600:
        raise ValueError("Expected a nonnegative hold up to 3600 frames")
    if not all(isinstance(f, ShaftFrame) for f in frames):
        raise ValueError("Expected shaft frames")
    if tuple(f.event for f in frames if f.event is not None) != EVENTS:
        raise ValueError("Expected peak load, reversal and first contact exactly once")
    return tuple(
        i
        for i, frame in enumerate(frames)
        for _ in range(1 + (hold_frames if frame.event else 0))
    )
