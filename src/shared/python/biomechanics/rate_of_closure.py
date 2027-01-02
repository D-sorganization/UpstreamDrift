"""Handle twist velocity and clubhead closing velocity (#18584).

Definitions follow P. J. Cheetham, "The Relationship of Club Handle Twist
Velocity to Selected Biomechanical Characteristics of the Golf Drive", PhD
dissertation, Arizona State University, 2014. The dissertation numbers no
equations; see ``docs/biomechanics/rate_of_closure.md`` for page citations,
the differences between the measures and what the source does not define.
Every rate is positive when it closes the face.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.shared.python.biomechanics.conventions import (
    FunctionalSwingPlane,
    SegmentRotation,
    SequenceConvention,
    finite_scalar,
    project_segment,
)
from src.shared.python.biomechanics.golf_trajectory import Array

_NO_CLOSING_RAD_S = 1e-9
_SIDE = {"right": 1.0, "left": -1.0}


@dataclass(frozen=True)
class ImpactClosure:
    """Values interpolated at impact; ``None`` where the data cannot say."""

    handle_twist_rad_s: float | None
    swing_plane_rad_s: float | None
    closing_rad_s: float | None
    shaft_elevation_rad: float | None
    figure_8_closing_rad_s: float | None
    twist_to_closing_ratio: float | None


@dataclass(frozen=True)
class RateOfClosure:
    """Per-sample rates in rad/s; NaN marks a missing sample.

    ``handle_twist_rad_s`` is HTV (p. 11), ``swing_plane_rad_s`` is SPV (p. 2)
    and ``closing_rad_s`` is CCV, read about the world vertical (p. 66).
    ``figure_8_closing_rad_s`` is ``HTV sin(e) + SPV cos(e)`` (p. 13, Figure 8)
    with ``e`` the shaft elevation. ``twist_release_time_s`` is the last time
    before impact at which HTV turns from opening to closing (p. 33).
    """

    times_s: Array
    handle_twist_rad_s: Array
    swing_plane_rad_s: Array
    closing_rad_s: Array
    shaft_elevation_rad: Array
    figure_8_closing_rad_s: Array
    twist_release_time_s: float | None
    at_impact: ImpactClosure


def _release_time(times: Array, twist: Array, impact: float) -> float | None:
    low, high = twist[:-1], twist[1:]
    rising = np.flatnonzero((low <= 0) & (high > 0))
    crossings = [
        times[i] - low[i] * (times[i + 1] - times[i]) / (high[i] - low[i])
        for i in rising
    ]
    earlier = [float(time) for time in crossings if time <= impact]
    return earlier[-1] if earlier else None


def _impact(times: Array, impact: float, rates: list[Array]) -> ImpactClosure:
    values = [float(np.interp(impact, times, rate)) for rate in rates]
    twist, plane, closing, elevation, relation = (
        value if np.isfinite(value) else None for value in values
    )
    ratio = None
    if twist is not None and closing is not None and abs(closing) > _NO_CLOSING_RAD_S:
        ratio = twist / closing
    return ImpactClosure(twist, plane, closing, elevation, relation, ratio)


def rate_of_closure(
    times_s: object,
    club: SegmentRotation,
    plane: FunctionalSwingPlane,
    *,
    handedness: str,
    impact_time_s: float,
) -> RateOfClosure:
    """Return the dissertation's rate-of-closure measures for one swing.

    ``club`` holds the handle frame's local-to-world rotations in a z-up world,
    with ``long_axis_local`` pointing from the grip to the clubhead. ``plane``
    is the swing plane, its normal along the downswing rotation; the source
    does not say how to fit it.

    Raises:
        ValueError: For an unknown handedness, bad times or an impact time
            outside the samples.
    """
    if handedness not in _SIDE:
        raise ValueError("handedness must be 'right' or 'left'")
    impact = finite_scalar(impact_time_s, "impact_time_s")
    projections = project_segment(times_s, club, plane)
    times = np.asarray(times_s, dtype=float)
    if not times[0] <= impact <= times[-1]:
        raise ValueError("impact_time_s must lie within the samples")
    side = _SIDE[handedness]
    # HTV is about the axis from clubhead to grip, the reverse of the long axis.
    twist = -side * projections.series(SequenceConvention.AXIAL_ROLL)
    in_plane = np.array(projections.series(SequenceConvention.FSP_NORMAL))
    closing = side * projections.series(SequenceConvention.GLOBAL_Z)
    rise = -(club.rotations @ club.long_axis_local)[:, 2]
    elevation = np.arcsin(np.clip(rise, -1.0, 1.0))
    relation = twist * np.sin(elevation) + in_plane * np.cos(elevation)
    rates = [twist, in_plane, closing, elevation, relation]
    return RateOfClosure(
        times,
        twist,
        in_plane,
        closing,
        elevation,
        relation,
        twist_release_time_s=_release_time(times, twist, impact),
        at_impact=_impact(times, impact, rates),
    )
