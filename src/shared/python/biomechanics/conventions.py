"""One angular velocity, four kinematic sequence conventions (#17822, #17824).

Swing reports disagree about the kinematic sequence mostly because they project
segment rotation differently. This module computes each segment's world angular
velocity once, from rotation matrices (``omega_hat = R_dot @ R.T``), then reads
that one vector four ways:

- ``norm``: ``||omega||``
- ``global_z``: ``omega . Z_world``
- ``axial_roll``: ``omega . e_long``
- ``fsp_normal``: ``omega . n_fsp`` (default)

Rotations map local column vectors into a right-handed, Z-up world. Inputs are
seconds and metres; rates are rad/s. Euler angles are never differentiated.
Input filtering is the caller's responsibility. The output describes measured
rotation; it does not score a swing against an ideal order.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np

from src.shared.python.biomechanics.golf_trajectory import Array, angular_velocity
from src.shared.python.biomechanics.joint_conventions import (
    convert_orientation_series,
)
from src.shared.python.biomechanics.kinematic_sequence import SegmentTimingAnalyzer
from src.shared.python.biomechanics.swing_plane_analysis import SwingPlaneAnalyzer

WORLD_UP: tuple[float, float, float] = (0.0, 0.0, 1.0)
_PARALLEL_TOLERANCE = 1e-9
_COLLINEAR_RATIO = 1e-6
_TIME_TOLERANCE_S = 1e-9

Timing = Literal["resolved", "unresolved"]
OrderCheck = Literal["consistent", "differs", "unresolved"]


class SequenceConvention(str, Enum):
    """How a segment's angular velocity vector becomes one signed number."""

    NORM = "norm"
    GLOBAL_Z = "global_z"
    AXIAL_ROLL = "axial_roll"
    FSP_NORMAL = "fsp_normal"


DEFAULT_CONVENTION = SequenceConvention.FSP_NORMAL

#: Conventions that describe a sequence. Axial roll does not.
ORDER_CONVENTIONS: tuple[SequenceConvention, ...] = (
    SequenceConvention.NORM,
    SequenceConvention.GLOBAL_Z,
    SequenceConvention.FSP_NORMAL,
)

CONVENTION_LABELS: Mapping[SequenceConvention, str] = MappingProxyType(
    {
        SequenceConvention.NORM: "Total Rotation Speed",
        SequenceConvention.GLOBAL_Z: "Rotation About Vertical",
        SequenceConvention.AXIAL_ROLL: "Axial Roll",
        SequenceConvention.FSP_NORMAL: "Rotation in the Swing Plane",
    }
)

CONVENTION_CAVEATS: Mapping[SequenceConvention, str] = MappingProxyType(
    {
        SequenceConvention.NORM: "Unsigned, so it cannot show a reversal.",
        SequenceConvention.GLOBAL_Z: (
            "Under-reads segments that rotate about a tilted axis, "
            "such as the arm and club."
        ),
        SequenceConvention.AXIAL_ROLL: (
            "Roll about the segment's own long axis; not a sequence measure."
        ),
        SequenceConvention.FSP_NORMAL: (
            "Depends on the fitted plane; read it with the fit window and RMS residual."
        ),
    }
)


def real_array(value: object, name: str) -> np.ndarray:
    """Return ``value`` as an array, rejecting bools, strings and objects."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real numeric array")
    return array


def finite_scalar(value: object, name: str) -> float:
    """Return ``value`` as a float, rejecting bools, strings, NaN and infinity."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.floating, np.integer)
    ):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def _frozen(value: object) -> Array:
    array = np.array(real_array(value, "value"), dtype=float, copy=True)
    array.setflags(write=False)
    return array


def _unit_vector(value: object, name: str) -> Array:
    array = _frozen(value)
    if array.shape != (3,) or not math.isclose(
        float(np.linalg.norm(array)), 1.0, abs_tol=1e-8
    ):
        raise ValueError(f"{name} must be a finite unit vector of shape (3,)")
    return array


def _checked_times(times: object, count: int) -> Array:
    array = _frozen(times)
    if (
        array.shape != (count,)
        or count < 2
        or not np.isfinite(array).all()
        or not (np.diff(array) > 0).all()
    ):
        raise ValueError(
            "times must be finite and strictly increasing with one value per frame"
        )
    return array


def _checked_window(window_s: tuple[float, float]) -> tuple[float, float]:
    start_raw, end_raw = window_s
    start = finite_scalar(start_raw, "window_s")
    end = finite_scalar(end_raw, "window_s")
    if not start < end:
        raise ValueError("window_s must be a finite, increasing (start, end) pair")
    return start, end


@dataclass(frozen=True)
class FunctionalSwingPlane:
    """Fitted plane with the evidence needed to judge the fit.

    ``normal`` points along the club's downswing rotation, so a segment turning
    with the club has a positive in-plane rate for either handedness.
    """

    normal: Array
    window_s: tuple[float, float]
    rms_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "normal", _unit_vector(self.normal, "normal"))
        object.__setattr__(self, "window_s", _checked_window(self.window_s))
        if finite_scalar(self.rms_m, "rms_m") < 0:
            raise ValueError("rms_m must be finite and non-negative")


@dataclass(frozen=True)
class SegmentRotation:
    """Local-to-world rotations and the segment's long axis in local coordinates.

    A missing frame is an all-NaN matrix. Improper matrices are rejected, never
    repaired.
    """

    rotations: Array
    long_axis_local: Array

    def __post_init__(self) -> None:
        real_array(self.rotations, "rotations")
        checked = convert_orientation_series(self.rotations, "matrix", "matrix")
        object.__setattr__(self, "rotations", _frozen(checked.values))
        object.__setattr__(
            self,
            "long_axis_local",
            _unit_vector(self.long_axis_local, "long_axis_local"),
        )


@dataclass(frozen=True)
class ConventionProjections:
    """One world angular velocity (N, 3) and its four projections, in rad/s."""

    omega_world: Array
    values: Mapping[SequenceConvention, Array]

    def series(self, convention: SequenceConvention = DEFAULT_CONVENTION) -> Array:
        """Return the read-only (N,) rate for ``convention``."""
        return self.values[convention]


@dataclass(frozen=True)
class SequencePeak:
    """Fastest rotation in the downswing direction between Top and Impact.

    ``timing`` is ``unresolved`` when the peak lies within one frame of either
    end of the window, or when the segment never turns in that direction.
    ``speed_gain`` is the ratio to the preceding (more proximal) segment.
    ``deceleration_rad_s2`` is the mean slope over up to 30 ms after the peak,
    never past Impact, positive when slowing.
    """

    speed_rad_s: float
    time_s: float
    before_impact_ms: float
    resolution_ms: float
    timing: Timing
    speed_gain: float | None
    deceleration_rad_s2: float | None


@dataclass(frozen=True)
class SequenceReport:
    """Projections, peaks and peak order under each sequence convention."""

    plane: FunctionalSwingPlane
    projections: Mapping[str, ConventionProjections]
    peaks: Mapping[SequenceConvention, Mapping[str, SequencePeak]]
    peak_order: Mapping[SequenceConvention, tuple[str, ...]]
    order_check: OrderCheck


def fit_functional_swing_plane(
    times: object, clubhead_positions: object, window_s: tuple[float, float]
) -> FunctionalSwingPlane:
    """Fit the clubhead path inside ``window_s`` and orient its normal.

    An SVD normal has an arbitrary sign. Here it follows the clubhead's
    circulation in the window, so the window must lie in the downswing or
    early follow-through.

    Raises:
        ValueError: If the window holds fewer than three frames, a missing
            position, or a collinear path.
    """
    positions = np.asarray(
        real_array(clubhead_positions, "clubhead_positions"), dtype=float
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("clubhead_positions must have shape (N, 3)")
    clock = _checked_times(times, len(positions))
    window = _checked_window(window_s)
    points = positions[(clock >= window[0]) & (clock <= window[1])]
    if len(points) < 3:
        raise ValueError("the plane window must contain at least three frames")
    if not np.isfinite(points).all():
        raise ValueError("clubhead positions in the plane window must be finite")

    analyzer = SwingPlaneAnalyzer()
    centroid, normal = analyzer.fit_plane(points)
    centered = points - centroid
    spread = np.linalg.svd(centered, compute_uv=False)
    if spread[1] <= _COLLINEAR_RATIO * spread[0]:
        raise ValueError("clubhead path is collinear; no unique plane exists")
    circulation = float(np.cross(centered[:-1], centered[1:]).sum(axis=0) @ normal)
    residual = analyzer.calculate_deviation(points, centroid, normal)
    return FunctionalSwingPlane(
        normal=normal if circulation >= 0 else -normal,
        window_s=window,
        rms_m=float(np.sqrt(np.mean(residual**2))),
    )


def project_segment(
    times: object, segment: SegmentRotation, plane: FunctionalSwingPlane
) -> ConventionProjections:
    """Project one segment's angular velocity into all four conventions.

    Rates come from SO(3) increments, so sampling must resolve less than half a
    turn per frame. Missing frames stay NaN and are never bridged.
    """
    clock = _checked_times(times, len(segment.rotations))
    omega = _frozen(angular_velocity(clock, segment.rotations))
    long_axis_world = segment.rotations @ segment.long_axis_local
    return ConventionProjections(
        omega_world=omega,
        values=MappingProxyType(
            {
                SequenceConvention.NORM: _frozen(np.linalg.norm(omega, axis=1)),
                SequenceConvention.GLOBAL_Z: _frozen(omega @ np.array(WORLD_UP)),
                SequenceConvention.AXIAL_ROLL: _frozen(
                    np.einsum("ij,ij->i", omega, long_axis_world)
                ),
                SequenceConvention.FSP_NORMAL: _frozen(omega @ plane.normal),
            }
        ),
    )


def last_crossing(times: object, values: object, start_s: float, end_s: float) -> float:
    """Interpolate the last rise of ``values`` through zero in ``[start_s, end_s]``.

    Raises:
        ValueError: If there is no rise, or missing frames could hide a later one.
    """
    series = np.asarray(values, dtype=float)
    clock = _checked_times(times, len(series))
    inside = np.flatnonzero((clock >= start_s) & (clock <= end_s))
    window = series[inside]
    crossings = np.flatnonzero((window[:-1] <= 0) & (window[1:] > 0))
    last = int(crossings[-1]) if crossings.size else 0
    if np.isnan(window[last:]).any():
        raise ValueError("missing frames hide the club event")
    if not crossings.size:
        raise ValueError("no crossing in the window")
    before, after = window[last], window[last + 1]
    first, second = clock[inside[last]], clock[inside[last + 1]]
    return float(first - before * (second - first) / (after - before))


def find_top(times: object, club_plane_rate: object, *, impact_s: float) -> float:
    """Return Top: the last reversal of shaft rotation in the swing plane.

    ``club_plane_rate`` is the club's ``fsp_normal`` projection, negative in the
    backswing and positive in the downswing.

    Raises:
        ValueError: If no reversal precedes Impact or missing frames follow it.
    """
    try:
        return last_crossing(times, club_plane_rate, -math.inf, impact_s)
    except ValueError as exc:
        raise ValueError(f"Top needs a shaft reversal before Impact: {exc}") from exc


def find_shaft_horizontal(
    times: object, head_above_hands: object, *, top_s: float, impact_s: float
) -> float:
    """Return P6: the last downward pass of the shaft through horizontal.

    ``head_above_hands`` is the vertical component of the grip-to-head direction.

    Raises:
        ValueError: If the shaft never passes horizontal between Top and Impact.
    """
    falling = -np.asarray(head_above_hands, dtype=float)
    try:
        return last_crossing(times, falling, top_s, impact_s)
    except ValueError as exc:
        raise ValueError(
            f"P6 needs a horizontal shaft between Top and Impact: {exc}"
        ) from exc


def _downswing_sense(
    convention: SequenceConvention, plane: FunctionalSwingPlane
) -> float:
    """Return the sign that makes downswing rotation positive, or 0 if undefined."""
    if convention is not SequenceConvention.GLOBAL_Z:
        return 1.0
    vertical = float(plane.normal @ np.array(WORLD_UP))
    return 0.0 if abs(vertical) <= _PARALLEL_TOLERANCE else math.copysign(1.0, vertical)


def _find_peaks(
    rates: Mapping[str, Array], clock: Array, impact_s: float
) -> dict[str, SequencePeak]:
    """Find peaks of non-negative ``rates`` sampled on the windowed ``clock``."""
    analysis = SegmentTimingAnalyzer(expected_order=list(rates)).analyze(
        dict(rates), clock
    )
    intervals = np.diff(clock)
    peaks: dict[str, SequencePeak] = {}
    for peak in analysis.peaks:
        near = intervals[max(peak.index - 1, 0) : peak.index + 1]
        resolution = float(near.max())
        margin = min(peak.time - float(clock[0]), impact_s - peak.time)
        resolved = peak.peak_velocity > 0 and margin > resolution + _TIME_TOLERANCE_S
        peaks[peak.name] = SequencePeak(
            speed_rad_s=peak.peak_velocity,
            time_s=peak.time,
            before_impact_ms=(impact_s - peak.time) * 1e3,
            resolution_ms=resolution * 1e3,
            timing="resolved" if resolved else "unresolved",
            speed_gain=peak.speed_gain,
            deceleration_rad_s2=peak.deceleration_rate,
        )
    return {name: peaks[name] for name in rates}


def _pair_order(first: SequencePeak, second: SequencePeak) -> int:
    """Return +1 if ``first`` peaks earlier, -1 if later, 0 if unresolved."""
    gap = second.time_s - first.time_s
    resolution = max(first.resolution_ms, second.resolution_ms) / 1e3
    if (
        min(first.speed_rad_s, second.speed_rad_s) <= 0
        or abs(gap) <= resolution + _TIME_TOLERANCE_S
    ):
        return 0
    return 1 if gap > 0 else -1


def _check_order(
    peaks: Mapping[SequenceConvention, Mapping[str, SequencePeak]],
) -> OrderCheck:
    """Compare every segment pair across the sequence conventions.

    One resolved contradiction means ``differs``. Otherwise any pair that cannot
    be ordered in some convention means ``unresolved``.
    """
    names = next(iter(peaks.values()))
    unresolved = False
    for first, second in itertools.combinations(names, 2):
        orders = {_pair_order(group[first], group[second]) for group in peaks.values()}
        if {1, -1} <= orders:
            return "differs"
        unresolved = unresolved or 0 in orders
    return "unresolved" if unresolved else "consistent"


def analyze_sequence(
    times: object,
    segments: Mapping[str, SegmentRotation],
    plane: FunctionalSwingPlane,
    *,
    top_s: float,
    impact_s: float,
) -> SequenceReport:
    """Compare the kinematic sequence across conventions between two events.

    Args:
        times: Strictly increasing frame times in seconds.
        segments: Segments listed from proximal to distal.
        plane: Oriented functional swing plane.
        top_s: Time of Top, defined once by the caller for every metric.
        impact_s: Time of Impact.

    Raises:
        ValueError: If fewer than two segments are given, the events do not
            bound at least three frames, or a segment has a missing rate there.
    """
    if len(segments) < 2:
        raise ValueError("a sequence needs at least two segments")
    projections = {
        name: project_segment(times, segment, plane)
        for name, segment in segments.items()
    }
    clock = np.asarray(times, dtype=float)
    inside = (clock >= top_s) & (clock <= impact_s)
    if not clock[0] <= top_s < impact_s <= clock[-1] or inside.sum() < 3:
        raise ValueError(
            "Top must precede Impact inside the capture, at least three frames apart"
        )
    for name, projection in projections.items():
        if not np.isfinite(projection.omega_world[inside]).all():
            raise ValueError(
                f"segment {name!r} has missing frames between Top and Impact"
            )

    peaks: dict[SequenceConvention, Mapping[str, SequencePeak]] = {}
    for convention in ORDER_CONVENTIONS:
        sense = _downswing_sense(convention, plane)
        rates = {
            name: np.maximum(sense * projection.series(convention)[inside], 0.0)
            for name, projection in projections.items()
        }
        peaks[convention] = MappingProxyType(
            _find_peaks(rates, clock[inside], impact_s)
        )
    return SequenceReport(
        plane=plane,
        projections=MappingProxyType(projections),
        peaks=MappingProxyType(peaks),
        peak_order=MappingProxyType(
            {
                convention: tuple(sorted(group, key=lambda name: group[name].time_s))
                for convention, group in peaks.items()
            }
        ),
        order_check=_check_order(peaks),
    )
