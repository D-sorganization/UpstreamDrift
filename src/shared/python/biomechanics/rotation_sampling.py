"""Sensitivity of pre-event angular travel to retaining fewer club poses.

Sample offsets are relative to an explicitly selected native frame. All reported
times are in milliseconds relative to the respective anchor. See #17782.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .golf_trajectory import Array, GolfTrajectory, angular_velocity

_SEARCH_MS = 50.0
_CLOCK_EPS_MS = 1e-8


@dataclass(frozen=True)
class Timing:
    """One retained grid. Missing times have no complete observation window."""

    shift_ms: float | None
    fixed_ms: float | None
    redetected_ms: float | None


@dataclass(frozen=True)
class ClockStudy:
    """The source baseline and every distinct starting offset, beginning at zero."""

    native_hz: int
    anchor: int
    rate_hz: int | None
    lead_ms: float
    native_ms: float | None
    phases: tuple[Timing, ...]

    @property
    def retained_hz(self) -> float:
        """Effective samples per second after retaining one sample per stride."""
        return self.native_hz / len(self.phases)


@dataclass(frozen=True)
class Difference:
    """Current minus reference across complete pairs only."""

    valid: int
    total: int
    low: float | None
    high: float | None


def _halfway(x: Array, speed: Array, lead_ms: float) -> float | None:
    """Invert the piecewise linear speed integral without rounding to a frame."""
    if x[0] > -lead_ms + _CLOCK_EPS_MS or x[-1] < 0:
        return None
    interior = (x > -lead_ms + _CLOCK_EPS_MS) & (x < 0)
    clock = np.concatenate(([-lead_ms], x[interior], [0.0]))
    values = np.asarray(np.interp(clock, x, speed), dtype=np.float64)
    if not np.isfinite(values).all():
        return None
    areas = np.cumsum(np.diff(clock) * (values[1:] + values[:-1]) / 2)
    if areas[-1] <= 0:
        return None
    target = areas[-1] / 2
    index = int(np.searchsorted(areas, target))
    remainder = target - (areas[index - 1] if index else 0)
    first, last = values[index : index + 2]
    slope = (last - first) / (clock[index + 1] - clock[index])
    # Rationalized quadratic root also works when the two speeds are equal.
    crossing = math.sqrt(max(0.0, first**2 + 2 * slope * remainder))
    return float(clock[index] + 2 * remainder / (first + crossing))


def _measure(x: Array, rotations: Array, lead_ms: float) -> Timing:
    if len(x) < 2:
        return Timing(None, None, None)
    speed = np.linalg.norm(angular_velocity(x / 1000, rotations), axis=1)
    fixed = _halfway(x, speed, lead_ms)
    inside = np.flatnonzero((np.abs(x) <= _SEARCH_MS) & np.isfinite(speed))
    if not len(inside) or max(speed[inside]) <= 0:
        return Timing(None, fixed, None)
    best = float(np.max(speed[inside]))
    tied = inside[np.isclose(speed[inside], best, atol=1e-11, rtol=1e-12)]
    peak = min(tied, key=lambda i: (abs(x[i]), x[i]))
    if peak == 0 or peak == len(x) - 1:
        return Timing(None, fixed, None)
    shift = float(x[peak])
    return Timing(shift, fixed, _halfway(x - shift, speed, lead_ms))


def _positive_integer(value: int) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and value > 0
    )


def _positive_finite_number(value: float) -> bool:
    return (
        isinstance(value, (Real, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
        and float(value) > 0
    )


def study_clock(
    trajectory: GolfTrajectory,
    anchor: int,
    rate_hz: int | None,
    lead_ms: float,
    *,
    keep_every: int | None = None,
) -> ClockStudy:
    """Compare holding a selected frame time with finding a nearby peak again.

    Only a continuous run containing the anchor is eligible. Slicing that run
    before reducing the sample rate prevents missing frames from disappearing.
    """
    times = trajectory.times
    if not _positive_integer(anchor) or anchor >= len(times) - 1:
        raise ValueError("Select an interior source frame")
    if not _positive_finite_number(lead_ms):
        raise ValueError("Lead time must be positive and finite")
    lead_ms = float(lead_ms)
    if trajectory.club not in trajectory.segments:
        raise ValueError("A measured club frame is required")
    step = np.diff(times)
    hz = round(1 / float(np.median(step)))
    if hz < 1 or not np.allclose(step, 1 / hz, atol=1e-10, rtol=0):
        raise ValueError("Expected a uniform integer-Hz source clock")
    if keep_every is not None:
        if rate_hz is not None or not _positive_integer(keep_every):
            raise ValueError("Choose either a shared rate or a positive sample stride")
        stride = keep_every
    else:
        if rate_hz is None or not _positive_integer(rate_hz) or hz % rate_hz:
            raise ValueError("The shared rate must divide each source rate")
        stride = hz // rate_hz
    if stride > len(times):
        raise ValueError("The shared interval exceeds the recording")
    rotations = trajectory.segments[trajectory.club].rotations
    valid = np.asarray(np.isfinite(rotations).all(axis=(1, 2)), dtype=bool)
    if not valid[anchor]:
        raise ValueError("The anchor must have an observed club orientation")
    lo = int(np.max(np.flatnonzero(~valid[:anchor]), initial=-1)) + 1
    hi = anchor + int(
        np.min(np.flatnonzero(~valid[anchor:]), initial=len(times) - anchor)
    )
    x = np.asarray((np.arange(lo, hi) - anchor) * (1000.0 / hz), dtype=np.float64)
    run = rotations[lo:hi]
    baseline = _measure(x, run, lead_ms)
    phases = []
    for phase in range(stride):
        start = (anchor + phase - lo) % stride
        phases.append(_measure(x[start::stride], run[start::stride], lead_ms))
    return ClockStudy(hz, anchor, rate_hz, lead_ms, baseline.fixed_ms, tuple(phases))


def compare(
    reference: ClockStudy, current: ClockStudy, *, redetect: bool
) -> Difference:
    """Bound all signed differences in linear time without building a matrix."""
    if (reference.rate_hz, reference.lead_ms) != (current.rate_hz, current.lead_ms):
        raise ValueError("Shared rate and window must agree")

    if reference.rate_hz is None and len(reference.phases) != len(current.phases):
        raise ValueError("Sample strides must agree")

    def readings(study: ClockStudy) -> list[float]:
        values = (p.redetected_ms if redetect else p.fixed_ms for p in study.phases)
        return [x for x in values if x is not None]

    a, b = readings(reference), readings(current)
    total = len(reference.phases) * len(current.phases)
    if not a or not b:
        return Difference(0, total, None, None)
    return Difference(len(a) * len(b), total, min(b) - max(a), max(b) - min(a))
