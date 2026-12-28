"""Review speed maxima under several centered averages on one fixed event clock."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid

from .golf_trajectory import Array, GolfMetrics, MetricChannel

_EPS_MS = 1e-6  # one nanosecond of clock round-off


@dataclass(frozen=True)
class Peak:
    """Extremal sample times, preserving ambiguity and incomplete support."""

    value: float | None
    first_ms: float | None
    last_ms: float | None
    ties: int
    support: int
    boundary: bool


@dataclass(frozen=True)
class PeakTrace:
    """One processing choice over an unaltered set of timestamps."""

    width_ms: float
    values: Array
    peak: Peak


@dataclass(frozen=True)
class PeakChannel:
    """The original measurement description and its alternative speed traces."""

    name: str
    label: str
    definition: str
    frame: str
    traces: tuple[PeakTrace, ...]


@dataclass(frozen=True)
class PeakStudy:
    """A descriptive sensitivity comparison. No order, grade or population prior."""

    event: str
    unit: str
    time_ms: Array
    widths_ms: tuple[float, ...]
    channels: tuple[PeakChannel, ...]
    breaks: tuple[int, ...]

    def to_csv(self) -> str:
        """Return the observed maxima, times, counts and boundary flags per channel."""
        stream = StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(
            (
                "channel",
                "unit",
                "width_ms",
                "peak",
                "first_ms",
                "last_ms",
                "ties",
                "support",
                "boundary",
            )
        )
        for i, channel in enumerate(self.channels, 1):
            for trace in channel.traces:
                p = trace.peak
                # The ordinal keeps even formula-like user labels literal in spreadsheets.
                writer.writerow(
                    (
                        f"{i}. {channel.name}",
                        self.unit,
                        trace.width_ms,
                        p.value,
                        p.first_ms,
                        p.last_ms,
                        p.ties,
                        p.support,
                        p.boundary,
                    )
                )
        return stream.getvalue()


def _clock(data: GolfMetrics, event: str) -> Array:
    """Return milliseconds relative to an explicitly identified event sample."""
    t = np.asarray(data.times, dtype=float)
    i = data.events.get(event)
    if (
        t.ndim != 1
        or t.size < 3
        or not np.isfinite(t).all()
        or not (np.diff(t) > 0).all()
    ):
        raise ValueError("Use at least three finite increasing timestamps")
    if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(t):
        raise ValueError("Select an event with a valid sample index")
    clock = (t - t[int(i)]) * 1000.0
    if not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
        raise ValueError("Event-relative times must remain distinct and finite")
    return clock


def _speed(channel: MetricChannel, n: int) -> Array:
    """Take a scalar absolute speed or Euclidean speed before any averaging."""
    values = np.asarray(channel.values, dtype=float)
    if values.shape == (n,):
        speed = np.abs(values)
    elif values.shape == (n, 3):
        speed = np.hypot.reduce(values, axis=1)
    else:
        raise ValueError("Each channel needs one scalar or XYZ vector per timestamp")
    return np.where(np.isfinite(speed), speed, np.nan)


def _integral(t: Array, speed: Array, cumulative: Array, query: Array) -> Array:
    """Exact integral of piecewise linear speeds, including partial edge intervals."""
    x = np.clip(query, t[0], t[-1])
    idx = np.searchsorted(t, x, side="right") - 1
    end_speed = np.interp(x, t, speed)
    return cumulative[idx] + (x - t[idx]) * (speed[idx] + end_speed) / 2


def _average(t: Array, speed: Array, width: float, gaps: NDArray[np.int64]) -> Array:
    """Average over complete centered windows within contiguous observations only."""
    if width == 0:
        return speed
    out = np.full_like(speed, np.nan)
    valid = np.flatnonzero(np.isfinite(speed))
    cuts = (np.diff(valid) > 1) | np.isin(valid[1:], gaps)
    half = width / 2
    for group in np.split(valid, np.flatnonzero(cuts) + 1):
        if len(group) < 2:
            continue
        times = t[group]
        eligible = group[
            (times >= times[0] + half - _EPS_MS) & (times <= times[-1] - half + _EPS_MS)
        ]
        if not len(eligible):
            continue
        segment = speed[group]
        area = cumulative_trapezoid(segment, times, initial=0)
        left = _integral(times, segment, area, t[eligible] - half)
        right = _integral(times, segment, area, t[eligible] + half)
        out[eligible] = (right - left) / width
    return out


def _select(t: Array, values: Array, breaks: tuple[int, ...]) -> Peak:
    """Identify all equal maxima, including peaks touching a gap or search edge."""
    finite = np.isfinite(values)
    support = int(finite.sum())
    peak = float(np.max(values[finite], initial=0))
    if peak <= 0:
        return Peak(None, None, None, 0, support, False)
    idx = np.flatnonzero(np.isclose(values, peak, rtol=1e-10, atol=0.0))
    edges = np.r_[False, finite[:-1]] & np.r_[finite[1:], False]
    for i in breaks:
        edges[i - 1 : i + 1] = False
    return Peak(
        peak,
        float(t[idx[0]]),
        float(t[idx[-1]]),
        len(idx),
        support,
        not bool(edges[idx].all()),
    )


def _widths(smoothing_ms: Sequence[float]) -> tuple[float, ...]:
    """Always include raw speed and keep the caller's comparison order."""
    widths = tuple(float(w) for w in smoothing_ms)
    if len(set(widths)) != len(widths) or any(
        not np.isfinite(w) or w <= 2 * _EPS_MS for w in widths
    ):
        raise ValueError("Choose distinct finite durations above two nanoseconds")
    return (0.0, *widths)


def peak_sensitivity(
    data: GolfMetrics,
    channels: Sequence[str],
    *,
    event: str,
    window_ms: tuple[float, float],
    smoothing_ms: Sequence[float] = (25.0, 50.0),
) -> PeakStudy:
    """Measure the sensitivity of absolute peak speed to centered time averages.

    Compute speed first. Use a piecewise linear model between contiguous
    measurements for integration only. Evaluate maxima at recorded timestamps
    in the requested window. Keep the event and original sample clock fixed.
    Intervals over 1.5 median sample periods interrupt every trace.
    """
    t = _clock(data, event)
    if (
        not channels
        or len(set(channels)) != len(channels)
        or any(key not in data.channels for key in channels)
    ):
        raise ValueError("Choose distinct available channels")
    unit = data.channels[channels[0]].unit
    if unit not in ("m/s", "rad/s") or any(
        data.channels[key].unit != unit for key in channels
    ):
        raise ValueError("Use a common speed unit of m/s or rad/s")
    widths = _widths(smoothing_ms)
    start, end = window_ms
    if not np.isfinite([start, end]).all() or start > 0 or end < 0:
        raise ValueError("Choose a finite search window containing zero")
    selected = (t >= start - _EPS_MS) & (t <= end + _EPS_MS)
    times = t[selected]
    if len(times) < 3:
        raise ValueError("Choose an interval containing at least three observations")
    times.setflags(write=False)
    dt = np.diff(t)
    limit = 1.5 * np.median(dt)
    gaps = np.flatnonzero(dt > limit) + 1
    breaks = tuple(int(i) for i in np.flatnonzero(np.diff(times) > limit) + 1)
    results = []
    for key in channels:
        channel = data.channels[key]
        speed = _speed(channel, len(t))
        traces = []
        for width in widths:
            values = _average(t, speed, width, gaps)[selected]
            values.setflags(write=False)
            traces.append(PeakTrace(width, values, _select(times, values, breaks)))
        results.append(
            PeakChannel(
                key,
                channel.label or key,
                channel.definition,
                channel.frame,
                tuple(traces),
            )
        )
    return PeakStudy(event, unit, times, widths, tuple(results), breaks)
