"""Repeated-swing statistics on a reference recording's event-relative clock."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from .golf_trajectory import Array, GolfMetrics

# A nanosecond in milliseconds. Absorb round-off after subtracting clock origins.
_TIME_EPS_MS = 1e-6


@dataclass(frozen=True)
class SwingBand:
    """Pointwise player quartiles in source units. The reference is never pooled."""

    channel: str
    event: str
    label: str
    unit: str
    definition: str
    frame: str
    world_frame: str
    size: int
    min_count: int
    time_ms: Array
    reference: Array
    count: NDArray[np.int64]
    max_skew_ms: Array
    lower: Array
    median: Array
    upper: Array

    def to_csv(self) -> str:
        """Return unrounded numeric values with blanks for unavailable observations."""
        output = StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(
            ("time_ms", "reference", "count", "max_skew_ms", "q25", "median", "q75")
        )
        rows = zip(
            self.time_ms,
            self.reference,
            self.count,
            self.max_skew_ms,
            self.lower,
            self.median,
            self.upper,
            strict=True,
        )
        for row in rows:
            writer.writerow([value if np.isfinite(value) else "" for value in row])
        return output.getvalue()


def _measurements(swing: GolfMetrics, channel: str, event: str) -> tuple[Array, Array]:
    """Validate a scalar channel and anchor its clock on an actual event index."""
    if channel not in swing.channels:
        raise ValueError("Every swing requires the selected channel")
    t = np.asarray(swing.times, dtype=np.float64)
    v = np.asarray(swing.channels[channel].values, dtype=np.float64)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not (np.diff(t) > 0).all()
    ):
        raise ValueError("Each clock needs at least two finite, increasing times")
    if v.shape != t.shape:
        raise ValueError("Choose a scalar channel with one value per timestamp")
    index = swing.events.get(event)
    if (
        isinstance(index, bool)
        or not isinstance(index, Integral)
        or not 0 <= index < len(t)
    ):
        raise ValueError("Every swing needs a valid index for the shared event")
    clock = (t - t[int(index)]) * 1000
    if not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
        raise ValueError("Event-relative times must remain distinct and finite")
    return clock, np.where(np.isfinite(v), v, np.nan)


def _align(clock: Array, values: Array, query: Array) -> tuple[Array, Array]:
    """Select the closest timestamp before checking validity, earlier on ties."""
    right = np.minimum(np.searchsorted(clock, query), len(clock) - 1)
    left = np.maximum(right - 1, 0)
    use_left = (
        np.abs(query - clock[left]) <= np.abs(clock[right] - query) + _TIME_EPS_MS
    )
    idx = np.where(use_left, left, right)
    skew = np.abs(clock[idx] - query)
    tolerance = float(np.median(np.diff(clock))) / 2
    valid = (query >= clock[0] - _TIME_EPS_MS) & (query <= clock[-1] + _TIME_EPS_MS)
    valid &= (skew <= tolerance + _TIME_EPS_MS) & np.isfinite(values[idx])
    return np.where(valid, values[idx], np.nan), np.where(valid, skew, np.nan)


def _window(time_ms: Array, window_ms: tuple[float, float] | None) -> NDArray[np.bool_]:
    """Choose a contiguous interval containing the shared event."""
    if window_ms is None:
        return np.ones(time_ms.shape, dtype=bool)
    start, end = window_ms
    if not np.isfinite([start, end]).all() or start > 0 or end < 0 or start >= end:
        raise ValueError("Choose increasing, finite window bounds including zero")
    return (time_ms >= start - _TIME_EPS_MS) & (time_ms <= end + _TIME_EPS_MS)


def swing_band(
    reference: GolfMetrics,
    players: Sequence[GolfMetrics],
    *,
    channel: str,
    event: str,
    window_ms: tuple[float, float] | None = None,
    min_count: int | None = None,
) -> SwingBand:
    """Compare one scalar channel across at least three attempts and one reference.

    Require compatible channel definitions and frames. Use one actual sample
    from each eligible attempt per reference timestamp, never interpolation.
    Withhold quartiles until at least min_count attempts contribute. The default
    requires every attempt. Returned arrays do not alias the source recordings.
    """
    size = len(players)
    minimum = size if min_count is None else min_count
    if not isinstance(minimum, Integral) or not 3 <= minimum <= size:
        raise ValueError("Require at least three attempts and a feasible minimum count")
    full, ref_values = _measurements(reference, channel, event)
    selected = _window(full, window_ms)
    clock = full[selected]
    if len(clock) < 2:
        raise ValueError("Select a window containing at least two reference times")
    base = reference.channels[channel]
    signature = (reference.world_frame, base.frame, base.unit, base.definition)
    if not all(field.strip() for field in signature):
        raise ValueError("Supply compatible units, definitions and frames")
    trials = np.empty((size, len(clock)), dtype=np.float64)
    max_skew = np.full(len(clock), np.nan)
    for i, player in enumerate(players):
        times, values = _measurements(player, channel, event)
        measured = player.channels[channel]
        if (
            player.world_frame,
            measured.frame,
            measured.unit,
            measured.definition,
        ) != signature:
            raise ValueError("Use compatible units, definitions and frames")
        trials[i], skew = _align(times, values, clock)
        np.fmax(max_skew, skew, out=max_skew)
    count = np.isfinite(trials).sum(axis=0, dtype=np.int64)
    eligible = count >= minimum
    stats = np.full((3, len(clock)), np.nan)
    if eligible.any():
        stats[:, eligible] = np.nanquantile(
            trials[:, eligible], [0.25, 0.5, 0.75], axis=0, method="linear"
        )
    ref = ref_values[selected]
    for arr in (clock, ref, count, max_skew, stats):
        arr.setflags(write=False)
    return SwingBand(
        channel=channel,
        event=event,
        label=base.label or channel,
        unit=base.unit,
        definition=base.definition,
        frame=base.frame,
        world_frame=reference.world_frame,
        size=size,
        min_count=int(minimum),
        time_ms=clock,
        reference=ref,
        count=count,
        max_skew_ms=max_skew,
        lower=stats[0],
        median=stats[1],
        upper=stats[2],
    )
