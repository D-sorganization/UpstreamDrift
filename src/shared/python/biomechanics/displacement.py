"""Event-relative displacement sensitivity on two original GolfMetrics clocks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real

import numpy as np

from .golf_trajectory import Array, GolfMetrics, MetricChannel


def _ns(ms: float) -> int:
    if (
        isinstance(ms, bool)
        or not isinstance(ms, Real)
        or not math.isfinite(ms)
        or abs(ms) > 9e12
    ):
        raise ValueError("Expected finite milliseconds within the clock range")
    return round(float(ms) * 1_000_000)


@dataclass(frozen=True)
class Window:
    """Compare a point before an event with the same point at the event."""

    event: str
    before_ms: float
    radius: int = 1
    tolerance_ms: float = 3.0

    def __post_init__(self) -> None:
        if not isinstance(self.event, str) or not self.event.strip():
            raise ValueError("Name the recorded event")
        if (
            _ns(self.before_ms) <= 0
            or _ns(self.tolerance_ms) < 0
            or self.tolerance_ms < 0
        ):
            raise ValueError("Use a positive lookback and nonnegative timing tolerance")
        if type(self.radius) is not int or self.radius not in range(1, 4):
            raise ValueError("Shift each endpoint by one to three samples")


@dataclass(frozen=True)
class Reading:
    """Millimetres and milliseconds. A missing range always has a reason."""

    value_mm: float | None
    duration_ms: float | None
    limits_mm: tuple[float, float] | None = None
    intervals_ms: tuple[float, float] | None = None
    reason: str = ""
    indices: tuple[int, int] | None = None


@dataclass(frozen=True)
class Comparison:
    """A is the reference. Compare conservative extremes at displayed precision."""

    reference: Reading
    player: Reading

    @property
    def verdict(self) -> str:
        """Order only strictly separated ranges, with no quality inference."""
        a, b = self.reference.limits_mm, self.player.limits_mm
        if a is None or b is None:
            return "Incomplete"
        if round(a[0], 1) > round(b[1], 1):
            return "A larger throughout"
        if round(b[0], 1) > round(a[1], 1):
            return "B larger throughout"
        return "Ranges overlap at 0.1 mm"


def _positions(channel: MetricChannel, count: int) -> Array:
    if (
        channel.frame != "world"
        or channel.unit != "m"
        or not channel.definition.strip()
    ):
        raise ValueError("Choose a defined world position in metres")
    values = np.asarray(channel.values)
    if (
        values.shape != (count, 3)
        or values.dtype.kind not in "fiu"
        or np.isinf(values).any()
    ):
        raise ValueError("Expected one XYZ row per sample with NaN for gaps")
    return values.astype(float, copy=False)


def _clock(data: GolfMetrics, event: str) -> tuple[list[int], int]:
    i = data.events.get(event)
    t = np.asarray(data.times)
    if t.ndim != 1 or t.dtype.kind not in "fiu" or len(t) < 2:
        raise ValueError("Expect a one-dimensional clock in seconds")
    if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(t):
        raise ValueError("Expected a recorded event index")
    origin = float(t[i])
    times = [_ns((float(x) - origin) * 1000) for x in t]
    if any(a >= b for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("Expected increasing timestamps at nanosecond resolution")
    return times, int(i)


def _distance(values: Array, first: int, last: int) -> float | None:
    mm = math.dist(values[first], values[last]) * 1000
    if math.isinf(mm):
        raise ValueError("Displacement exceeds the reporting range")
    return None if math.isnan(mm) else mm


def _measure(data: GolfMetrics, channel: MetricChannel, window: Window) -> Reading:
    times, event = _clock(data, window.event)
    values = _positions(channel, len(times))
    target = -_ns(window.before_ms)
    if target < times[0] or not event:
        return Reading(None, None, reason="Outside recording")
    first = min(range(event), key=lambda j: abs(times[j] - target))
    if abs(times[first] - target) > _ns(window.tolerance_ms):
        return Reading(None, None, reason="Outside timing tolerance")
    indices = (first, event)
    duration = -times[first] / 1e6
    center = _distance(values, first, event)
    if center is None:
        return Reading(None, duration, reason="Missing endpoint", indices=indices)
    r = window.radius
    if first < r or event + r >= len(times) or first + r >= event - r:
        return Reading(
            center,
            duration,
            reason="Shift out of bounds or endpoints meet",
            indices=indices,
        )
    distances = []
    intervals = []
    for a, b in product(
        range(first - r, first + r + 1), range(event - r, event + r + 1)
    ):
        reading = _distance(values, a, b)
        if reading is None:
            return Reading(
                center, duration, reason="Missing shifted endpoint", indices=indices
            )
        distances.append(reading)
        intervals.append((times[b] - times[a]) / 1e6)
    return Reading(
        center,
        duration,
        (min(distances), max(distances)),
        (min(intervals), max(intervals)),
        indices=indices,
    )


def compare_position(
    reference: GolfMetrics, player: GolfMetrics, key: str, window: Window
) -> Comparison:
    """Compare straight-line displacements without filling gaps or scaling time.

    The caller must verify that the named points, event conventions and
    calibrations are equivalent. No population or match status is inferred.
    """
    if not reference.world_frame.strip() or reference.world_frame != player.world_frame:
        raise ValueError("World frames must agree")
    a, b = reference.channels.get(key), player.channels.get(key)
    if not key.strip() or a is None or b is None or a.definition != b.definition:
        raise ValueError("Select the same defined channel in both recordings")
    return Comparison(_measure(reference, a, window), _measure(player, b, window))
