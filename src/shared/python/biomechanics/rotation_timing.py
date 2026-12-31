"""Event-relative timing of integrated rotational travel from GolfMetrics.

Integrate the linearly interpolated *speed magnitude* between observed samples.
Angular travel depends on the interval. It is neither signed turn nor a net
joint angle. A missing interval invalidates the measurement for that window.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from io import StringIO
from numbers import Integral, Real

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .golf_trajectory import Array, GolfMetrics, MetricChannel

_CLOCK_EPS_MS = 1e-6


@dataclass(frozen=True)
class RotationTiming:
    """One self-describing window. All times are relative to the named event."""

    source: str
    channel: str
    label: str
    frame: str
    definition: str
    mode: str
    calibration: str
    event: str
    start_ms: float
    end_ms: float
    central_fraction: float
    cadence_ms: float
    max_gap_ms: float
    samples: int
    total_deg: float | None = None
    fraction_at_event: float | None = None
    early_ms: float | None = None
    middle_ms: float | None = None
    late_ms: float | None = None
    reason: str | None = None

    @property
    def span_ms(self) -> float | None:
        """Return the duration occupied by the selected central fraction."""
        if self.early_ms is None or self.late_ms is None:
            return None
        return self.late_ms - self.early_ms


def _clock(metrics: GolfMetrics, event: str) -> Array:
    """Require ordered finite timestamps and a real sample anchor."""
    time = np.asarray(metrics.times, dtype=float)
    index = metrics.events.get(event)
    if (
        not event
        or not isinstance(index, Integral)
        or isinstance(index, bool)
        or not 0 <= index < time.size
    ):
        raise ValueError(f"Invalid or absent event {event!r}")
    if time.ndim != 1 or time.size < 2 or not np.isfinite(time).all():
        raise ValueError("Expected a finite one-dimensional sample clock")
    with np.errstate(over="ignore", invalid="ignore"):
        relative = (time - time[int(index)]) * 1000
        dt = np.diff(relative)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Expected a strictly increasing finite event clock")
    return relative


def _magnitude(channel: MetricChannel, n: int) -> tuple[Array, str]:
    """Support recorded speed magnitudes and three-component angular velocity."""
    if channel.unit != "rad/s":
        raise ValueError("Expected angular speed in rad/s")
    values = np.asarray(channel.values, dtype=float)
    if values.shape == (n,):
        return values, "speed"
    if values.shape == (n, 3):
        return np.hypot.reduce(values, axis=1), "vector norm"
    raise ValueError(
        "Expected one speed or three angular velocity components per timestamp"
    )


def _finite(value: float) -> float:
    """Reject booleans and non-finite or non-numeric options before arithmetic."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("Timing settings must be finite numbers")
    return float(value)


def _crossing(time: Array, speed: Array, cumulative: Array, q: float) -> float:
    """Invert a linear-speed segment exactly. Choose the start of a plateau."""
    # A few ulps of accumulated area can otherwise skip a whole zero-speed interval.
    tolerance = min(8 * np.finfo(float).eps, q / 2)
    j = int(np.searchsorted(cumulative, q - tolerance))
    if abs(cumulative[j] - q) <= tolerance:
        return float(time[j])
    i = j - 1
    proportion = (q - cumulative[i]) / (cumulative[j] - cumulative[i])
    a, b = speed[i], speed[j]
    # The speed at the crossing follows from integrating a linear ramp. This
    # form avoids subtracting nearly equal roots and handles constant speed.
    at_crossing = math.sqrt((1 - proportion) * a * a + proportion * b * b)
    part = proportion * (a + b) / (a + at_crossing)
    return float(time[i] + part * (time[j] - time[i]))


def _integrate(report: RotationTiming, time: Array, speed: Array) -> RotationTiming:
    """Clip the supported interval and compute fractions with the actual sample clock."""
    a, b = report.start_ms, report.end_ms
    if time[0] > a + _CLOCK_EPS_MS or time[-1] < b - _CLOCK_EPS_MS:
        return replace(report, reason="The recording does not cover this interval.")
    i = max(0, int(np.searchsorted(time, a + _CLOCK_EPS_MS, side="right")) - 1)
    j = min(time.size - 1, int(np.searchsorted(time, b - _CLOCK_EPS_MS)))
    t, v = time[i : j + 1], speed[i : j + 1]
    if len(t) < 2 or np.any(np.diff(t) > report.max_gap_ms + _CLOCK_EPS_MS):
        return replace(report, reason="A time gap crosses this interval.")
    if not np.isfinite(v).all():
        return replace(report, reason="The interval contains missing angular speed.")
    if np.any(v < 0):
        return replace(
            report, reason="Negative scalar values require a speed magnitude."
        )
    inner = t[(t > a + _CLOCK_EPS_MS) & (t < b - _CLOCK_EPS_MS)]
    knots = np.unique(np.r_[a, inner, 0.0, b])
    velocity = np.interp(knots, t, v)
    scale = float(np.max(velocity))
    if not scale:
        return replace(report, reason="No rotational motion in this interval.")
    unit_speed = velocity / scale
    area = cumulative_trapezoid(unit_speed, knots, initial=0)
    total = math.degrees(float(area[-1]) / 1000.0 * scale)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Unrepresentable angular travel")
    cumulative = area / area[-1]
    q = (1 - report.central_fraction) / 2
    crossings = [_crossing(knots, unit_speed, cumulative, r) for r in (q, 0.5, 1 - q)]
    early, middle, late = crossings
    if not a <= early <= middle <= late <= b:
        raise ArithmeticError("Angular travel crossings are out of order")
    return replace(
        report,
        total_deg=total,
        early_ms=early,
        middle_ms=middle,
        late_ms=late,
        fraction_at_event=float(cumulative[np.searchsorted(knots, 0.0)]),
    )


def rotation_timing(
    metrics: GolfMetrics,
    channel: str,
    *,
    event: str,
    window_ms: tuple[float, float] = (-100.0, 100.0),
    central_fraction: float = 0.5,
    max_gap_ms: float | None = None,
) -> RotationTiming:
    """Locate the first crossings of a central fraction and halfway point.

    Supply a scalar speed magnitude or a three-component angular velocity in
    rad/s. Times are seconds in GolfMetrics. The default gap ceiling is 1.5
    times the recording's median cadence. Counts include only original sample
    timestamps inside the window, including endpoints. No smoothing is applied.
    """
    if not isinstance(metrics, GolfMetrics) or channel not in metrics.channels:
        raise ValueError(f"Unknown angular speed channel {channel!r}")
    a, b = map(_finite, window_ms)
    fraction = _finite(central_fraction)
    if not a <= 0 <= b or b - a <= _CLOCK_EPS_MS or not 0 < fraction < 1:
        raise ValueError(
            "Choose an interval containing the event and a fraction between zero and one"
        )
    clock = _clock(metrics, event)
    cadence = float(np.median(np.diff(clock)))
    ceiling = _finite(1.5 * cadence if max_gap_ms is None else max_gap_ms)
    if ceiling <= 0:
        raise ValueError("Use a positive gap ceiling")
    signal = metrics.channels[channel]
    speed, mode = _magnitude(signal, len(clock))
    samples = int(
        np.count_nonzero((clock >= a - _CLOCK_EPS_MS) & (clock <= b + _CLOCK_EPS_MS))
    )
    report = RotationTiming(
        source=metrics.source,
        channel=channel,
        label=signal.label or channel,
        frame=signal.frame,
        definition=signal.definition,
        mode=mode,
        calibration=metrics.calibration_id,
        event=event,
        start_ms=a,
        end_ms=b,
        central_fraction=fraction,
        cadence_ms=cadence,
        max_gap_ms=ceiling,
        samples=samples,
    )
    return _integrate(report, clock, speed)


def timing_csv(results: Sequence[RotationTiming]) -> str:
    """Return full-precision settings, crossings and support with safe text fields."""
    output = StringIO(newline="")
    columns = [field.name for field in fields(RotationTiming)] + ["span_ms"]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for result in results:
        row = asdict(result)
        row["span_ms"] = result.span_ms
        for key, value in row.items():
            if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@")
            ):
                row[key] = "'" + value
        writer.writerow(row)
    return output.getvalue()
