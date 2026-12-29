"""Impact-aligned comparison of two swing reports (#17825).

Every difference is the comparison minus the baseline. Impact is the shared zero
and time is never stretched, so each swing keeps its own elapsed milliseconds.
A difference counts only when it lies outside the combined error of both sides;
the command line, the API and the report pages all read that decision from here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from types import MappingProxyType
from typing import Any

import numpy as np

from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.biomechanics.percent_difference import percent_difference

from .capture_report import (
    AVERAGED,
    REPORT_VERSION,
    CurveSet,
    Document,
    SwingReading,
    nullable,
    read_report,
)

SWING_CHANGE, SHOT_TYPE = "swing_change", "shot_type"
AVERAGED_REFERENCE = "averaged_reference"
PAIRINGS: tuple[str, ...] = (SWING_CHANGE, SHOT_TYPE, AVERAGED_REFERENCE)
EXCEEDS, WITHIN = "exceeds_uncertainty", "within_uncertainty"
#: Signed angles have no meaningful zero to take a percentage of.
_RATIO_SCALE = ("_peak_speed", "_speed_gain")
_GRID_TOLERANCE_MS = 1e-6
_NOT_REPORTED: Mapping[str, Any] = MappingProxyType({"detail": "not reported"})


def _status(low: float, high: float) -> str:
    return EXCEEDS if low > 0 or high < 0 else WITHIN


def _event_rows(baseline: SwingReading, comparison: SwingReading) -> list[Document]:
    rows: list[Document] = []
    for name in baseline.events:
        if name not in comparison.events:
            continue
        first, second = baseline.events[name], comparison.events[name]
        delta = second.from_impact_ms - first.from_impact_ms
        limit = 0.0 if name == "Impact" else first.limit_ms + second.limit_ms
        low, high = delta - limit, delta + limit
        rows.append(
            {
                "name": name,
                "baseline_ms": first.from_impact_ms,
                "comparison_ms": second.from_impact_ms,
                "delta_ms": delta,
                "bounds_ms": [low, high],
                "status": "aligned" if name == "Impact" else _status(low, high),
            }
        )
    return sorted(rows, key=lambda row: row["baseline_ms"])


def _why_unavailable(first: Mapping[str, Any], second: Mapping[str, Any]) -> str | None:
    """Explain why two channels have no difference, or return ``None``."""
    absent = [
        f"{side}: {channel['detail']}"
        for side, channel in (("baseline", first), ("comparison", second))
        if "value" not in channel
    ]
    if absent:
        return "; ".join(absent)
    for key, label in (("units", "units"), ("event", "events")):
        if first.get(key) != second.get(key):
            return f"{label} differ: {first.get(key)} and {second.get(key)}"
    return None


def _metric_row(
    name: str, first: Mapping[str, Any], second: Mapping[str, Any]
) -> Document:
    row: Document = {
        "name": name,
        "units": first.get("units", second.get("units")),
        "event": first.get("event", second.get("event")),
        "baseline": first.get("value"),
        "comparison": second.get("value"),
        "baseline_provenance": first.get("provenance"),
        "comparison_provenance": second.get("provenance"),
        "delta": None,
        "bounds": None,
        "percent": None,
        "status": "unavailable",
        "reason": _why_unavailable(first, second),
    }
    if row["reason"] is not None:
        return row
    low = second["bounds"][0] - first["bounds"][1]
    high = second["bounds"][1] - first["bounds"][0]
    row |= {
        "delta": second["value"] - first["value"],
        "bounds": [low, high],
        "status": _status(low, high),
    }
    if name.endswith(_RATIO_SCALE):
        percent = percent_difference(first["value"], second["value"])
        row["percent"] = percent if math.isfinite(percent) else None
    return row


def _frame_change(values: Array) -> Array:
    """Largest change to a neighbouring frame, NaN where both are missing."""
    step = np.abs(np.diff(values))
    return np.fmax(np.append(np.nan, step), np.append(step, np.nan))


def _numeric_array(raw: Any, what: str) -> Array:
    """Return ``raw`` as a 1-D float array, rejecting bools and other kinds."""
    arr = np.asarray(raw)
    if arr.dtype.kind == "b" or arr.dtype.kind not in "fiu":
        raise ValueError(f"{what} must be a numeric array")
    return arr.astype(float, copy=False)


def _checked_clock(raw: Any, what: str) -> Array | None:
    """A finite, strictly increasing 1-D clock, or ``None`` when too short."""
    clock = _numeric_array(raw, what)
    if clock.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional")
    if len(clock) < 2:
        return None
    if not np.all(np.isfinite(clock)):
        raise ValueError(f"{what} must be finite")
    if not np.all(np.diff(clock) > 0.0):
        raise ValueError(f"{what} must be strictly increasing")
    return clock


def _checked_series(raw: Any, what: str, length: int, *, allow_nan: bool) -> Array:
    """A 1-D series matching the clock; infinities are always corrupt (#17870)."""
    arr = _numeric_array(raw, what)
    if arr.ndim != 1 or len(arr) != length:
        raise ValueError(f"{what} must have one value per clock sample")
    if np.any(np.isinf(arr)) or (not allow_nan and np.any(np.isnan(arr))):
        raise ValueError(f"{what} must not contain infinities")
    return arr


def _checked_impact(impact_ms: Any) -> tuple[float, float]:
    if isinstance(impact_ms, (str, bytes)) or not isinstance(impact_ms, Sequence):
        raise ValueError("impact_ms must be a pair of finite numbers")
    if len(impact_ms) != 2:
        raise ValueError("impact_ms must be a pair of finite numbers")
    values = []
    for value in impact_ms:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("impact_ms must not be boolean")
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("impact_ms must be a pair of finite numbers") from exc
        if not math.isfinite(number):
            raise ValueError("impact_ms must be finite")
        values.append(number)
    return values[0], values[1]


def _interp_finite(grid: Array, clock: Array, values: Array) -> Array:
    """Interpolate over finite samples only; NaN never leaks to neighbours.

    Clocks aligned at Impact differ by rounding, so the ends and the missing
    samples match within ``_GRID_TOLERANCE_MS``, as the overlap itself does.
    """
    finite = np.isfinite(values)
    if int(finite.sum()) < 2:
        return np.full(grid.shape, np.nan)
    finite_clock, missing = clock[finite], clock[~finite]
    low, high = grid - _GRID_TOLERANCE_MS, grid + _GRID_TOLERANCE_MS
    out = np.interp(grid, finite_clock, values[finite])
    out[(high < finite_clock[0]) | (low > finite_clock[-1])] = np.nan
    on_missing = np.searchsorted(missing, high, side="right") > np.searchsorted(
        missing, low, side="left"
    )
    out[on_missing] = np.nan
    return out


def _compare_curves(
    baseline: CurveSet, comparison: CurveSet, impact_ms: tuple[float, float]
) -> Document | None:
    """Subtract curves on the baseline's frames, where the two overlap."""
    impacts = _checked_impact(impact_ms)
    own_clock = _checked_clock(baseline.elapsed_ms, "baseline elapsed_ms")
    other_clock = _checked_clock(comparison.elapsed_ms, "comparison elapsed_ms")
    if own_clock is None or other_clock is None:
        return None
    own, other = own_clock - impacts[0], other_clock - impacts[1]
    inside = (own >= other[0] - _GRID_TOLERANCE_MS) & (
        own <= other[-1] + _GRID_TOLERANCE_MS
    )
    grid = own[inside]
    if len(grid) < 2:
        return None
    series = {}
    for name, (units, raw_values, raw_limits) in baseline.series.items():
        if name not in comparison.series or comparison.series[name][0] != units:
            continue
        _, raw_other_values, raw_other_limits = comparison.series[name]
        values = _checked_series(
            raw_values, f"{name} values", len(own_clock), allow_nan=True
        )
        limits = _checked_series(
            raw_limits, f"{name} limits", len(own_clock), allow_nan=True
        )
        other_values = _checked_series(
            raw_other_values,
            f"{name} comparison values",
            len(other_clock),
            allow_nan=True,
        )
        other_limits = _checked_series(
            raw_other_limits,
            f"{name} comparison limits",
            len(other_clock),
            allow_nan=True,
        )
        # Impact is known to one frame, so a steep curve may slide by that much.
        first_error = (limits + _frame_change(values))[inside]
        second_error = _interp_finite(
            grid, other, other_limits + _frame_change(other_values)
        )
        first, second = values[inside], _interp_finite(grid, other, other_values)
        delta, limit = second - first, first_error + second_error
        series[name] = {
            "units": units,
            "baseline": nullable(first),
            "comparison": nullable(second),
            "delta": nullable(delta),
            "limit": nullable(limit),
            "exceeds": [
                bool(abs(d) > e) if np.isfinite([d, e]).all() else None
                for d, e in zip(delta, limit, strict=True)
            ],
        }
    if not series:
        return None
    return {
        "from_impact_ms": grid.tolist(),
        "baseline_elapsed_ms": (grid + impacts[0]).tolist(),
        "comparison_elapsed_ms": (grid + impacts[1]).tolist(),
        "series": series,
    }


def _resolve_pairing(pairing: str | None, averaged: bool) -> str:
    if pairing is None:
        return AVERAGED_REFERENCE if averaged else SWING_CHANGE
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {', '.join(PAIRINGS)}")
    if (pairing == AVERAGED_REFERENCE) != averaged:
        raise ValueError(
            "averaged_reference is for comparisons with an averaged reference, "
            "and only for those"
        )
    return pairing


def _notes(
    baseline: SwingReading, comparison: SwingReading, averaged: bool, curves: bool
) -> list[str]:
    notes = []
    if averaged:
        notes.append(
            "An averaged reference supports event values only, "
            "not curves or sequence order."
        )
    elif not curves:
        notes.append("No curves are shown, because the two reports share none.")
    hands = {baseline.handedness, comparison.handedness} - {None}
    if len(hands) > 1:
        notes.append(
            "One golfer is right-handed and the other left-handed; "
            "lead and trail sides are matched."
        )
    return notes


def compare_reports(
    baseline: Any, comparison: Any, *, pairing: str | None = None
) -> Document:
    """Compare two reports and return a JSON document.

    Args:
        baseline: Swing report, capture manifest or averaged reference.
        comparison: The same. Differences are this one minus ``baseline``.
        pairing: ``swing_change`` (default) or ``shot_type``. A comparison with an
            averaged reference is always ``averaged_reference``.

    Raises:
        ValueError: For an invalid report or a pairing that does not fit it.
    """
    first, second = read_report(baseline), read_report(comparison)
    averaged = AVERAGED in (first.kind, second.kind)
    pairing = _resolve_pairing(pairing, averaged)
    names = list(first.metrics) + [n for n in second.metrics if n not in first.metrics]
    if averaged:
        reference = first if first.kind == AVERAGED else second
        names = [name for name in names if name in reference.metrics]
    curves = order = None
    if first.curves is not None and second.curves is not None:
        impacts = first.impact_ms, second.impact_ms
        curves = _compare_curves(first.curves, second.curves, impacts)
    if first.sequence_order is not None and second.sequence_order is not None:
        order = {
            "baseline": dict(first.sequence_order),
            "comparison": dict(second.sequence_order),
        }
    return {
        "kind": "comparison",
        "schema_version": REPORT_VERSION,
        "pairing": pairing,
        "sign": "comparison minus baseline",
        "baseline": {"kind": first.kind, "label": first.label},
        "comparison": {"kind": second.kind, "label": second.label},
        "events": _event_rows(first, second),
        "metrics": [
            _metric_row(
                name,
                first.metrics.get(name, _NOT_REPORTED),
                second.metrics.get(name, _NOT_REPORTED),
            )
            for name in names
        ],
        "sequence_order": order,
        "curves": curves,
        "notes": _notes(first, second, averaged, curves is not None),
    }
