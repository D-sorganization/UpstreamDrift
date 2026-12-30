"""One swing as a portable JSON report, and the reader for every input (#17825).

A swing report is the capture manifest plus what the manifest has no field for:
the curves behind its numbers, the peak order in each sequence convention, and
the lines a page draws to play the swing back.
``read_report`` accepts three documents and nothing else:

- a swing report, as written by :func:`capture_report`;
- a bare capture manifest, which is a swing without curves or peak order;
- an averaged reference, which holds event values only. Averaging blurs timing
  between swings, so it can carry neither curves nor a sequence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.shared.python.biomechanics.conventions import (
    ORDER_CONVENTIONS,
    finite_scalar,
)
from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.reporting.curve_limits import (
    MAX_CURVE_CHANNELS,
    MAX_CURVE_FRAMES,
)

from .capture import SwingCapture
from .capture_curves import SEQUENCE_SEGMENTS
from .capture_manifest import analyze_capture
from .manifest import validate_manifest, validate_metrics

REPORT_VERSION = "1.0.0"
SWING, AVERAGED = "swing", "averaged"
ORDER_CHECKS = ("consistent", "differs", "unresolved")

Document = dict[str, Any]


@dataclass(frozen=True)
class EventTime:
    """Time from Impact and the largest error of that time, in milliseconds."""

    from_impact_ms: float
    limit_ms: float


@dataclass(frozen=True)
class CurveSet:
    """Curves on one capture clock. Missing samples are NaN.

    ``series`` maps a name to ``(units, values, limits)``.
    """

    elapsed_ms: Array
    series: Mapping[str, tuple[str, Array, Array]]


@dataclass(frozen=True)
class SwingReading:
    """A validated report, ready to print or compare."""

    kind: Literal["swing", "averaged"]
    label: str
    events: Mapping[str, EventTime]
    metrics: Mapping[str, Mapping[str, Any]]
    document: Document
    impact_ms: float = 0.0
    handedness: str | None = None
    sequence_order: Mapping[str, Any] | None = None
    curves: CurveSet | None = None


def nullable(values: Array) -> list[float | None]:
    """Encode a series for JSON, where a missing sample is ``null``."""
    return [float(v) if np.isfinite(v) else None for v in values]


def _playback(capture: SwingCapture, elapsed_ms: list[float]) -> Document | None:
    """Encode the drawn lines to a tenth of a millimetre; a missing point is null."""
    if not capture.lines_m:
        return None
    lines = {}
    for name, line in capture.lines_m.items():
        points: list[Any] = np.round(line, 4).tolist()
        missing = ~np.isfinite(line).all(axis=2)
        for frame, index in np.argwhere(missing).tolist():
            points[frame][index] = None
        lines[name] = points
    return {"elapsed_ms": elapsed_ms, "lines": lines}


def capture_report(capture: SwingCapture, *, label: str) -> Document:
    """Analyze one capture and return its report as a JSON document.

    Raises:
        ValueError: For an empty label or a capture that cannot be analyzed.
    """
    result = analyze_capture(capture)
    sequence = result.sequence
    limit_rad = capture.context.rotation_limit_rad
    series = {}
    for name, curve in result.curves.items():
        # A value without an error, or an error without a value, says nothing.
        seen = np.isfinite(curve.values) & np.isfinite(curve.slope)
        series[name] = {
            "units": curve.units,
            "values": nullable(np.where(seen, curve.values, np.nan)),
            "limits": nullable(np.where(seen, curve.slope * limit_rad, np.nan)),
        }
    elapsed_ms = ((capture.times_s - capture.times_s[0]) * 1e3).tolist()
    document = {
        "kind": SWING,
        "schema_version": REPORT_VERSION,
        "label": label,
        "manifest": result.manifest.to_dict(),
        "sequence_order": {
            "check": sequence.order_check,
            "order": {
                convention.value: list(names)
                for convention, names in sequence.peak_order.items()
            },
        },
        "curves": {"elapsed_ms": elapsed_ms, "series": series},
        "playback": _playback(capture, elapsed_ms),
    }
    return read_report(document).document


def object_with(value: Any, keys: set[str], where: str) -> Document:
    """Return ``value`` if it is an object with exactly these keys."""
    if type(value) is not dict:
        raise ValueError(f"{where} must be a JSON object")
    if set(value) != keys:
        wrong = sorted(map(str, set(value) ^ keys))
        raise ValueError(f"{where} has missing or unknown fields: {', '.join(wrong)}")
    return value


def text(value: Any, where: str) -> str:
    """Return ``value`` if it is non-empty text."""
    if type(value) is not str or not value.strip():
        raise ValueError(f"{where} must be non-empty text")
    return value


def _numbers(value: Any, where: str, count: int | None = None) -> Array:
    """Read a JSON list of finite numbers; ``None`` becomes NaN."""
    if type(value) is not list or (count is not None and len(value) != count):
        raise ValueError(f"{where} must be a list of the right length")
    if len(value) > MAX_CURVE_FRAMES:
        raise ValueError(f"{where} must have at most {MAX_CURVE_FRAMES} frames")
    return np.array(
        [np.nan if item is None else finite_scalar(item, where) for item in value],
        dtype=float,
    )


def _clock(value: Any, where: str) -> Array:
    clock = _numbers(value, f"{where}/elapsed_ms")
    if len(clock) < 2 or not clock[0] >= 0 or not (np.diff(clock) > 0).all():
        raise ValueError(f"{where}/elapsed_ms must increase from zero or later")
    return clock


def _check_playback(value: Any) -> None:
    doc = object_with(value, {"elapsed_ms", "lines"}, "playback")
    count = len(_clock(doc["elapsed_ms"], "playback"))
    if type(doc["lines"]) is not dict or not doc["lines"]:
        raise ValueError("playback/lines must be a JSON object with a line to draw")
    for name, frames in doc["lines"].items():
        where = f"playback/lines/{name}"
        if type(frames) is not list or len(frames) != count:
            raise ValueError(f"{where} must be a list with one entry per frame")
        if any(type(points) is not list for points in frames):
            raise ValueError(f"{where} must list the points of each frame")
        if len(frames[0]) < 2 or len({len(points) for points in frames}) != 1:
            raise ValueError(f"{where} needs the same two or more points every frame")
        for point in (p for points in frames for p in points if p is not None):
            if np.isnan(_numbers(point, where, 3)).any():
                raise ValueError(f"{where} must give each point as X, Y and Z")


def _read_curves(value: Any) -> CurveSet:
    """Read the curves; both size limits apply before any array is allocated."""
    doc = object_with(value, {"elapsed_ms", "series"}, "curves")
    if type(doc["series"]) is not dict:
        raise ValueError("curves/series must be a JSON object")
    if len(doc["series"]) > MAX_CURVE_CHANNELS:
        raise ValueError(
            f"curves/series must have at most {MAX_CURVE_CHANNELS} channels"
        )
    clock = _clock(doc["elapsed_ms"], "curves")
    series = {}
    for name, item in doc["series"].items():
        where = f"curves/series/{name}"
        curve = object_with(item, {"units", "values", "limits"}, where)
        values = _numbers(curve["values"], where, len(clock))
        limits = _numbers(curve["limits"], where, len(clock))
        if (limits < 0).any() or (np.isnan(values) != np.isnan(limits)).any():
            raise ValueError(f"{where} needs one non-negative limit for each value")
        series[name] = text(curve["units"], f"{where}/units"), values, limits
    return CurveSet(elapsed_ms=clock, series=series)


def _read_order(value: Any) -> Document:
    doc = object_with(value, {"check", "order"}, "sequence_order")
    if doc["check"] not in ORDER_CHECKS:
        raise ValueError(f"sequence_order/check must be one of {ORDER_CHECKS}")
    conventions = {convention.value for convention in ORDER_CONVENTIONS}
    orders = object_with(doc["order"], conventions, "sequence_order/order")
    if any(type(names) is not list for names in orders.values()):
        raise ValueError("sequence_order/order must list segment names")
    segments = sorted(next(iter(orders.values())), key=str)
    if (
        any(sorted(names, key=str) != segments for names in orders.values())
        or not set(map(str, segments)) <= set(SEQUENCE_SEGMENTS)
        or len(set(map(str, segments))) != len(segments)
    ):
        raise ValueError("sequence_order must rank the same known segments each time")
    return doc


def _read_swing(value: Document) -> SwingReading:
    keys = {
        "kind",
        "schema_version",
        "label",
        "manifest",
        "sequence_order",
        "curves",
        "playback",
    }
    # Reports saved before playback existed have no such field.
    doc = object_with({"playback": None} | value, keys, "swing report")
    if doc["playback"] is not None:
        _check_playback(doc["playback"])
    manifest = validate_manifest(doc["manifest"])
    offset, frame = (manifest.clock[k] for k in ("impact_offset_ms", "dt_ms"))
    return SwingReading(
        kind="swing",
        label=text(doc["label"], "label"),
        events={
            name: EventTime(event["elapsed_ms"] + offset, frame)
            for name, event in manifest.events.items()
        },
        metrics={
            **manifest.metrics,
            "shaft_lead_lag": manifest.shaft["lead_lag"],
            "shaft_toe_up_droop": manifest.shaft["toe_up_droop"],
        },
        document={**doc, "manifest": manifest.to_dict()},
        impact_ms=-offset,
        handedness=manifest.handedness,
        sequence_order=(
            None
            if doc["sequence_order"] is None
            else _read_order(doc["sequence_order"])
        ),
        curves=None if doc["curves"] is None else _read_curves(doc["curves"]),
    )


def _read_averaged(value: Document) -> SwingReading:
    keys = {"kind", "schema_version", "label", "sample_count", "events", "metrics"}
    doc = object_with(value, keys, "averaged reference")
    if type(doc["sample_count"]) is not int or doc["sample_count"] < 2:
        raise ValueError("sample_count must be a whole number of two or more swings")
    if type(doc["events"]) is not dict:
        raise ValueError("events must be a JSON object")
    events = {}
    for name, item in doc["events"].items():
        where = f"events/{name}"
        event = object_with(item, {"from_impact_ms", "limit_ms"}, where)
        events[name] = EventTime(
            finite_scalar(event["from_impact_ms"], where),
            finite_scalar(event["limit_ms"], where),
        )
        if events[name].limit_ms < 0:
            raise ValueError(f"{where}/limit_ms must not be negative")
    if "Impact" in events and events["Impact"] != EventTime(0.0, 0.0):
        raise ValueError("events/Impact must be zero, because it is the time origin")
    validate_metrics(doc["metrics"], events)
    for name, channel in doc["metrics"].items():
        if "event" not in channel or name.startswith("sequence_"):
            raise ValueError(
                f"metrics/{name}: an averaged reference may hold only an event value"
            )
    return SwingReading(
        kind="averaged",
        label=text(doc["label"], "label"),
        events=events,
        metrics=doc["metrics"],
        document=doc,
    )


def read_report(document: Any) -> SwingReading:
    """Validate a swing report, capture manifest or averaged reference.

    Postcondition: ``reading.document`` is a complete report that reads back to
    the same document.

    Raises:
        ValueError: If the document is none of these or breaks its contract.
    """
    if type(document) is not dict:
        raise ValueError("a report must be a JSON object")
    if "kind" not in document and "clock" in document:
        document = {
            "kind": SWING,
            "schema_version": REPORT_VERSION,
            "label": "Unnamed Swing",
            "manifest": document,
            "sequence_order": None,
            "curves": None,
        }
    readers = {SWING: _read_swing, AVERAGED: _read_averaged}
    kind = document.get("kind")
    if type(kind) is not str or kind not in readers:
        raise ValueError(
            "expected a swing report, a capture manifest or an averaged reference"
        )
    if document.get("schema_version") != REPORT_VERSION:
        raise ValueError(f"schema_version must be {REPORT_VERSION}")
    return readers[kind](document)
