"""Plot data series for the grip force and couple plots (GCV-10, #11716).

Pure data, no GUI: both the PyQt widget and ``GET /api/analysis/grip-wrench``
(and so the web charts) read the same :class:`GripPlotSeries`.  Every wrench is
the loading exerted **by the hand on the club** in the world frame; the couple
is about the grip midpoint (see :mod:`grip_wrench`).  A sample that cannot be
computed is ``None`` in the JSON form (NaN in the arrays), never zero, and
``split_method`` records how the left/right split was obtained.

Traces (each ``{"x", "y", "z", "magnitude"}`` lists, unit in ``TRACE_UNITS``):

* ``left_force_n``, ``right_force_n``, ``net_force_n`` - per hand and net at the
  midpoint;
* ``couple_nm`` (world) and ``couple_local_nm`` (club-local, when a rotation was
  supplied to the analysis);
* ``contact_force_moment_nm`` (moments of force of the hand forces) and
  ``applied_free_torque_nm`` (sum of the hand free torques): the split of the
  couple;
* ``mof_left_nm``, ``mof_right_nm``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from typing import Any

import numpy as np

from src.shared.python.biomechanics.grip_wrench import GripAnalysis, GripSeries

__all__ = [
    "TRACE_LABELS",
    "TRACE_UNITS",
    "GripPlotSeries",
    "build_grip_plot_series",
    "plot_series_to_json",
    "series_from_payload",
]

# A recording or an unspecified allocation does not identify a hand split.
# Each allowed method names a solver convention or a declared grip model.
_MODEL_SPLITS = frozenset(
    {
        "efc_force",
        "constraint_multiplier",
        "bushing",
        "contact",
        "loop_nullspace_family",
    }
)
_SPLIT_LABELS = {
    "left_force_n": "Left Hand Force",
    "right_force_n": "Right Hand Force",
    "contact_force_moment_nm": "Contact Force Moment",
    "applied_free_torque_nm": "Applied Free Torque",
    "mof_left_nm": "Left Moment of Force",
    "mof_right_nm": "Right Moment of Force",
}
TRACE_LABELS: dict[str, str] = {
    "net_force_n": "Net Force at Midpoint",
    "couple_nm": "Couple at Midpoint (World)",
    "couple_local_nm": "Couple at Midpoint (Club)",
    **{key: f"{label} (Model Assumption)" for key, label in _SPLIT_LABELS.items()},
}
TRACE_UNITS: dict[str, str] = {
    k: ("N" if k.endswith("_n") else "N*m") for k in TRACE_LABELS
}

#: GripSeries attribute behind every trace.
_ATTR: dict[str, str] = {
    "left_force_n": "left_force_n",
    "right_force_n": "right_force_n",
    "net_force_n": "net_force_n",
    "couple_nm": "couple_nm",
    "couple_local_nm": "couple_local_nm",
    "contact_force_moment_nm": "contact_force_moment_nm",
    "applied_free_torque_nm": "applied_free_torque_nm",
    "mof_left_nm": "mof_left_nm",
    "mof_right_nm": "mof_right_nm",
}


def _none_if_nan(values: np.ndarray) -> list[float | None]:
    return [None if not math.isfinite(float(v)) else float(v) for v in values]


def _trace(arr: np.ndarray) -> dict[str, list[float | None]]:
    mag = np.linalg.norm(arr, axis=1)  # NaN rows stay NaN
    return {
        "x": _none_if_nan(arr[:, 0]),
        "y": _none_if_nan(arr[:, 1]),
        "z": _none_if_nan(arr[:, 2]),
        "magnitude": _none_if_nan(mag),
    }


@dataclass(frozen=True)
class GripPlotSeries:
    """Time series ready to plot; ``None`` entries are unavailable samples."""

    time_s: tuple[float, ...]
    traces: Mapping[str, Mapping[str, list[float | None]]]
    split_method: str
    split_method_by_sample: tuple[str, ...]
    unavailable_reasons: tuple[str, ...]
    available: bool
    reason: str = ""
    events: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (``None`` for unavailable samples, no NaN)."""
        return {
            "available": self.available,
            "reason": self.reason or None,
            "time_s": list(self.time_s),
            "split_method": self.split_method,
            "split_method_by_sample": list(self.split_method_by_sample),
            "unavailable_reasons": list(self.unavailable_reasons),
            "events": dict(self.events),
            "units": dict(TRACE_UNITS),
            "labels": dict(TRACE_LABELS),
            "traces": {
                k: {a: list(v) for a, v in t.items()} for k, t in self.traces.items()
            },
        }


def _summary_method(methods: Sequence[str]) -> str:
    seen = sorted(set(methods))
    return seen[0] if len(seen) == 1 else "mixed"


def _withhold_unsupported_splits(
    traces: Mapping[str, Mapping[str, list[float | None]]],
    methods: Sequence[str],
    reasons: Sequence[str],
) -> tuple[str, ...]:
    """Mask split-dependent values in newly built or copied trace lists only."""
    result = list(reasons)
    for index, method in enumerate(methods):
        if method in _MODEL_SPLITS:
            continue
        withheld = False
        for name in _SPLIT_LABELS:
            for values in traces.get(name, {}).values():
                if values[index] is not None:
                    values[index] = None
                    withheld = True
        if withheld:
            note = "Hand split withheld because the load-sharing assumption is unknown."
            result[index] = " ".join(filter(None, (result[index], note)))
    return tuple(result)


def build_grip_plot_series(
    time_s: Sequence[float],
    analyses: Sequence[GripAnalysis],
    *,
    events: Mapping[str, float] | None = None,
) -> GripPlotSeries:
    """Stack ``analyses`` into plot traces.

    Args:
        time_s: strictly one finite time per analysis.
        analyses: one :class:`GripAnalysis` per sample.
        events: named event times (for example ``{"impact": 0.9}``) drawn as
            markers.

    Postconditions: every trace has ``len(time_s)`` entries; a sample whose
    quantity is unavailable is ``None``; ``available`` is False only when no
    sample has a net force.

    Raises:
        ValueError: on empty input, a length mismatch or a non-finite
            time/event.
    """
    if len(time_s) == 0 or len(time_s) != len(analyses):
        raise ValueError("time_s and analyses must be non-empty and equal length")
    times = np.asarray(time_s, dtype=np.float64)
    if not np.isfinite(times).all():
        raise ValueError("time_s must be finite")
    ev = {str(k): float(v) for k, v in (events or {}).items()}
    if not all(math.isfinite(v) for v in ev.values()):
        raise ValueError("event times must be finite")
    series = GripSeries.from_analyses(times.tolist(), analyses)
    traces = {name: _trace(getattr(series, attr)) for name, attr in _ATTR.items()}
    any_net = any(v is not None for v in traces["net_force_n"]["x"])
    reasons = [a.unavailable_reason for a in analyses if a.unavailable_reason]
    return GripPlotSeries(
        time_s=tuple(float(t) for t in times),
        traces=traces,
        split_method=_summary_method(series.split_method),
        split_method_by_sample=series.split_method,
        unavailable_reasons=_withhold_unsupported_splits(
            traces, series.split_method, series.unavailable_reason
        ),
        available=any_net,
        reason="" if any_net else (reasons[0] if reasons else "no grip data"),
        events=ev,
    )


def plot_series_to_json(series: GripPlotSeries) -> str:
    """Strict JSON text (``allow_nan=False``) of ``series``."""
    return json.dumps(series.to_dict(), allow_nan=False)


def series_from_payload(payload: Mapping[str, Any]) -> GripPlotSeries:
    """Rebuild a :class:`GripPlotSeries` from its ``to_dict`` / API form.

    Per-sample methods take precedence over a legacy series-wide declaration.
    Only net quantities survive where the split assumption is unknown.

    Raises:
        ValueError: for missing data, malformed trace components or sample
            metadata that cannot be aligned with the time axis.
    """
    if "time_s" not in payload or "traces" not in payload:
        raise ValueError("grip payload needs 'time_s' and 'traces'")
    n = len(payload["time_s"])
    traces: dict[str, dict[str, list[float | None]]] = {}
    for name, trace in payload["traces"].items():
        if name not in TRACE_LABELS:
            continue
        missing = [a for a in ("x", "y", "z", "magnitude") if a not in trace]
        if missing or any(len(trace[a]) != n for a in trace):
            raise ValueError(f"trace {name!r} is malformed (missing {missing})")
        traces[name] = {a: list(v) for a, v in trace.items()}
    summary = str(payload.get("split_method", "unavailable"))
    methods = payload.get("split_method_by_sample", ())
    reasons = payload.get("unavailable_reasons", ())
    for key, values in (
        ("split_method_by_sample", methods),
        ("unavailable_reasons", reasons),
    ):
        if (
            not isinstance(values, (list, tuple))
            or len(values) not in (0, n)
            or not all(isinstance(value, str) for value in values)
        ):
            raise ValueError(f"{key} must contain one string per sample or be empty")
    methods = tuple(methods) or (summary,) * n
    return GripPlotSeries(
        time_s=tuple(float(t) for t in payload["time_s"]),
        traces=traces,
        split_method=_summary_method(methods) if methods else summary,
        split_method_by_sample=methods,
        unavailable_reasons=_withhold_unsupported_splits(
            traces, methods, reasons or ("",) * n
        ),
        available=bool(payload.get("available", True)),
        reason=str(payload.get("reason") or ""),
        events={str(k): float(v) for k, v in dict(payload.get("events") or {}).items()},
    )
