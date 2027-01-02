"""Rank the characteristic differences in a two-swing comparison (wire v1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Difference:
    """Largest-scoring axis of one group or interface quantity."""

    name: str
    quantity: str
    axis: str
    score: float  # RMS difference over RMS uncertainty
    peak_difference: float  # subject minus reference, body-size normalised
    unit: str
    event: str  # swing event nearest the peak
    cue: str
    determinable: bool
    estimated: bool


def _difference(trace: Mapping[str, Any], wire: Mapping[str, Any]) -> Difference:
    name, quantity, axis = trace["key"].split(".")
    values = trace["difference_normalised"]
    end = wire["events"].index("impact")  # the producer scores up to impact
    sample = max(
        (i for i, t in enumerate(wire["phase"]) if t <= end and values[i] is not None),
        key=lambda i: abs(values[i]),
    )
    peak, score = float(values[sample]), float(trace["score"])
    cue = "within uncertainty" if score <= 1.0 else ("lower", "higher")[peak > 0]
    unit, event = trace["normalised_unit"], int(round(wire["phase"][sample]))
    flags = bool(trace["determinable"]), bool(trace["estimated"])
    event_name = wire["events"][event]
    return Difference(name, quantity, axis, score, peak, unit, event_name, cue, *flags)


def rank(wire: Mapping[str, Any]) -> list[Difference]:
    """One row per name and quantity, largest score first.

    Traces without a score cannot be compared and are left out.
    Raises ValueError unless ``wire`` is a version 1 comparison.
    """
    if wire.get("version") != 1:
        raise ValueError(f"unsupported comparison: {wire.get('version')!r}")
    best: dict[tuple[str, str], Difference] = {}
    for trace in wire["traces"]:
        if trace["score"] is None:
            continue
        row = _difference(trace, wire)
        key = (row.name, row.quantity)
        if key not in best or row.score > best[key].score:
            best[key] = row
    return sorted(best.values(), key=lambda r: r.score, reverse=True)
