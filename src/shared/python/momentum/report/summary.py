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
    sample = max(
        (i for i, v in enumerate(values) if v is not None),
        key=lambda i: abs(values[i]),
    )
    peak, score = float(values[sample]), float(trace["score"])
    direction = "higher" if peak > 0 else "lower"
    cue = "within uncertainty" if score <= 1.0 else direction
    return Difference(
        name,
        quantity,
        axis,
        score,
        peak,
        trace["normalised_unit"],
        wire["events"][int(round(wire["phase"][sample]))],
        cue,
        bool(trace["determinable"]),
        bool(trace["estimated"]),
    )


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
