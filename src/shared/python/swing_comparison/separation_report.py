"""Compare horizontal upper-trunk and shoulder-girdle separation at one event.

Each trial retains its own clock. Session summaries include only players
comparable with the reference under both marker definitions. Existing turn
angles and the legacy stretch metric are unchanged.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import median

import numpy as np

from .events import SwingEvents
from .turn import LineTurn, TurnMetrics

Pair = tuple[str, str]
_EVENTS = ("address", "top", "impact", "finish")


@dataclass(frozen=True)
class TurnTrial:
    """Named measurement with its original swing event indices and times."""

    name: str
    turns: TurnMetrics
    events: SwingEvents


@dataclass(frozen=True)
class SeparationRow:
    """One observed sample. All signed differences use degrees, B minus A."""

    name: str
    frame_index: int
    time_s: float
    pelvis_points: Pair | None
    trunk_points: Pair | None
    shoulder_points: Pair | None
    filled_marker_frames: int
    trunk_deg: float | None
    shoulder_deg: float | None
    method_difference_deg: float | None
    trunk_delta_deg: float | None = None
    shoulder_delta_deg: float | None = None
    trunk_note: str = ""
    shoulder_note: str = ""

    @property
    def comparable(self) -> bool:
        """Both methods have defined reference differences."""
        return self.trunk_delta_deg is not None and self.shoulder_delta_deg is not None

    @property
    def reversed_direction(self) -> bool:
        """Opposite signs at the chart's one-decimal precision, not a significance test."""
        a, b = self.trunk_delta_deg, self.shoulder_delta_deg
        return a is not None and b is not None and round(a, 1) * round(b, 1) < 0


@dataclass(frozen=True)
class SeparationReport:
    """Complete-case session summary with unpooled reference and raw event values."""

    event: str
    reference: SeparationRow
    players: tuple[SeparationRow, ...]

    @property
    def paired_count(self) -> int:
        """Count of player swings that support both comparisons."""
        return sum(p.comparable for p in self.players)

    @property
    def reversals(self) -> int:
        """Count of paired swings with opposite displayed reference differences."""
        return sum(p.reversed_direction for p in self.players)

    @property
    def median_trunk_deg(self) -> float | None:
        """Median upper trunk minus pelvis across paired players."""
        return _median([r.trunk_deg for r in self.players if r.comparable])

    @property
    def median_shoulder_deg(self) -> float | None:
        """Median shoulder girdle minus pelvis across paired players."""
        return _median([r.shoulder_deg for r in self.players if r.comparable])

    @property
    def median_method_difference_deg(self) -> float | None:
        """Median of the paired shoulder-minus-trunk differences."""
        return _median([r.method_difference_deg for r in self.players if r.comparable])

    def to_json(self) -> str:
        """Serialize inputs, marker provenance, support and medians. Missing values become null."""
        data = asdict(self)
        data["summary"] = {
            "paired_count": self.paired_count,
            "reversals": self.reversals,
            "median_trunk_deg": self.median_trunk_deg,
            "median_shoulder_deg": self.median_shoulder_deg,
            "median_method_difference_deg": self.median_method_difference_deg,
        }
        return json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)


def _median(values: list[float | None]) -> float | None:
    """Return no estimate for an empty comparison set."""
    usable = [v for v in values if v is not None]
    return float(median(usable)) if usable else None


def _check_trial(trial: TurnTrial, event: str) -> int:
    """Check the actual sample identity before reading any event value."""
    if not isinstance(trial, TurnTrial):
        raise TypeError("Expected a TurnTrial")
    if (
        not isinstance(trial.name, str)
        or not trial.name.strip()
        or not trial.name.isprintable()
    ):
        raise ValueError("Use a printable, non-empty trial name")
    return _event_sample(trial.turns, trial.events, event)


def _event_sample(turns: TurnMetrics, events: SwingEvents, event: str) -> int:
    """Verify that all turn lines and the selected events share a sample clock."""
    t = turns.pelvis.t
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected a finite, increasing turn clock")
    for line in turns.lines().values():
        if not np.array_equal(t, line.t) or line.turn_deg.shape != t.shape:
            raise ValueError("Turn lines must share a clock and length")
        if line.address_idx != events.address_idx and line.status != "unavailable":
            raise ValueError("Turn address differs from the event clock")
    for key in ("address", event):
        index = getattr(events, key + "_idx")
        time = getattr(events, key + "_time")
        if (
            not isinstance(index, (int, np.integer))
            or not 0 <= index < len(t)
            or not math.isclose(t[index], time, rel_tol=0, abs_tol=1e-9)
        ):
            raise ValueError(f"{key} time or index is outside the source clock")
    return int(index)


def _value(
    line: LineTurn, pelvis: LineTurn, separation: LineTurn, index: int
) -> float | None:
    """Read an existing separation only when both constituents are present."""
    if any(
        channel.status == "unavailable" or not math.isfinite(channel.turn_deg[index])
        for channel in (line, pelvis, separation)
    ):
        return None
    angle = float(separation.turn_deg[index])
    expected = float(line.turn_deg[index] - pelvis.turn_deg[index])
    if not math.isclose(angle, expected, abs_tol=1e-9):
        raise ValueError("Separation disagrees with its source turn lines")
    return angle


def _contrast(
    value: float | None,
    baseline: float | None,
    source: tuple[Pair | None, ...],
    target: tuple[Pair | None, ...],
) -> tuple[float | None, str]:
    """Require the same named upper and lower landmarks for a reference difference."""
    if value is None:
        return None, "Player unavailable"
    if baseline is None:
        return None, "Reference unavailable"
    if None in source or source != target:
        return None, "Landmark mismatch"
    return value - baseline, ""


def _observe(
    trial: TurnTrial, event: str, reference: SeparationRow | None = None
) -> SeparationRow:
    """Build one marker-specific row without interpolation or event detection."""
    k = _check_trial(trial, event)
    turns = trial.turns
    pelvis, upper, shoulder = turns.pelvis, turns.upper_trunk, turns.shoulder_girdle
    a = _value(upper, pelvis, turns.x_factor, k)
    b = _value(shoulder, pelvis, turns.x_factor_shoulder_girdle, k)
    da, db = None, None
    note_a = "Unavailable" if a is None else ""
    note_b = "Unavailable" if b is None else ""
    if reference is not None:
        da, note_a = _contrast(
            a,
            reference.trunk_deg,
            (upper.points, pelvis.points),
            (reference.trunk_points, reference.pelvis_points),
        )
        db, note_b = _contrast(
            b,
            reference.shoulder_deg,
            (shoulder.points, pelvis.points),
            (reference.shoulder_points, reference.pelvis_points),
        )
    return SeparationRow(
        name=trial.name.strip(),
        frame_index=k,
        time_s=float(pelvis.t[k]),
        pelvis_points=pelvis.points,
        trunk_points=upper.points,
        shoulder_points=shoulder.points,
        filled_marker_frames=int(
            sum(channel.filled_frames for channel in (upper, pelvis, shoulder))
        ),
        trunk_deg=a,
        shoulder_deg=b,
        method_difference_deg=b - a if b is not None and a is not None else None,
        trunk_delta_deg=da,
        shoulder_delta_deg=db,
        trunk_note=note_a,
        shoulder_note=note_b,
    )


def compare_separation(
    reference: TurnTrial, players: Sequence[TurnTrial], *, event: str = "top"
) -> SeparationReport:
    """Compare one or more swings at address, top, impact or finish.

    Each trial must use its own matching event clock and address. Use a
    common protocol and handedness. Matching names alone cannot verify how
    markers were mounted. Filled counts cover the entire source trial.
    """
    if event not in _EVENTS:
        raise ValueError(f"Choose an event from {_EVENTS}")
    if not players:
        raise ValueError("At least one player trial is required")
    baseline = _observe(reference, event)
    rows = tuple(_observe(item, event, baseline) for item in players)
    if len({row.name for row in (baseline, *rows)}) != len(rows) + 1:
        raise ValueError("Trial names must be unique")
    return SeparationReport(event, baseline, rows)
