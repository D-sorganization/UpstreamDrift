"""Select representatives from a full snapshot of normalized pro trial rows.

Input is a JSON array keyed by golfer and trial_id. Events are canonical
address/top/impact/finish seconds. Aligned wrist pairs are unwrapped lead and
trail angles in radians. Launch columns use MultiSenseGolf importer names
(m/s and degrees). Optional body and overlay are independent downstream
gate results, never inferred from selection. Replace the snapshot on rerun.

Unique nonblank IDs and positive finite sampling and rate limits are required.
Invalid observations produce receipts. Invalid identity or status aborts
before publication. Each eligible golfer gets exactly one representative.
"""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

from src.shared.python.motion_datasets.canonical import (
    EventContractError,
    SwingEventsV1,
)
from src.shared.python.motion_matching.jobs.io_atomic import atomic_write_json

_GOLFERS = {f"P{i}" for i in range(17, 25)}
_TARGET = 833
_LAUNCH = ("club_speed", "ball_speed", "launch_angle", "launch_direction")


def _finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _vector(values: Any, size: int) -> bool:
    return (
        isinstance(values, list) and len(values) == size and all(map(_finite, values))
    )


def _window(row: dict[str, Any], gap: float) -> range | None:
    events = row.get("events_s")
    times = row.get("time_s")
    if (
        not isinstance(events, list)
        or not _vector(events, 4)
        or not isinstance(times, list)
        or len(times) < 2
        or not all(map(_finite, times))
    ):
        return None
    try:
        marks = SwingEventsV1(*events)
        marks.require_within(times[0], times[-1])
    except EventContractError:
        return None
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        return None
    start = max((i for i, t in enumerate(times) if t <= marks.address_s), default=0)
    stop = next((i for i, t in enumerate(times) if t >= marks.finish_s), len(times) - 1)
    steps = range(start, stop)
    if not steps or any(times[i + 1] - times[i] > gap for i in steps):
        return None
    return steps


def _clean(row: dict[str, Any], steps: range, rate: float) -> bool:
    wrists = row.get("wrists_rad")
    times = row["time_s"]
    if not isinstance(wrists, list) or len(wrists) != len(times):
        return False
    for i in steps:
        a, b = wrists[i], wrists[i + 1]
        if not _vector(a, 2) or not _vector(b, 2):
            return False
        if any(abs(b[j] - a[j]) / (times[i + 1] - times[i]) > rate for j in (0, 1)):
            return False
    return True


def _screen(row: dict[str, Any], gap: float, rate: float) -> list[str]:
    reasons = []
    steps = _window(row, gap)
    if steps is None:
        reasons.append("window")
    elif not _clean(row, steps, rate):
        reasons.append("wrists")
    if not all(_finite(row.get(name)) for name in _LAUNCH):
        reasons.append("launch")
    return reasons


def _identity(row: Any) -> tuple[str, str]:
    if not isinstance(row, dict):
        raise ValueError("expected a trial object")
    golfer, key = row.get("golfer"), row.get("trial_id")
    if not isinstance(golfer, str) or golfer not in _GOLFERS:
        raise ValueError("expected P17 through P24")
    if not isinstance(key, str) or not key.strip() or key.strip() != key:
        raise ValueError("expected trimmed trial ID")
    return golfer, key


def persist_cohort(rows: Any, destination: Path, gap: float, rate: float) -> None:
    """Atomically publish ranked IDs, exclusions and independent coverage."""
    if not isinstance(rows, list) or not 0 < len(rows) <= _TARGET:
        raise ValueError("expected 1 to 833 trials")
    if not all(_finite(x) and x > 0 for x in (gap, rate)):
        raise ValueError("expected positive finite limits")
    eligible: dict[str, dict[str, Fraction]] = defaultdict(dict)
    rejected: dict[str, dict[str, list[str]]] = defaultdict(dict)
    bodies: set[str] = set()
    overlays = completed = 0
    seen: set[tuple[str, str]] = set()
    for row in rows:
        golfer, key = _identity(row)
        if (golfer, key) in seen:
            raise ValueError("duplicate golfer and trial ID")
        seen.add((golfer, key))
        body, overlay = row.get("body"), row.get("overlay")
        if any(x not in (None, "pass", "fail") for x in (body, overlay)):
            raise ValueError("expected pass, fail or missing gate result")
        reasons = _screen(row, gap, rate)
        if reasons:
            rejected[golfer][key] = reasons
            continue
        eligible[golfer][key] = Fraction(str(row["club_speed"]))
        if body == "pass":
            bodies.add(golfer)
        overlays += overlay == "pass"
        completed += body is not None and overlay is not None

    medians = {g: median(speeds.values()) for g, speeds in eligible.items()}
    ranked = {
        g: sorted(speeds, key=lambda k: (abs(speeds[k] - medians[g]), k))
        for g, speeds in eligible.items()
    }
    atomic_write_json(
        destination,
        {
            "max_gap_s": gap,
            "max_wrist_rate_rad_s": rate,
            "selected": {g: ids[0] for g, ids in ranked.items()},
            "median_club_speed": {g: float(m) for g, m in medians.items()},
            "ranked": ranked,
            "rejected": rejected,
            "coverage": {
                "body_golfers": len(bodies),
                "target_golfers": len(_GOLFERS),
                "overlay_eligible_trials": overlays,
                "completed_trials": completed,
                "target_trials": _TARGET,
            },
        },
    )
