"""Receipt-time matching of MLM2PRO shots to marked swings (#16852 P1).

The launch monitor delivers a shot some unmeasured time after impact, so the
only clock both sides share is the host arrival time (``rx_host_ns``). A shot is
matched to the swing whose manual mark precedes its receipt by at most the
settings window. ADR-0041 forbids promoting arrival time to exposure time, so
every match carries ``delivery_delay_unknown`` and the observed receipt gap is
never reported as the delay.

A match is made only when it is unambiguous both ways: a shot with several
candidate swings, or a swing with several candidate shots, is reported as
ambiguous and left unmatched rather than guessed.

Every check raises explicitly (never ``assert``), so the contracts hold under
``python -O``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .settings import _field, _positive, _text

SHOT_MATCHING_SETTINGS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "capture_rig_shot_matching.json"
)
SCHEMA_VERSION = "capture-rig-shot-matching/1"
DELIVERY_DELAY_UNKNOWN = "delivery_delay_unknown"
CLOCK_DOMAIN = "host_monotonic_arrival"
_NS_PER_S = 1_000_000_000


class ShotMatchStatus(StrEnum):
    """Outcome of one swing and shot pairing."""

    MATCHED = "matched"


@dataclass(frozen=True)
class ShotMatchingSettings:
    """Validated ``capture_rig_shot_matching.json``."""

    max_receipt_delay_s: float

    @property
    def max_receipt_delay_ns(self) -> int:
        """The matching window in integer nanoseconds."""
        return round(self.max_receipt_delay_s * _NS_PER_S)


def load_shot_matching_settings(
    path: Path = SHOT_MATCHING_SETTINGS_PATH,
) -> ShotMatchingSettings:
    """Load and validate the shot-matching settings.

    Raises:
        TypeError: A field has the wrong type, or the file is not a JSON object.
        ValueError: A field is missing or out of range, or the schema differs.
    """
    where = Path(path).name
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if _field(raw, "schema_version", where) != SCHEMA_VERSION:
        raise ValueError(f"{where}: schema_version must be {SCHEMA_VERSION!r}")
    _text(_field(raw, "basis", where), "basis")
    return ShotMatchingSettings(
        max_receipt_delay_s=_positive(
            _field(raw, "max_receipt_delay_s", where), "max_receipt_delay_s"
        )
    )


@dataclass(frozen=True)
class SwingMark:
    """One manually marked swing on the host monotonic clock."""

    swing_id: str
    mark_ns: int


@dataclass(frozen=True)
class ShotReceipt:
    """One launch-monitor shot with its host arrival time."""

    shot_id: str
    rx_host_ns: int


@dataclass(frozen=True)
class ShotMatch:
    """An unambiguous swing and shot pairing."""

    swing_id: str
    shot_id: str
    receipt_gap_ns: int
    status: ShotMatchStatus = ShotMatchStatus.MATCHED
    delivery_delay: str = DELIVERY_DELAY_UNKNOWN


@dataclass(frozen=True)
class ShotMatchReport:
    """Every pairing and every swing or shot left over, in time order."""

    matches: tuple[ShotMatch, ...]
    unmatched_swing_ids: tuple[str, ...]
    unmatched_shot_ids: tuple[str, ...]
    ambiguous_shot_ids: tuple[str, ...]

    def to_manifest(self) -> dict[str, Any]:
        """JSON-compatible manifest block; the delay is labelled unknown."""
        return {
            "delivery_delay": DELIVERY_DELAY_UNKNOWN,
            "clock_domain": CLOCK_DOMAIN,
            "matches": [
                {
                    "swing_id": m.swing_id,
                    "shot_id": m.shot_id,
                    "receipt_gap_ns": m.receipt_gap_ns,
                    "status": m.status.value,
                }
                for m in self.matches
            ],
            "unmatched_swing_ids": list(self.unmatched_swing_ids),
            "unmatched_shot_ids": list(self.unmatched_shot_ids),
            "ambiguous_shot_ids": list(self.ambiguous_shot_ids),
        }


def _checked_ns(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer of nanoseconds, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _checked_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} id must be a non-empty string, got {value!r}")
    return value


def _checked_swings(swings: Sequence[SwingMark]) -> list[SwingMark]:
    seen: set[str] = set()
    for swing in swings:
        if not isinstance(swing, SwingMark):
            raise TypeError(f"swings must hold SwingMark, got {type(swing).__name__}")
        name = _checked_id(swing.swing_id, "swing")
        _checked_ns(swing.mark_ns, "mark_ns")
        if name in seen:
            raise ValueError(f"duplicate swing id {name!r}")
        seen.add(name)
    return sorted(swings, key=lambda s: (s.mark_ns, s.swing_id))


def _checked_shots(shots: Sequence[ShotReceipt]) -> list[ShotReceipt]:
    seen: set[str] = set()
    for shot in shots:
        if not isinstance(shot, ShotReceipt):
            raise TypeError(f"shots must hold ShotReceipt, got {type(shot).__name__}")
        name = _checked_id(shot.shot_id, "shot")
        _checked_ns(shot.rx_host_ns, "rx_host_ns")
        if name in seen:
            raise ValueError(f"duplicate shot id {name!r}")
        seen.add(name)
    return sorted(shots, key=lambda s: (s.rx_host_ns, s.shot_id))


def match_shots(
    swings: Sequence[SwingMark],
    shots: Sequence[ShotReceipt],
    settings: ShotMatchingSettings,
) -> ShotMatchReport:
    """Pair each shot with the one swing marked within the window before it.

    Raises:
        TypeError: An element has the wrong type, or a time or id is malformed.
        ValueError: A time is negative or an id is duplicated.
    """
    ordered_swings = _checked_swings(swings)
    ordered_shots = _checked_shots(shots)
    window = settings.max_receipt_delay_ns
    candidates = {
        shot.shot_id: [
            s for s in ordered_swings if 0 <= shot.rx_host_ns - s.mark_ns <= window
        ]
        for shot in ordered_shots
    }
    shots_of: dict[str, list[ShotReceipt]] = {s.swing_id: [] for s in ordered_swings}
    for shot in ordered_shots:
        for swing in candidates[shot.shot_id]:
            shots_of[swing.swing_id].append(shot)

    matches: list[ShotMatch] = []
    unmatched_shots: list[str] = []
    ambiguous: list[str] = []
    for shot in ordered_shots:
        found = candidates[shot.shot_id]
        if not found:
            unmatched_shots.append(shot.shot_id)
        elif len(found) > 1 or len(shots_of[found[0].swing_id]) > 1:
            ambiguous.append(shot.shot_id)
        else:
            swing = found[0]
            gap = shot.rx_host_ns - swing.mark_ns
            matches.append(ShotMatch(swing.swing_id, shot.shot_id, gap))
    matched_swings = {m.swing_id for m in matches}
    by_mark = {s.swing_id: s.mark_ns for s in ordered_swings}
    matches.sort(key=lambda m: by_mark[m.swing_id])
    return ShotMatchReport(
        matches=tuple(matches),
        unmatched_swing_ids=tuple(
            s.swing_id for s in ordered_swings if s.swing_id not in matched_swings
        ),
        unmatched_shot_ids=tuple(unmatched_shots),
        ambiguous_shot_ids=tuple(ambiguous),
    )
