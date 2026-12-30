"""Phase events, a common clock and channel rules for two swings (#18130).

One detection method serves both swings, so their events are comparable:

- address, top, impact and finish come from ``detect_events``;
- transition is the first time after the top that the lead wrist reaches
  ``TRANSITION_FRACTION`` of its peak downswing speed;
- delta is the last time before impact that the shaft passes through level.

``PhaseClock`` maps one swing's time to the other's through those six events.
It warps playback only: durations, speeds and tempo keep each swing's own time.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass
from typing import Final

import numpy as np
from scipy.interpolate import PchipInterpolator

from src.shared.python.swing_comparison.events import (
    _compute_speed_profile,
    _fill_nans_3d,
    detect_events,
)
from src.shared.python.swing_comparison.metrics import TempoMetrics
from src.shared.python.swing_comparison.motion import SwingMotion

SYNC_TOLERANCE_S: Final[float] = 1e-3
TRANSITION_FRACTION: Final[float] = 0.25
CHANNEL_KINDS: Final[tuple[str, ...]] = (
    "angle",
    "length",
    "speed",
    "ball_flight",
    "load",
)


@dataclass(frozen=True, slots=True)
class PhaseEvents:
    """Six swing events in seconds, finite and strictly increasing."""

    address: float
    top: float
    transition: float
    delta: float
    impact: float
    finish: float

    def __post_init__(self) -> None:
        times = astuple(self)
        ordered = all(a < b for a, b in zip(times, times[1:], strict=False))
        if not (ordered and all(math.isfinite(t) for t in times)):
            raise ValueError(f"Events must be finite and strictly increasing: {times}")

    def tempo(self) -> TempoMetrics:
        """Return backswing and downswing durations in this swing's own time."""
        back, down = self.top - self.address, self.impact - self.top
        return TempoMetrics(back, down, back / down)


def _level_shaft_time(t: np.ndarray, shaft_z: np.ndarray, top: int, hit: int) -> float:
    """Return the last sub-frame time the shaft drops through level."""
    z = shaft_z[top : hit + 1]
    crossings = np.flatnonzero((z[:-1] >= 0.0) & (z[1:] < 0.0))
    if crossings.size == 0:
        raise ValueError("The shaft never passes level between top and impact")
    i = int(crossings[-1])
    part = float(z[i] / (z[i] - z[i + 1]))
    return float(t[top + i] + part * (t[top + i + 1] - t[top + i]))


def detect_phase_events(motion: SwingMotion, *, lead_wrist: str) -> PhaseEvents:
    """Detect the six events of ``motion`` using the ``lead_wrist`` marker.

    Raises:
        ValueError: The wrist or shaft is missing, or the events are not ordered.
    """
    if lead_wrist not in motion.markers:
        raise ValueError(f"Missing lead wrist marker: {lead_wrist!r}")
    if motion.shaft_axis is not None:
        shaft = motion.shaft_axis
    elif motion.club_head is not None and motion.grip is not None:
        shaft = motion.club_head - motion.grip
    else:
        raise ValueError("A shaft axis, or a grip and club head, is required")
    base, t = detect_events(motion), motion.t
    top, hit = base.top_idx, base.impact_idx
    wrist = _fill_nans_3d(np.asarray(motion.markers[lead_wrist], dtype=np.float64))
    speed = _compute_speed_profile(wrist, t)[top : hit + 1]
    moving = np.flatnonzero(speed >= TRANSITION_FRACTION * float(speed.max()))
    # A wrist already moving at the top would coincide with it; use the next frame.
    transition = float(t[top + max(1, int(moving[0]))])
    shaft_z = _fill_nans_3d(np.asarray(shaft, dtype=np.float64))[:, 2]
    return PhaseEvents(
        base.address_time,
        base.top_time,
        transition,
        _level_shaft_time(t, shaft_z, top, hit),
        base.impact_time,
        base.finish_time,
    )


class PhaseClock:
    """Monotone map from the reference swing's time to the other swing's time."""

    def __init__(self, reference: PhaseEvents, other: PhaseEvents) -> None:
        self._ref = np.array(astuple(reference), dtype=np.float64)
        self._other = np.array(astuple(other), dtype=np.float64)
        self._map = PchipInterpolator(self._ref, self._other)

    def to_other(self, t: np.ndarray) -> np.ndarray:
        """Map reference times, which must lie between address and finish."""
        times = np.asarray(t, dtype=np.float64)
        if not np.all((times >= self._ref[0]) & (times <= self._ref[-1])):
            raise ValueError("Times fall outside the reference swing")
        return np.asarray(self._map(times), dtype=np.float64)

    def sync_error_s(self) -> float:
        """Return the largest event misalignment in seconds on the common clock."""
        return float(np.max(np.abs(self.to_other(self._ref) - self._other)))

    def schedule(self, *, fps: float, playback_rate: float) -> np.ndarray:
        """Return ``(N, 2)`` reference and other times, one row per video frame."""
        if not (0 < fps < math.inf and 0 < playback_rate <= 1):
            raise ValueError("fps must be positive and playback_rate in (0, 1]")
        step = playback_rate / fps
        count = int((self._ref[-1] - self._ref[0]) / step + 1e-9) + 1
        ref = np.minimum(self._ref[0] + step * np.arange(count), self._ref[-1])
        return np.column_stack([ref, self.to_other(ref)])


def comparison_rule(kind: str, *, same_club: bool, loads_plausible: bool) -> str:
    """Return ``difference``, ``ratio`` or ``not_comparable`` for a channel kind.

    Speeds stay absolute with a ratio. Ball flight needs the same club, and
    loads need both swings to pass force plausibility.
    """
    if kind not in CHANNEL_KINDS:
        raise ValueError(f"Unknown channel kind: {kind!r}")
    if kind == "speed":
        return "ratio"
    blocked = (kind == "ball_flight" and not same_club) or (
        kind == "load" and not loads_plausible
    )
    return "not_comparable" if blocked else "difference"
