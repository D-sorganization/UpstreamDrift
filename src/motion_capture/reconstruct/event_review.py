"""Explore the sensitivity of speed-based event candidates to quiet settings.

The study uses the reconstruction detector unchanged. Speed peak and minimum
are signal features. They cannot establish contact or reversal of a club.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.analysis.swing_events import (
    SwingEventFrames,
    detect_swing_events,
)

if TYPE_CHECKING:
    from .analytics import SwingSeries

PERCENTAGES = tuple(range(1, 9))
DURATIONS_MS = (50, 100, 150, 200, 250)
LOOKBACK_S = 0.5
UNITS = ("m/s", "rad/s", "deg/s", "1")
MAX_SAMPLES = 20_000


def _vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    raw = np.asarray(values)
    if np.ma.isMaskedArray(values) or raw.dtype.kind not in "iuf" or raw.ndim != 1:
        raise ValueError(f"Expected a real unmasked vector for {name}")
    result = raw.astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"Every {name} sample must be finite")
    return result


@dataclass(frozen=True, slots=True)
class SpeedTrial:
    """One uniform speed record, copied into an immutable snapshot."""

    label: str
    unit: str
    fps: float
    start_s: float
    speed: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or len(self.label) > 100
            or not self.label.isprintable()
        ):
            raise ValueError("Provide a short printable label")
        if self.unit not in UNITS:
            raise ValueError("Choose a supported speed unit")
        for number in (self.fps, self.start_s):
            if (
                isinstance(number, bool)
                or not isinstance(number, (float, int))
                or not math.isfinite(number)
            ):
                raise ValueError("Use a finite clock and rate")
        if not 1 <= self.fps <= 2000:
            raise ValueError("Choose a file rate from 1 to 2,000 Hz")
        if not isinstance(self.speed, tuple) or not 3 <= len(self.speed) <= MAX_SAMPLES:
            raise ValueError("Provide 3 to 20,000 samples")
        arr = _vector(self.speed, "speed")
        if np.min(arr) < 0 or np.max(arr) <= 0:
            raise ValueError("Expected nonnegative magnitudes with a positive peak")

    @classmethod
    def from_speed(
        cls, label: str, time_s: ArrayLike, speed: ArrayLike, *, fps: float, unit: str
    ) -> SpeedTrial:
        """Require paired, continuous samples and return a snapshot on the given clock."""
        t = _vector(time_s, "time")
        v = _vector(speed, "speed")
        if t.size != v.size or not t.size:
            raise ValueError("Each speed requires a time")
        case = cls(label, unit, fps, float(t[0]), tuple(v.tolist()))
        if not np.allclose(np.diff(t) * fps, 1, rtol=1e-5, atol=0):
            raise ValueError("Supply a continuous uniform clock at the declared rate")
        return case

    @classmethod
    def hand_3d(cls, label: str, series: SwingSeries, *, fps: float) -> SpeedTrial:
        """Use 3D wrist midpoint speed in m/s, excluding padded reconstructions."""
        uncertainty = _vector(series.hand_speed_uncertainty_mps, "uncertainty")
        if uncertainty.shape != series.hand_speed_mps.shape or np.any(uncertainty < 0):
            raise ValueError("Require matching nonnegative 3D hand speed uncertainty")
        return cls.from_speed(
            label, series.time_s, series.hand_speed_mps, fps=fps, unit="m/s"
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    """An unedited detector response with separate support checks."""

    percent: int
    quiet_ms: int
    required: int
    frames: SwingEventFrames
    reasons: tuple[str, ...]

    @property
    def ratio(self) -> float | None:
        """Return the split to peak speed only for supported candidates."""
        if self.reasons:
            return None
        a, t, p = self.frames.address, self.frames.top, self.frames.peak
        return (t - a) / (p - t)


def _support(
    speed: NDArray[np.float64],
    fps: float,
    percent: int,
    required: int,
    frames: SwingEventFrames,
) -> tuple[str, ...]:
    a, t, p = frames.address, frames.top, frames.peak
    issues = []
    # A detector fallback to the first frame has no preceding evidence.
    if a + 1 < required or speed[a] >= speed[p] * (percent / 100):
        issues.append("no_quiet")
    if p in (0, len(speed) - 1):
        issues.append("peak_edge")
    if np.count_nonzero(speed == speed[p]) > 1:
        issues.append("peak_tie")
    start = max(a + 1, p - max(2, round(LOOKBACK_S * fps)))
    if t <= start:
        issues.append("search_edge")
    if np.count_nonzero(speed[start:p] == speed[t]) > 1:
        issues.append("top_tie")
    if min(t - a, p - t) <= 2:
        issues.append("short_phase")
    return tuple(issues)


def inspect_events(trial: SpeedTrial) -> tuple[Candidate, ...]:
    """Return 40 threshold/duration settings in order, retaining rejected rows."""
    if not isinstance(trial, SpeedTrial):
        raise TypeError("Expected a SpeedTrial")
    speed = np.asarray(trial.speed, dtype=np.float64)
    rows = []
    for percent, quiet_ms in product(PERCENTAGES, DURATIONS_MS):
        frames = detect_swing_events(
            speed,
            trial.fps,
            quiet_fraction=percent / 100,
            quiet_s=quiet_ms / 1000,
            max_downswing_s=LOOKBACK_S,
        )
        required = max(1, round(quiet_ms / 1000 * trial.fps))
        reasons = _support(speed, trial.fps, percent, required, frames)
        rows.append(Candidate(percent, quiet_ms, required, frames, reasons))
    return tuple(rows)
