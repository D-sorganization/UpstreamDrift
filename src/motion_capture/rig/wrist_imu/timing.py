"""Prompted tap windows and the ADR-0041 timing-quality verdict (#16853).

The operator is prompted to tap the wrist sensors together. Only taps inside
a prompted window count, so a practice waggle before or after the prompt
cannot anchor the clocks. One window yields at most one anchor: the first tap
of every wrist, all within ``max_pair_gap_s`` of each other.

Every timestamp is a host-monotonic *arrival* time (wrist-IMU sidecar
``rx_host_ns``). ADR-0041 forbids promoting arrival time to exposure time, so
the verdict carries that clock domain and its uncertainty with it.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from .settings import TapSettings

_NS_PER_S = 1_000_000_000
CLOCK_DOMAIN = "host_monotonic_arrival"


class TimingQuality(StrEnum):
    """How firmly the wrist clocks are anchored to each other."""

    ANCHORED_2TAP = "anchored_2tap"
    ANCHORED_1TAP = "anchored_1tap_offset_only"
    UNANCHORED = "unanchored"


@dataclass(frozen=True)
class TapAnchor:
    """One prompted tap: the reference wrist's time and every wrist's offset."""

    reference_ns: int
    offsets_ns: Mapping[str, int]


def _require_ns(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer of nanoseconds, got {value!r}")
    return value


class TapWindowDetector:
    """Accepts wrist taps only inside a prompted window (thread-safe)."""

    def __init__(self, aliases: Sequence[str], tap: TapSettings) -> None:
        if not aliases or len(set(aliases)) != len(aliases):
            raise ValueError(f"aliases must be non-empty and distinct, got {aliases}")
        self._aliases = tuple(aliases)
        self._window_ns = round(tap.window_s * _NS_PER_S)
        self._gap_ns = round(tap.max_pair_gap_s * _NS_PER_S)
        self._lock = threading.Lock()
        self._window: tuple[int, int] | None = None
        self._taps: dict[str, int] = {}
        self._anchors: list[TapAnchor] = []
        self._rejected = 0

    def open_window(self, now_ns: int) -> None:
        """Start a prompted window at ``now_ns``; any earlier window ends."""
        start = _require_ns(now_ns, "now_ns")
        with self._lock:
            self._window = (start, start + self._window_ns)
            self._taps = {}

    def offer(self, alias: str, host_ns: int) -> bool:
        """Offer one detected tap; return whether it counted.

        Raises:
            ValueError: ``alias`` is not an expected wrist.
            TypeError: ``host_ns`` is not an integer of nanoseconds.
        """
        if alias not in self._aliases:
            raise ValueError(f"unknown wrist alias {alias!r}; expected {self._aliases}")
        t_ns = _require_ns(host_ns, "host_ns")
        with self._lock:
            window = self._window
            if (
                window is None
                or not window[0] <= t_ns <= window[1]
                or alias in self._taps
            ):
                self._rejected += 1
                return False
            self._taps[alias] = t_ns
            if len(self._taps) == len(self._aliases):
                self._close_window()
            return True

    def _close_window(self) -> None:
        times = self._taps
        if max(times.values()) - min(times.values()) <= self._gap_ns:
            ref = times[self._aliases[0]]
            offsets = MappingProxyType({a: t - ref for a, t in times.items()})
            self._anchors.append(TapAnchor(reference_ns=ref, offsets_ns=offsets))
        self._window = None

    @property
    def anchors(self) -> tuple[TapAnchor, ...]:
        """Anchors formed so far, in time order."""
        with self._lock:
            return tuple(self._anchors)

    @property
    def rejected_taps(self) -> int:
        """Taps that fell outside a window or repeated a wrist."""
        with self._lock:
            return self._rejected


@dataclass(frozen=True)
class TimingAssessment:
    """Timing quality, offsets, drift and their uncertainty (ADR-0041)."""

    quality: TimingQuality
    offsets_s: tuple[Mapping[str, float], ...]
    drift_s_per_s: Mapping[str, float] | None
    offset_uncertainty_s: float | None
    drift_uncertainty_s_per_s: float | None
    elapsed_s: float | None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready record for the session manifest."""
        return {
            "quality": self.quality.value,
            "anchors": len(self.offsets_s),
            "offsets_s": [dict(o) for o in self.offsets_s],
            "drift_s_per_s": None
            if self.drift_s_per_s is None
            else dict(self.drift_s_per_s),
            "offset_uncertainty_s": self.offset_uncertainty_s,
            "drift_uncertainty_s_per_s": self.drift_uncertainty_s_per_s,
            "anchor_span_s": self.elapsed_s,
            "clock_domain": CLOCK_DOMAIN,
            "arrival_is_exposure": False,
        }


def _seconds(anchor: TapAnchor) -> Mapping[str, float]:
    return MappingProxyType({a: ns / _NS_PER_S for a, ns in anchor.offsets_ns.items()})


def assess_timing(anchors: Sequence[TapAnchor], tap: TapSettings) -> TimingAssessment:
    """Grade the anchors: two or more give offset and drift, one gives offset only.

    The offset uncertainty is that of a difference of two taps,
    ``sqrt(2) * timing_uncertainty_s``; the drift uncertainty is that of a
    difference of two offsets over the anchor span.
    """
    if not anchors:
        return TimingAssessment(TimingQuality.UNANCHORED, (), None, None, None, None)
    offset_sigma = math.sqrt(2) * tap.timing_uncertainty_s
    first, last = anchors[0], anchors[-1]
    if len(anchors) == 1:
        return TimingAssessment(
            TimingQuality.ANCHORED_1TAP,
            (_seconds(first),),
            None,
            offset_sigma,
            None,
            None,
        )
    elapsed_s = (last.reference_ns - first.reference_ns) / _NS_PER_S
    if not elapsed_s > 0:
        raise ValueError(f"anchors must be in time order, span was {elapsed_s} s")
    drift = MappingProxyType(
        {
            a: (last.offsets_ns[a] - first.offsets_ns[a]) / _NS_PER_S / elapsed_s
            for a in first.offsets_ns
        }
    )
    return TimingAssessment(
        TimingQuality.ANCHORED_2TAP,
        (_seconds(first), _seconds(last)),
        drift,
        offset_sigma,
        math.sqrt(2) * offset_sigma / elapsed_s,
        elapsed_s,
    )
