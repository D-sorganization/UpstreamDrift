"""Frozen capture-time to tour-phase alignment map (#15787 WP-2).

A monotone, slope-bounded piecewise-linear map anchored at the canonical
swing events (address, top, impact, finish). Derivatives are taken in
physical capture seconds, so consumers evaluate ``q_tour(phi(t))`` while
keeping smoothness/replay rates in capture time. The map is frozen at
construction: anchors are immutable and evaluation never extrapolates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence

CANONICAL_EVENT_NAMES: tuple[str, ...] = ("address", "top", "impact", "finish")

__all__ = [
    "CANONICAL_EVENT_NAMES",
    "EventAnchor",
    "PhaseAlignmentMap",
    "PhaseAlignmentVerification",
    "verify_phase_alignment_record",
]


def _checked_float(name: str, value: object, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


@dataclass(frozen=True)
class EventAnchor:
    """One swing event in capture time and tour phase time (seconds)."""

    name: str
    capture_time_s: float
    tour_time_s: float
    uncertainty_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TypeError("name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(
            self,
            "capture_time_s",
            _checked_float("capture_time_s", self.capture_time_s, minimum=0.0),
        )
        object.__setattr__(
            self,
            "tour_time_s",
            _checked_float("tour_time_s", self.tour_time_s, minimum=0.0),
        )
        object.__setattr__(
            self,
            "uncertainty_s",
            _checked_float("uncertainty_s", self.uncertainty_s, minimum=0.0),
        )


@dataclass(frozen=True)
class PhaseAlignmentMap:
    """Frozen piecewise-linear capture-time -> tour-time map."""

    anchors: tuple[EventAnchor, ...]
    min_slope: float = 0.25
    max_slope: float = 4.0

    def __post_init__(self) -> None:
        min_slope = _checked_float("min_slope", self.min_slope, minimum=0.0)
        max_slope = _checked_float("max_slope", self.max_slope, minimum=0.0)
        if min_slope <= 0.0 or max_slope < min_slope:
            raise ValueError("slope bounds must satisfy 0 < min_slope <= max_slope")
        object.__setattr__(self, "min_slope", min_slope)
        object.__setattr__(self, "max_slope", max_slope)
        anchors = tuple(self.anchors)
        if not isinstance(self.anchors, Sequence) or isinstance(
            self.anchors, (str, bytes)
        ):
            raise TypeError("anchors must be a sequence of EventAnchor")
        if any(not isinstance(a, EventAnchor) for a in anchors):
            raise TypeError("anchors must contain only EventAnchor instances")
        object.__setattr__(self, "anchors", anchors)
        names = tuple(a.name for a in anchors)
        if names != CANONICAL_EVENT_NAMES:
            raise ValueError(
                f"anchors must be the canonical events {CANONICAL_EVENT_NAMES} in order, got {names}"
            )
        for prev, cur in zip(anchors, anchors[1:], strict=False):
            if not cur.capture_time_s > prev.capture_time_s:
                raise ValueError("capture times must be strictly increasing")
            if not cur.tour_time_s > prev.tour_time_s:
                raise ValueError("tour times must be strictly increasing")
            slope = (cur.tour_time_s - prev.tour_time_s) / (
                cur.capture_time_s - prev.capture_time_s
            )
            if not min_slope <= slope <= max_slope:
                raise ValueError(
                    f"segment slope {slope} outside bounds [{min_slope}, {max_slope}]"
                )

    def _segment_index(self, capture_time_s: float) -> int:
        t = _checked_float("capture_time_s", capture_time_s, minimum=0.0)
        anchors = self.anchors
        if t < anchors[0].capture_time_s or t > anchors[-1].capture_time_s:
            raise ValueError(
                f"capture_time_s {t} outside frozen anchor range "
                f"[{anchors[0].capture_time_s}, {anchors[-1].capture_time_s}]"
            )
        for i in range(len(anchors) - 1):
            if t <= anchors[i + 1].capture_time_s:
                return i
        return len(anchors) - 2

    def evaluate(self, capture_time_s: float) -> float:
        """Map a capture time to tour phase time by piecewise-linear interpolation."""
        t = _checked_float("capture_time_s", capture_time_s, minimum=0.0)
        i = self._segment_index(t)
        a, b = self.anchors[i], self.anchors[i + 1]
        frac = (t - a.capture_time_s) / (b.capture_time_s - a.capture_time_s)
        return a.tour_time_s + frac * (b.tour_time_s - a.tour_time_s)

    def segment_slope_at(self, capture_time_s: float) -> float:
        """Slope (tour s per capture s) of the segment containing the time."""
        i = self._segment_index(capture_time_s)
        a, b = self.anchors[i], self.anchors[i + 1]
        return (b.tour_time_s - a.tour_time_s) / (b.capture_time_s - a.capture_time_s)

    def to_record(self) -> dict[str, Any]:
        """Serialise the frozen map to a JSON-compatible record.

        Postconditions:
            The returned dict holds ``anchors`` (ordered list of anchor
            mappings with name, capture/tour times and uncertainty in
            seconds), ``min_slope`` and ``max_slope``, and
            ``from_record(to_record())`` reconstructs an equal map.
        """
        return {
            "anchors": [
                {
                    "name": a.name,
                    "capture_time_s": a.capture_time_s,
                    "tour_time_s": a.tour_time_s,
                    "uncertainty_s": a.uncertainty_s,
                }
                for a in self.anchors
            ],
            "min_slope": self.min_slope,
            "max_slope": self.max_slope,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> PhaseAlignmentMap:
        """Rebuild a map from a record produced by :meth:`to_record`.

        The record is re-validated through the normal constructor, so a
        tampered record cannot bypass the anchor, monotonicity or slope
        contracts.

        Raises:
            TypeError: If ``record`` is not a mapping, its ``anchors`` are
                not a sequence, or an anchor entry is not a mapping.
            ValueError: If the decoded anchors or slope bounds violate the
                map's preconditions.
        """
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping")
        raw = record.get("anchors")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise TypeError("record anchors must be a sequence of mappings")
        anchors = tuple(
            EventAnchor(
                name=str(item["name"]),
                capture_time_s=item["capture_time_s"],
                tour_time_s=item["tour_time_s"],
                uncertainty_s=item.get("uncertainty_s", 0.0),
            )
            if isinstance(item, Mapping)
            else (_ for _ in ()).throw(TypeError("anchor record must be a mapping"))
            for item in raw
        )
        return cls(
            anchors,
            min_slope=record.get("min_slope", 0.25),  # type: ignore[arg-type]
            max_slope=record.get("max_slope", 4.0),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PhaseAlignmentVerification:
    passed: bool
    reasons: tuple[str, ...]
    recomputed: tuple[tuple[float, float], ...] = ()


def verify_phase_alignment_record(
    record: Mapping[str, Any],
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> PhaseAlignmentVerification:
    """Recompute a claimed alignment record; never trust its ``passed`` flag.

    Value violations (bad anchors, slope bounds, sample mismatch, a forged
    ``passed: True``) yield ``passed=False``. Wrong-type inputs raise
    ``TypeError`` per the design-by-contract precondition.
    """
    rel_tol = _checked_float("rel_tol", rel_tol, minimum=0.0)
    abs_tol = _checked_float("abs_tol", abs_tol, minimum=0.0)
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    reasons: list[str] = []
    try:
        alignment = PhaseAlignmentMap.from_record(record)
    except ValueError as exc:
        return PhaseAlignmentVerification(False, (str(exc),), ())
    recomputed: list[tuple[float, float]] = []
    samples = record.get("samples", ())
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise TypeError("record samples must be a sequence of mappings")
    for item in samples:
        if not isinstance(item, Mapping):
            raise TypeError("sample record must be a mapping")
        capture = _checked_float(
            "capture_time_s", item.get("capture_time_s"), minimum=0.0
        )
        claimed = _checked_float("tour_time_s", item.get("tour_time_s"), minimum=0.0)
        try:
            expected = alignment.evaluate(capture)
        except ValueError as exc:
            reasons.append(str(exc))
            continue
        recomputed.append((capture, expected))
        if not math.isclose(expected, claimed, rel_tol=rel_tol, abs_tol=abs_tol):
            reasons.append(
                f"sample mismatch at capture_time_s={capture}: "
                f"claimed tour_time_s={claimed}, recomputed {expected}"
            )
    if record.get("passed") is True and reasons:
        reasons.append("record claims passed but recomputation failed (forged record)")
    return PhaseAlignmentVerification(not reasons, tuple(reasons), tuple(recomputed))
