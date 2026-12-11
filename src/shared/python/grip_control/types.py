"""Clamp data types (GB7, #15131): forces in N, closures in [0, 1], t in s."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from src.shared.python.contracts import require
from src.shared.python.grip_contact.grip_force_limit import (
    UNLIMITED,
    GripForceLimit,
    validate_grip_force_limit,
)
from src.shared.python.grip_contact.grip_loss_state import GripPatchState

SegmentStatus = GripPatchState


def _closure(name: str, value: float) -> None:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0,
        f"{name} must be a finite closure in [0, 1], got {value!r}",
    )


def _nonnegative_force(name: str, value: float) -> None:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0.0,
        f"{name} must be finite and >= 0 N, got {value!r}",
    )


@dataclass(frozen=True)
class BuiltGrip:
    """Segment inventory of a built grip, in builder order."""

    segment_names: tuple[str, ...]
    hand: str = "lead"

    def __post_init__(self) -> None:
        require(bool(self.segment_names), "built grip needs at least one segment")
        require(
            all(isinstance(s, str) and s.strip() for s in self.segment_names),
            "segment names must be non-empty strings",
        )
        require(
            len(set(self.segment_names)) == len(self.segment_names),
            f"segment names must be unique, got {self.segment_names!r}",
        )
        require(
            self.hand in ("lead", "trail"),
            f"hand must be lead/trail, got {self.hand!r}",
        )


@dataclass(frozen=True)
class ContactReading:
    """Holding force required from one segment this step (N)."""

    required_force_n: float

    def __post_init__(self) -> None:
        _nonnegative_force("required_force_n", self.required_force_n)


@dataclass(frozen=True)
class ControllerObservation:
    """Current closure per segment (0 open, 1 fully closed)."""

    closures: Mapping[str, float]

    def __post_init__(self) -> None:
        for name, value in self.closures.items():
            _closure(f"closures[{name!r}]", value)


@dataclass(frozen=True)
class SegmentCommand:
    """Closure target plus actuation force (N) for one segment."""

    target_closure: float
    actuation_n: float

    def __post_init__(self) -> None:
        _closure("target_closure", self.target_closure)
        _nonnegative_force("actuation_n", self.actuation_n)


@runtime_checkable
class SegmentForceProvider(Protocol):
    """Resolves a per-segment limit: ``"unlimited"`` or finite > 0 N."""

    def segment_force_limit(self, segment: str) -> GripForceLimit:
        """Return the validated force limit for ``segment``."""


@dataclass(frozen=True)
class MappingSegmentForceProvider:
    """Explicit per-segment limits; missing segments are unlimited."""

    limits: Mapping[str, GripForceLimit]

    def segment_force_limit(self, segment: str) -> GripForceLimit:
        """Return the mapped limit for ``segment``, unlimited when absent."""
        return validate_grip_force_limit(self.limits.get(segment, UNLIMITED), segment)
