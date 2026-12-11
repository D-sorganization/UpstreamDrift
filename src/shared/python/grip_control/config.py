"""Clamp configuration (GB7, #15131): limits/gains/thresholds come from config."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.shared.python.contracts import require
from src.shared.python.grip_contact.grip_force_limit import (
    GripForceLimit,
    validate_grip_force_limit,
)
from src.shared.python.grip_contact.grip_loss_config import GripBreakawayThresholds
from src.shared.python.grip_control.types import SegmentForceProvider
from src.shared.python.grip_spec.providers import resolve_grip_force_limits
from src.shared.python.grip_spec.types import GripSpec


def _thresholds() -> GripBreakawayThresholds:
    return GripBreakawayThresholds(
        slip_enter_margin=0.0,
        slip_exit_margin=0.1,
        release_enter_margin=-0.1,
        min_slip_dwell_s=0.0,
        min_release_dwell_s=0.0,
    )


@dataclass(frozen=True)
class _SpecSegmentForceProvider:
    """Per-segment view of the hand provider resolved from a GripSpec."""

    spec: GripSpec
    hand: str = "lead"

    def segment_force_limit(self, segment: str) -> GripForceLimit:
        """Return the hand-level limit resolved from the grip spec."""
        return validate_grip_force_limit(
            resolve_grip_force_limits(self.spec)[self.hand], f"{self.hand}_force_limit"
        )


@dataclass(frozen=True)
class GripClampConfig:
    """Caller-supplied gains/preload/provider/thresholds; limits stay provider-resolved."""

    squeeze_force_n: float = 0.0
    kp_n_per_unit_closure: float = 0.0
    kd_n_per_unit_closure_per_s: float = 0.0
    target_closure: float = 1.0
    hand: str = "lead"
    force_provider: SegmentForceProvider | None = None
    thresholds: GripBreakawayThresholds = field(default_factory=_thresholds)

    def __post_init__(self) -> None:
        for name in (
            "squeeze_force_n",
            "kp_n_per_unit_closure",
            "kd_n_per_unit_closure_per_s",
        ):
            v = getattr(self, name)
            require(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                and v >= 0.0,
                f"{name} must be finite and >= 0, got {v!r}",
            )
        require(
            math.isfinite(self.target_closure) and 0.0 <= self.target_closure <= 1.0,
            f"target_closure must be in [0, 1], got {self.target_closure!r}",
        )
        require(
            self.hand in ("lead", "trail"),
            f"hand must be lead/trail, got {self.hand!r}",
        )
        if self.force_provider is not None and not isinstance(
            self.force_provider, SegmentForceProvider
        ):
            raise TypeError("force_provider must implement SegmentForceProvider")

    def segment_provider_for(self, spec: GripSpec) -> SegmentForceProvider:
        """Return the explicit provider, or one resolved from ``spec``."""
        return self.force_provider or _SpecSegmentForceProvider(spec, hand=self.hand)
