"""Open-swing shaft summary for the Model Explorer (#15684 F4).

Extracts the open swing's shaft ``model``, ``flex``, and ``stiffness_scale``
from a golfer spec mapping with explicit ``unknown`` fallbacks when absent
and Design-by-Contract validation on ``stiffness_scale``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.shared.python.contracts import postcondition, precondition

DEFAULT_STIFFNESS_SCALE: float = 1.0
SHAFT_DISPLAY_UNKNOWN: str = "unknown"
STIFFNESS_SCALE_FORMAT: str = "{:.2f}x"


@dataclass(frozen=True)
class OpenSwingShaftSummary:
    """Immutable shaft summary displayed by Model Explorer for an open swing."""

    shaft_model: str
    flex: str
    stiffness_scale: float | None


def _is_valid_stiffness_scale(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    num = float(value)
    return math.isfinite(num) and num > 0.0


def _spec_has_valid_stiffness_scale(spec: Mapping[str, Any]) -> bool:
    if not isinstance(spec, Mapping):
        return False
    club = spec.get("club")
    if not isinstance(club, Mapping):
        return True
    shaft = club.get("shaft")
    if not isinstance(shaft, Mapping):
        return True
    if "stiffness_scale" not in shaft or shaft["stiffness_scale"] is None:
        return True
    return _is_valid_stiffness_scale(shaft["stiffness_scale"])


@precondition(
    lambda spec, default_stiffness_scale=DEFAULT_STIFFNESS_SCALE: (
        _spec_has_valid_stiffness_scale(spec)
    ),
    "club.shaft.stiffness_scale must be a finite positive float",
)
@precondition(
    lambda spec, default_stiffness_scale=DEFAULT_STIFFNESS_SCALE: (
        _is_valid_stiffness_scale(default_stiffness_scale)
    ),
    "default_stiffness_scale must be a finite positive float",
)
@postcondition(
    lambda result: isinstance(result, OpenSwingShaftSummary),
    "summarize_open_swing_shaft must return OpenSwingShaftSummary",
)
def summarize_open_swing_shaft(
    spec: Mapping[str, Any],
    *,
    default_stiffness_scale: float = DEFAULT_STIFFNESS_SCALE,
) -> OpenSwingShaftSummary:
    """Return the open swing's shaft ``model``, ``flex``, and ``stiffness_scale``."""
    club = spec.get("club")
    if not isinstance(club, Mapping):
        return OpenSwingShaftSummary(
            shaft_model=SHAFT_DISPLAY_UNKNOWN,
            flex=SHAFT_DISPLAY_UNKNOWN,
            stiffness_scale=None,
        )
    shaft = club.get("shaft")
    if not isinstance(shaft, Mapping):
        return OpenSwingShaftSummary(
            shaft_model=SHAFT_DISPLAY_UNKNOWN,
            flex=SHAFT_DISPLAY_UNKNOWN,
            stiffness_scale=None,
        )

    model_raw = shaft.get("model")
    model = str(model_raw).strip() if model_raw else SHAFT_DISPLAY_UNKNOWN
    flex_raw = shaft.get("flex")
    flex = str(flex_raw).strip() if flex_raw else SHAFT_DISPLAY_UNKNOWN
    scale_raw = shaft.get("stiffness_scale")
    stiffness_scale = (
        float(default_stiffness_scale) if scale_raw is None else float(scale_raw)
    )
    return OpenSwingShaftSummary(
        shaft_model=model or SHAFT_DISPLAY_UNKNOWN,
        flex=flex or SHAFT_DISPLAY_UNKNOWN,
        stiffness_scale=stiffness_scale,
    )


def format_shaft_label(summary: OpenSwingShaftSummary) -> str:
    """Format an :class:`OpenSwingShaftSummary` for Model Explorer display."""
    scale_str = (
        SHAFT_DISPLAY_UNKNOWN
        if summary.stiffness_scale is None
        else STIFFNESS_SCALE_FORMAT.format(summary.stiffness_scale)
    )
    return (
        f"Shaft: {summary.shaft_model} | Flex: {summary.flex} | Stiffness: {scale_str}"
    )
