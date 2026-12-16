"""Open-swing shaft summary for the Model Explorer (#15684 F4).

Reports the open swing's shaft ``model``, ``flex`` and ``stiffness_scale``
with the same definitions the native viewer ``ModelCard.club`` uses, so the
two surfaces agree for one spec:

* the model comes from :func:`club_shaft_chain.shaft_model` (``"rigid"`` when
  the club has no shaft record); a model it rejects is shown as unknown;
* the flex is shown only when it is one of :func:`club_shaft_chain.flex_ratings`;
* an omitted ``stiffness_scale`` is unknown, never a guessed default.

A malformed ``stiffness_scale`` or a spec that is not a mapping fails closed
with :class:`PreconditionError`. The checks run in the function body, so they
also hold under ``python -O``. Display strings come from
``shaft_summary_settings.json`` beside this module.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.shared.python.contracts import PreconditionError, postcondition
from src.shared.python.motion_matching.club_shaft_chain import flex_ratings, shaft_model

SETTINGS_PATH = Path(__file__).with_name("shaft_summary_settings.json")


@dataclass(frozen=True)
class ShaftSummarySettings:
    """Validated ``shaft_summary_settings.json`` (``ValueError`` when invalid)."""

    unknown_text: str
    stiffness_format: str

    def __post_init__(self) -> None:
        if not isinstance(self.unknown_text, str) or not self.unknown_text.strip():
            raise ValueError("unknown_text must be a non-empty string")
        if not isinstance(self.stiffness_format, str):
            raise ValueError("stiffness_format must be a format string")
        try:
            self.stiffness_format.format(1.0)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(f"stiffness_format cannot format a float: {exc}") from exc


def load_shaft_summary_settings(path: Path | None = None) -> ShaftSummarySettings:
    """Read the settings file; ``KeyError`` for a missing key, else as the class."""
    raw: dict[str, Any] = json.loads(
        (path or SETTINGS_PATH).read_text(encoding="utf-8")
    )
    return ShaftSummarySettings(raw["unknown_text"], raw["stiffness_format"])


@lru_cache(maxsize=1)
def default_shaft_summary_settings() -> ShaftSummarySettings:
    """The shipped settings, read once."""
    return load_shaft_summary_settings()


SHAFT_DISPLAY_UNKNOWN: str = default_shaft_summary_settings().unknown_text


@dataclass(frozen=True)
class OpenSwingShaftSummary:
    """Immutable shaft summary displayed by Model Explorer for an open swing."""

    shaft_model: str
    flex: str
    stiffness_scale: float | None


def _positive_finite(value: object) -> float | None:
    """``value`` as a float when it is a finite positive real number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def _stiffness_scale(shaft: Mapping[str, Any]) -> float | None:
    """Recorded ``stiffness_scale``; ``None`` when omitted, ``PreconditionError`` when bad."""
    raw = shaft.get("stiffness_scale")
    if raw is None:
        return None
    scale = _positive_finite(raw)
    if scale is None:
        raise PreconditionError(
            "club.shaft.stiffness_scale must be a finite positive number", raw
        )
    return scale


def _model(spec: Mapping[str, Any], unknown: str) -> str:
    try:
        return shaft_model(spec)
    except ValueError:
        return unknown


def _flex(shaft: Mapping[str, Any], unknown: str) -> str:
    flex = shaft.get("flex")
    return flex if isinstance(flex, str) and flex in flex_ratings() else unknown


@postcondition(
    lambda result: isinstance(result, OpenSwingShaftSummary),
    "summarize_open_swing_shaft must return OpenSwingShaftSummary",
)
def summarize_open_swing_shaft(spec: Mapping[str, Any]) -> OpenSwingShaftSummary:
    """Return the open swing's shaft ``model``, ``flex`` and ``stiffness_scale``.

    Raises:
        PreconditionError: ``spec`` is not a mapping, or ``club.shaft`` records a
            ``stiffness_scale`` that is not a finite positive number.
    """
    if not isinstance(spec, Mapping):
        raise PreconditionError("spec must be a mapping", type(spec).__name__)
    unknown = SHAFT_DISPLAY_UNKNOWN
    club = spec.get("club")
    if not isinstance(club, Mapping):
        return OpenSwingShaftSummary(unknown, unknown, None)
    shaft = club.get("shaft")
    if shaft is None:
        return OpenSwingShaftSummary(_model(spec, unknown), unknown, None)
    if not isinstance(shaft, Mapping):
        return OpenSwingShaftSummary(unknown, unknown, None)
    return OpenSwingShaftSummary(
        _model(spec, unknown), _flex(shaft, unknown), _stiffness_scale(shaft)
    )


def format_shaft_label(
    summary: OpenSwingShaftSummary, settings: ShaftSummarySettings | None = None
) -> str:
    """Format an :class:`OpenSwingShaftSummary` for Model Explorer display."""
    active = settings or default_shaft_summary_settings()
    scale = (
        active.unknown_text
        if summary.stiffness_scale is None
        else active.stiffness_format.format(summary.stiffness_scale)
    )
    return f"Shaft: {summary.shaft_model} | Flex: {summary.flex} | Stiffness: {scale}"
