"""Open-swing shaft summary for the Model Explorer (#15684 F4).

Reports the open swing's shaft ``model``, ``flex`` and ``stiffness_scale``
with the same definitions the native viewer ``ModelCard.club`` uses, so the
two surfaces agree for one spec:

* the model comes from :func:`club_shaft_chain.shaft_model` (``"rigid"`` when
  the club has no shaft record); a model it rejects is shown as unknown;
* the flex comes from :func:`club_shaft_chain.checked_flex`, the check
  ``ModelCard.club`` applies too, so both surfaces show one canonical rating;
* an omitted ``stiffness_scale`` is unknown, never a guessed default; a
  recorded one must pass :func:`club_shaft_chain.checked_stiffness_scale`,
  the check ``ModelCard.club`` applies too.

An unknown field is ``None`` in :class:`OpenSwingShaftSummary`; only
:func:`format_shaft_label` turns it into the settings' unknown text, so one
label never mixes two texts. A malformed ``stiffness_scale``, a summary field
outside its definition or a spec that is not a mapping fails closed with
:class:`PreconditionError`. The checks run in the function and ``__post_init__``
bodies, so they also hold under ``python -O``. Display strings come from
``shaft_summary_settings.json`` beside this module.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.shared.python.contracts import PreconditionError, postcondition
from src.shared.python.motion_matching.club_shaft_chain import (
    SHAFT_MODELS,
    checked_flex,
    checked_stiffness_scale,
    flex_ratings,
    shaft_model,
)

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
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"stiffness_format cannot format a float: {exc}") from exc


def load_shaft_summary_settings(
    path: str | os.PathLike[str] | None = None,
) -> ShaftSummarySettings:
    """Read the settings file at ``path`` (default :data:`SETTINGS_PATH`).

    Raises:
        TypeError: ``path`` is not ``None``, a ``str`` or an ``os.PathLike``.
        ValueError: the file is not a JSON object, or a value is invalid
            (see :class:`ShaftSummarySettings`).
        KeyError: a required key is missing.
    """
    if path is not None and not isinstance(path, str | os.PathLike):
        raise TypeError(f"path must be a str or os.PathLike, got {type(path).__name__}")
    source = SETTINGS_PATH if path is None else Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{source} must hold a JSON object")
    return ShaftSummarySettings(raw["unknown_text"], raw["stiffness_format"])


@lru_cache(maxsize=1)
def default_shaft_summary_settings() -> ShaftSummarySettings:
    """The shipped settings, read once."""
    return load_shaft_summary_settings()


@dataclass(frozen=True)
class OpenSwingShaftSummary:
    """Immutable shaft summary displayed by Model Explorer for an open swing.

    ``None`` marks a field the spec does not record or records with a value
    the shaft model does not define. Invariants (``PreconditionError``):
    ``shaft_model`` is ``None`` or in ``SHAFT_MODELS``, ``flex`` is ``None`` or
    one of ``flex_ratings()``, and ``stiffness_scale`` is ``None`` or passes
    ``checked_stiffness_scale``.
    """

    shaft_model: str | None
    flex: str | None
    stiffness_scale: float | None

    def __post_init__(self) -> None:
        if self.shaft_model is not None and not _is_member(
            self.shaft_model, SHAFT_MODELS
        ):
            raise PreconditionError(
                "shaft_model must be in SHAFT_MODELS", self.shaft_model
            )
        if self.flex is not None and not _is_member(self.flex, flex_ratings()):
            raise PreconditionError("flex must be one of flex_ratings()", self.flex)
        if self.stiffness_scale is not None:
            _checked_scale(self.stiffness_scale)


def _is_member(value: object, allowed: tuple[str, ...]) -> bool:
    return isinstance(value, str) and value in allowed


def _checked_scale(value: object) -> float:
    """``checked_stiffness_scale`` with its ``ValueError`` as the contract error."""
    try:
        return checked_stiffness_scale(value)
    except ValueError as exc:
        raise PreconditionError(str(exc), value) from exc


def _stiffness_scale(shaft: Mapping[str, Any]) -> float | None:
    """Recorded ``stiffness_scale``; ``None`` when omitted, ``PreconditionError`` when bad."""
    raw = shaft.get("stiffness_scale")
    return None if raw is None else _checked_scale(raw)


def _model(spec: Mapping[str, Any]) -> str | None:
    try:
        return shaft_model(spec)
    except ValueError:
        return None


def _flex(shaft: Mapping[str, Any]) -> str | None:
    """Recorded flex as its canonical rating; ``None`` when omitted or invalid."""
    flex = shaft.get("flex")
    if flex is None:
        return None
    try:
        return checked_flex(flex)
    except ValueError:
        return None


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
    club = spec.get("club")
    if not isinstance(club, Mapping):
        return OpenSwingShaftSummary(None, None, None)
    shaft = club.get("shaft")
    if shaft is None:
        return OpenSwingShaftSummary(_model(spec), None, None)
    if not isinstance(shaft, Mapping):
        return OpenSwingShaftSummary(None, None, None)
    return OpenSwingShaftSummary(_model(spec), _flex(shaft), _stiffness_scale(shaft))


def format_shaft_label(
    summary: OpenSwingShaftSummary, settings: ShaftSummarySettings | None = None
) -> str:
    """Format an :class:`OpenSwingShaftSummary` for Model Explorer display.

    Every unknown (``None``) field reads as ``settings.unknown_text``.

    Raises:
        TypeError: ``summary`` is not an :class:`OpenSwingShaftSummary`, or
            ``settings`` is neither ``None`` nor :class:`ShaftSummarySettings`.
    """
    if not isinstance(summary, OpenSwingShaftSummary):
        raise TypeError(
            f"summary must be an OpenSwingShaftSummary, got {type(summary).__name__}"
        )
    if settings is not None and not isinstance(settings, ShaftSummarySettings):
        raise TypeError(
            f"settings must be ShaftSummarySettings, got {type(settings).__name__}"
        )
    active = settings or default_shaft_summary_settings()
    unknown = active.unknown_text
    scale = (
        unknown
        if summary.stiffness_scale is None
        else active.stiffness_format.format(summary.stiffness_scale)
    )
    model = unknown if summary.shaft_model is None else summary.shaft_model
    flex = unknown if summary.flex is None else summary.flex
    return f"Shaft: {model} | Flex: {flex} | Stiffness: {scale}"
