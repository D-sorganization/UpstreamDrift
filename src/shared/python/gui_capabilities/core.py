"""Shared GUI capability registry, presets, and walkthroughs (#17988 WP1).

Pure data contract shared by the PyQt6 desktop GUI and the web GUI: the
registry serialises to plain JSON, so both surfaces render the same
capabilities without duplicating schema or copy. Presets are labels/hooks
only; they make no physics claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
import math
from typing import Any, Final


class GuiCapabilityError(Exception):
    """Base class for GUI capability contract violations.

    ``code`` is a stable machine-readable reason: ``invalid_type``,
    ``empty_value``, ``out_of_range``, ``unknown_value`` or ``duplicate_id``.
    """

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class GuiCapabilityTypeError(GuiCapabilityError, TypeError):
    """A value has the wrong type."""

    def __init__(self, message: str, *, code: str = "invalid_type") -> None:
        super().__init__(message, code=code)


class GuiCapabilityValueError(GuiCapabilityError, ValueError):
    """A value has the right type but breaks the contract."""


class TracerStyle(StrEnum):
    """Selectable ball-flight tracer render styles."""

    BROADCAST_SOLID = "broadcast_solid"
    TRANSLUCENT_RIBBON = "translucent_ribbon"
    DASHED_TELEMETRY = "dashed_telemetry"
    OFF = "off"


def parse_tracer_style(value: str | TracerStyle) -> TracerStyle:
    """Return the :class:`TracerStyle` for ``value`` or fail closed."""
    if isinstance(value, TracerStyle):
        return value
    if not isinstance(value, str):
        raise GuiCapabilityTypeError(
            f"tracer style must be a str or TracerStyle, got {type(value).__name__}"
        )
    try:
        return TracerStyle(value)
    except ValueError as exc:
        raise GuiCapabilityValueError(
            f"unknown tracer style: {value!r}", code="unknown_value"
        ) from exc


def format_tracer_style_label(style: TracerStyle) -> str:
    """Return the human-readable display label for ``style``.

    Precondition: ``style`` is a :class:`TracerStyle` member.
    """
    if not isinstance(style, TracerStyle):
        raise GuiCapabilityTypeError(
            f"expected TracerStyle, got {type(style).__name__}"
        )
    return style.value.replace("_", " ").title()


def _require_non_empty_str(value: object, field_name: str) -> str:
    """Validate that ``value`` is a non-blank string."""
    if not isinstance(value, str):
        raise GuiCapabilityTypeError(
            f"{field_name} must be a str, got {type(value).__name__}"
        )
    if not value.strip():
        raise GuiCapabilityValueError(
            f"{field_name} must be a non-empty string", code="empty_value"
        )
    return value


def _require_positive_finite_float(value: object, field_name: str) -> float:
    """Validate that ``value`` is a finite positive number (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GuiCapabilityTypeError(
            f"{field_name} must be a real number, got {type(value).__name__}"
        )
    try:
        numeric = float(value)
    except OverflowError as exc:
        # The value is left out: a huge int may be too long to format.
        raise GuiCapabilityValueError(
            f"{field_name} must be finite and > 0, got an oversized int",
            code="out_of_range",
        ) from exc
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise GuiCapabilityValueError(
            f"{field_name} must be finite and > 0, got {value!r}", code="out_of_range"
        )
    return numeric


@dataclass(frozen=True)
class Preset:
    """One selectable preset: stable id, display label, guidance tooltip."""

    id: str
    label: str
    tooltip: str = ""

    def __post_init__(self) -> None:
        """Enforce non-empty identifier/label and string tooltip."""
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.label, "label")
        if not isinstance(self.tooltip, str):
            raise GuiCapabilityTypeError(
                f"tooltip must be a str, got {type(self.tooltip).__name__}"
            )


@dataclass(frozen=True)
class SwingVariationPreset:
    """Swing-family variation hook (#17860 preset vocabulary, label only)."""

    id: str
    label: str
    arc_length_scale: float = 1.0
    target_chs_mph: float | None = None

    def __post_init__(self) -> None:
        """Enforce finite positive numeric scales and non-empty labels."""
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.label, "label")
        object.__setattr__(
            self,
            "arc_length_scale",
            _require_positive_finite_float(self.arc_length_scale, "arc_length_scale"),
        )
        if self.target_chs_mph is not None:
            object.__setattr__(
                self,
                "target_chs_mph",
                _require_positive_finite_float(self.target_chs_mph, "target_chs_mph"),
            )


@dataclass(frozen=True)
class WalkthroughCard:
    """One in-app quick-start card: title plus ordered steps."""

    id: str
    title: str
    steps: tuple[str, ...]

    def __post_init__(self) -> None:
        """Enforce non-empty id, title, and non-empty tuple of non-empty steps."""
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.title, "title")
        if not isinstance(self.steps, tuple) or not self.steps:
            raise GuiCapabilityValueError(
                "steps must be a non-empty tuple of strings", code="empty_value"
            )
        for step in self.steps:
            _require_non_empty_str(step, "step")


@dataclass(frozen=True)
class GuiCapabilityRegistry:
    """Immutable registry of GUI capabilities shared by desktop and web."""

    tracer_styles: tuple[TracerStyle, ...]
    shaft_flex_presets: tuple[Preset, ...]
    ball_position_presets: tuple[Preset, ...]
    swing_variation_presets: tuple[SwingVariationPreset, ...]
    showcase_exports: tuple[Preset, ...]
    walkthroughs: tuple[WalkthroughCard, ...]

    def __post_init__(self) -> None:
        """Reject an invalid registry at construction (see :meth:`validate`)."""
        self.validate()

    def validate(self) -> None:
        """Fail closed on non-tuple groups, wrong items, empties or duplicates."""
        _require_group(self.tracer_styles, TracerStyle, "tracer_styles")
        _require_group(self.shaft_flex_presets, Preset, "shaft_flex_presets")
        _require_group(self.ball_position_presets, Preset, "ball_position_presets")
        _require_group(
            self.swing_variation_presets,
            SwingVariationPreset,
            "swing_variation_presets",
        )
        _require_group(self.showcase_exports, Preset, "showcase_exports")
        _require_group(
            self.walkthroughs, WalkthroughCard, "walkthroughs", allow_empty=True
        )
        _require_unique(tuple(s.value for s in self.tracer_styles))
        _require_unique(tuple(p.id for p in self.shaft_flex_presets))
        _require_unique(tuple(p.id for p in self.ball_position_presets))
        _require_unique(tuple(p.id for p in self.swing_variation_presets))
        _require_unique(tuple(p.id for p in self.showcase_exports))
        _require_unique(tuple(c.id for c in self.walkthroughs))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable payload for the web GUI (no host data)."""
        self.validate()
        return {
            "tracer_styles": [
                {"value": s.value, "label": format_tracer_style_label(s)}
                for s in self.tracer_styles
            ],
            "shaft_flex_presets": [_preset_dict(p) for p in self.shaft_flex_presets],
            "ball_position_presets": [
                _preset_dict(p) for p in self.ball_position_presets
            ],
            "swing_variation_presets": [
                {
                    "id": p.id,
                    "label": p.label,
                    "arc_length_scale": p.arc_length_scale,
                    "target_chs_mph": p.target_chs_mph,
                }
                for p in self.swing_variation_presets
            ],
            "showcase_exports": [_preset_dict(p) for p in self.showcase_exports],
            "walkthroughs": [
                {"id": c.id, "title": c.title, "steps": list(c.steps)}
                for c in self.walkthroughs
            ],
        }


def _require_group(
    group: object, item_type: type, name: str, *, allow_empty: bool = False
) -> None:
    """Fail closed unless ``group`` is a tuple holding only ``item_type``."""
    if not isinstance(group, tuple):
        raise GuiCapabilityTypeError(
            f"{name} must be a tuple, got {type(group).__name__}"
        )
    for item in group:
        if not isinstance(item, item_type):
            raise GuiCapabilityTypeError(
                f"{name} items must be {item_type.__name__}, got {type(item).__name__}"
            )
    if not group and not allow_empty:
        raise GuiCapabilityValueError(
            f"capability registry group {name} must not be empty", code="empty_value"
        )


def _require_unique(ids: tuple[str, ...]) -> None:
    """Fail closed when ``ids`` repeats an identifier."""
    if len(set(ids)) != len(ids):
        raise GuiCapabilityValueError(
            f"duplicate capability id in registry: {ids}", code="duplicate_id"
        )


def _preset_dict(preset: Preset) -> dict[str, str]:
    """Serialise one preset to a plain dictionary."""
    return {"id": preset.id, "label": preset.label, "tooltip": preset.tooltip}


DEFAULT_REGISTRY: Final[GuiCapabilityRegistry] = GuiCapabilityRegistry(
    tracer_styles=(
        TracerStyle.BROADCAST_SOLID,
        TracerStyle.TRANSLUCENT_RIBBON,
        TracerStyle.DASHED_TELEMETRY,
        TracerStyle.OFF,
    ),
    shaft_flex_presets=(
        Preset("extra_stiff", "Extra Stiff (X)", "Firmest shaft-flex preset label."),
        Preset("stiff", "Stiff (S)", "Firm shaft-flex preset label."),
        Preset("regular", "Regular (R)", "Default shaft-flex preset label."),
        Preset("senior", "Senior (A)", "Softer shaft-flex preset label."),
        Preset("ladies", "Ladies (L)", "Softest shaft-flex preset label."),
    ),
    ball_position_presets=(
        Preset("back", "Back", "Ball positioned toward the back foot."),
        Preset("middle", "Middle", "Ball centred between the feet (default)."),
        Preset("front", "Front", "Ball positioned toward the front foot."),
    ),
    swing_variation_presets=(
        SwingVariationPreset("baseline", "Baseline"),
        SwingVariationPreset("125mph", "125 mph", target_chs_mph=125.0),
        SwingVariationPreset("longer", "Longer arc (+12%)", arc_length_scale=1.12),
        SwingVariationPreset("shorter", "Shorter arc (-12%)", arc_length_scale=0.88),
    ),
    showcase_exports=(
        Preset(
            "parkland_fairway",
            "Parkland Fairway Showcase",
            "Export the Parkland Fairway showcase scene.",
        ),
    ),
    walkthroughs=(),
)


def get_default_registry() -> GuiCapabilityRegistry:
    """Return the validated default registry."""
    DEFAULT_REGISTRY.validate()
    return DEFAULT_REGISTRY


@dataclass(frozen=True)
class GuiSelectionState:
    """Current GUI selections; unknown values fail closed at construction."""

    tracer_style: TracerStyle = TracerStyle.BROADCAST_SOLID
    shaft_flex_preset: str = "regular"
    ball_position_preset: str = "middle"
    swing_variation_preset: str = "baseline"
    showcase_export: str = "parkland_fairway"
    registry: GuiCapabilityRegistry | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.registry is None:
            active_registry = get_default_registry()
        elif isinstance(self.registry, GuiCapabilityRegistry):
            self.registry.validate()
            active_registry = self.registry
        else:
            raise GuiCapabilityTypeError(
                f"registry must be a GuiCapabilityRegistry, got {type(self.registry).__name__}"
            )
        parsed_style = parse_tracer_style(self.tracer_style)
        if parsed_style not in active_registry.tracer_styles:
            raise GuiCapabilityValueError(
                f"unknown tracer style: {parsed_style.value!r}", code="unknown_value"
            )
        object.__setattr__(self, "tracer_style", parsed_style)
        _require_member(
            self.shaft_flex_preset,
            {p.id for p in active_registry.shaft_flex_presets},
            "shaft flex preset",
        )
        _require_member(
            self.ball_position_preset,
            {p.id for p in active_registry.ball_position_presets},
            "ball position preset",
        )
        _require_member(
            self.swing_variation_preset,
            {p.id for p in active_registry.swing_variation_presets},
            "swing variation preset",
        )
        _require_member(
            self.showcase_export,
            {p.id for p in active_registry.showcase_exports},
            "showcase export",
        )

    def with_tracer_style(self, style: str | TracerStyle) -> GuiSelectionState:
        """Return a copy with the tracer style replaced."""
        return replace(self, tracer_style=parse_tracer_style(style))


def _require_member(value: object, valid: set[str], kind: str) -> None:
    """Fail closed when ``value`` is not a string member of ``valid``."""
    if not isinstance(value, str):
        raise GuiCapabilityTypeError(
            f"{kind} must be a str, got {type(value).__name__}"
        )
    if value not in valid:
        raise GuiCapabilityValueError(
            f"unknown {kind}: {value!r}", code="unknown_value"
        )
