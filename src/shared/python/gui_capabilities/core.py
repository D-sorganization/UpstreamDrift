"""Shared GUI capability registry, presets, and walkthroughs (#17988 WP1).

Pure data contract shared by the PyQt6 desktop GUI and the web GUI: the
registry serialises to plain JSON, so both surfaces render the same
capabilities without duplicating schema or copy. Presets are labels/hooks
only; they make no physics claim.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import math
from typing import Any, Final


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
    try:
        return TracerStyle(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown tracer style: {value!r}") from exc


def format_tracer_style_label(style: TracerStyle) -> str:
    """Return the human-readable display label for ``style``.

    Precondition: ``style`` is a :class:`TracerStyle` member.
    """
    if not isinstance(style, TracerStyle):
        raise TypeError(f"expected TracerStyle, got {type(style).__name__}")
    return style.value.replace("_", " ").title()


def _require_non_empty_str(value: object, field_name: str) -> str:
    """Validate that ``value`` is a non-blank string."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_positive_finite_float(value: object, field_name: str) -> float:
    """Validate that ``value`` is a finite positive number (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a real number, got {type(value).__name__}"
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{field_name} must be finite and > 0, got {value!r}")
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
            raise TypeError(f"tooltip must be a str, got {type(self.tooltip).__name__}")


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
            raise ValueError("steps must be a non-empty tuple of strings")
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

    def validate(self) -> None:
        """Fail closed on duplicate ids or empty preset groups."""
        groups: tuple[tuple[str, ...], ...] = (
            tuple(s.value for s in self.tracer_styles),
            tuple(p.id for p in self.shaft_flex_presets),
            tuple(p.id for p in self.ball_position_presets),
            tuple(p.id for p in self.swing_variation_presets),
            tuple(p.id for p in self.showcase_exports),
            tuple(c.id for c in self.walkthroughs),
        )
        for ids in groups:
            if not ids:
                raise ValueError("capability registry groups must not be empty")
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate capability id in registry: {ids}")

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
    walkthroughs=(
        WalkthroughCard(
            "quick_start",
            "Quick Start",
            (
                "Pick a model from the grid to launch it in a tab.",
                "Use Help in the menu bar to reopen this guidance any time.",
            ),
        ),
        WalkthroughCard(
            "tracer_style",
            "Choose a Tracer Style",
            (
                "Open the tracer-style control in the viewer toolbar.",
                "Pick Broadcast Solid for a clean solid trail, Translucent "
                "Ribbon for a soft ribbon, Dashed Telemetry for dashed "
                "segment markers, or Off to hide the tracer.",
            ),
        ),
        WalkthroughCard(
            "showcase_export",
            "Export the Parkland Fairway Showcase",
            (
                "Select Parkland Fairway Showcase in the export presets.",
                "Choose Export and pick the destination folder.",
            ),
        ),
        WalkthroughCard(
            "swing_variations",
            "Swing Variations, Shaft Flex & Ball Position",
            (
                "Choose a swing variation preset: Baseline, 125 mph, "
                "Longer arc (+12%), or Shorter arc (-12%).",
                "Set the shaft-flex label (X/S/R/A/L) and ball position "
                "(Back/Middle/Front) before running the comparison.",
            ),
        ),
    ),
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

    def __post_init__(self) -> None:
        registry = get_default_registry()
        object.__setattr__(self, "tracer_style", parse_tracer_style(self.tracer_style))
        _require_member(
            self.shaft_flex_preset,
            {p.id for p in registry.shaft_flex_presets},
            "shaft flex preset",
        )
        _require_member(
            self.ball_position_preset,
            {p.id for p in registry.ball_position_presets},
            "ball position preset",
        )
        _require_member(
            self.swing_variation_preset,
            {p.id for p in registry.swing_variation_presets},
            "swing variation preset",
        )
        _require_member(
            self.showcase_export,
            {p.id for p in registry.showcase_exports},
            "showcase export",
        )

    def with_tracer_style(self, style: str | TracerStyle) -> GuiSelectionState:
        """Return a copy with the tracer style replaced."""
        return replace(self, tracer_style=parse_tracer_style(style))


def _require_member(value: str, valid: set[str], kind: str) -> None:
    """Fail closed when ``value`` is not a member of ``valid``."""
    if value not in valid:
        raise ValueError(f"unknown {kind}: {value!r}")
