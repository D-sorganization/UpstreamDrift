"""Read-only showcase discovery and preset validation for both clients (#17987).

The shared registry owns all IDs, labels, defaults and variation targets. The
layout is a specification only. Neither endpoint accepts files, starts a
simulation or renders a scene.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from src.shared.python.gui_capabilities import (
    GuiCapabilityError,
    GuiSelectionState,
    Preset,
    SwingVariationPreset,
    TracerStyle,
    WalkthroughCard,
    get_default_registry,
    parse_tracer_style,
)
from src.shared.python.showcase.side_by_side_cli import (
    SUPPORTED_INPUT_EXTS,
    ShowcaseLayout,
    build_showcase_layout,
)

router = APIRouter(prefix="/showcase", tags=["showcase"])
_DEFAULTS = GuiSelectionState()


class ShowcaseSelection(BaseModel):
    """Only published selection fields are accepted. Omitted fields use shared defaults."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    tracer_style: str = _DEFAULTS.tracer_style.value
    shaft_flex_preset: str = _DEFAULTS.shaft_flex_preset
    ball_position_preset: str = _DEFAULTS.ball_position_preset
    swing_variation_preset: str = _DEFAULTS.swing_variation_preset
    showcase_export: str = _DEFAULTS.showcase_export

    def checked(self) -> GuiSelectionState:
        """Validate membership against the built-in registry, never a client override."""
        return GuiSelectionState(
            tracer_style=parse_tracer_style(self.tracer_style),
            shaft_flex_preset=self.shaft_flex_preset,
            ball_position_preset=self.ball_position_preset,
            swing_variation_preset=self.swing_variation_preset,
            showcase_export=self.showcase_export,
        )


class TracerChoice(BaseModel):
    """Machine ID and display label as published by the registry."""

    value: TracerStyle
    label: str


class ShowcaseRegistry(BaseModel):
    """Expose the shared JSON structure in both clients' OpenAPI schema."""

    tracer_styles: list[TracerChoice]
    shaft_flex_presets: list[Preset]
    ball_position_presets: list[Preset]
    swing_variation_presets: list[SwingVariationPreset]
    showcase_exports: list[Preset]
    walkthroughs: list[WalkthroughCard]


class ShowcaseGuide(BaseModel):
    """A client can preview the layout and defaults without opening a file."""

    registry: ShowcaseRegistry
    defaults: ShowcaseSelection
    layout: ShowcaseLayout
    input_extensions: list[str]
    execution_available: Literal[False] = False


class ValidatedShowcaseSelection(BaseModel):
    """A valid selection and the requested variation, with no predicted results."""

    selection: ShowcaseSelection
    variation: SwingVariationPreset
    execution_available: Literal[False] = False


@router.get("/guide")
def showcase_guide() -> ShowcaseGuide:
    """Discover preset choices, tooltips and the validated side-by-side layout."""
    return ShowcaseGuide(
        registry=ShowcaseRegistry.model_validate(get_default_registry().to_dict()),
        defaults=ShowcaseSelection(),
        layout=build_showcase_layout(),
        input_extensions=sorted(SUPPORTED_INPUT_EXTS),
    )


@router.post("/selection/validate")
def validate_selection(selection: ShowcaseSelection) -> ValidatedShowcaseSelection:
    """Resolve one selection or reject unknown IDs without reflecting user input."""
    try:
        checked = selection.checked()
    except GuiCapabilityError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code}) from exc

    variation = next(
        preset
        for preset in get_default_registry().swing_variation_presets
        if preset.id == checked.swing_variation_preset
    )
    return ValidatedShowcaseSelection(selection=selection, variation=variation)
