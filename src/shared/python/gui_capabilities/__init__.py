"""Shared pure-data GUI capability registry and selection contract (Refs #17988).

Exposes the JSON-serialisable registry schema, presets, tracer styles,
walkthrough card contract, and fail-closed selection state shared by desktop
and web surfaces.
"""

from __future__ import annotations

from src.shared.python.gui_capabilities.core import (
    GuiCapabilityError,
    GuiCapabilityRegistry,
    GuiCapabilityTypeError,
    GuiCapabilityValueError,
    GuiSelectionState,
    Preset,
    SwingVariationPreset,
    TracerStyle,
    WalkthroughCard,
    format_tracer_style_label,
    get_default_registry,
    parse_tracer_style,
)

__all__ = [
    "GuiCapabilityError",
    "GuiCapabilityRegistry",
    "GuiCapabilityTypeError",
    "GuiCapabilityValueError",
    "GuiSelectionState",
    "Preset",
    "SwingVariationPreset",
    "TracerStyle",
    "WalkthroughCard",
    "format_tracer_style_label",
    "get_default_registry",
    "parse_tracer_style",
]
