"""Shared GUI capability registry and quick-start guidance (#17988 WP1).

Import the pure-data contract from :mod:`.core`; the PyQt6 panel lives in
:mod:`.gui` and is imported only where a GUI is wanted.
"""

from __future__ import annotations

from src.shared.python.gui_capabilities.core import (
    GuiCapabilityRegistry,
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
    "GuiCapabilityRegistry",
    "GuiSelectionState",
    "Preset",
    "SwingVariationPreset",
    "TracerStyle",
    "WalkthroughCard",
    "format_tracer_style_label",
    "get_default_registry",
    "parse_tracer_style",
]
