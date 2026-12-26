"""Headless tool contract for the Force Overlays tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from src.api.models.requests import VALID_FORCE_TYPES, ForceOverlayRequest
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "force_overlays"
TITLE = "Force Overlays"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("visibility", "Visibility & Selection"),
    ("scaling", "Arrow Scaling"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("enabled", "toggle", "visibility", None, "Whether overlays are visible."),
    ("force_types", "select", "visibility", None, "Force types to display."),
    (
        "body_filter",
        "text",
        "visibility",
        None,
        "Optional list of body names (null = all).",
    ),
    ("groups", "text", "visibility", None, "Optional enabled overlay groups."),
    ("show_labels", "toggle", "visibility", None, "Show magnitude labels."),
    (
        "color_by_magnitude",
        "toggle",
        "visibility",
        None,
        "Color-code arrows by magnitude.",
    ),
    ("scale_mode", "select", "scaling", None, "Arrow scaling mode."),
    (
        "scale_factor",
        "number",
        "scaling",
        None,
        "Arrow length scaling factor (0, 1.0].",
    ),
    (
        "reference_force_n",
        "number",
        "scaling",
        "N",
        "Body weight or series peak reference force (> 0).",
    ),
    (
        "reference_length_m",
        "number",
        "scaling",
        "m",
        "Arrow length (m) for one reference force (> 0).",
    ),
    ("kind_scale", "text", "scaling", None, "Optional per-WrenchKind multipliers."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("force_overlay", "application/json", "download", "Force/Torque Overlay Payload"),
)


def force_overlays_contract() -> ToolContract:
    """Return the version-1 contract of the ``force_overlays`` launcher tile."""
    schema = build_strict_input_schema(ForceOverlayRequest)
    force_types = schema["properties"]["force_types"]
    force_types["default"] = ["applied"]
    force_types["items"]["enum"] = sorted(VALID_FORCE_TYPES)
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
