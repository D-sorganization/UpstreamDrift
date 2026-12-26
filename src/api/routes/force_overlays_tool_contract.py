"""Headless tool contract for the Force Overlays tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from typing import Any

from src.api.models.requests import VALID_FORCE_TYPES, ForceOverlayRequest
from src.shared.python.force_overlay.glyphs import DEFAULT_GROUPS, GROUP_LABELS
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
    ("groups", "select", "visibility", None, "Ground and grip arrows to display."),
    ("show_labels", "toggle", "visibility", None, "Show magnitude labels."),
    ("scale_mode", "select", "scaling", None, "Arrow scaling mode."),
    (
        "scale_factor",
        "number",
        "scaling",
        None,
        "Arrow length scaling factor (0, 1.0]; used by fixed only.",
    ),
    (
        "reference_force_n",
        "number",
        "scaling",
        "N",
        "Needed by body_weight (the body weight) and peak (the series peak).",
    ),
    (
        "reference_length_m",
        "number",
        "scaling",
        "m",
        "Arrow length for one reference force (> 0); not used by fixed.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("force_overlay", "application/json", "download", "Force/Torque Overlay Payload"),
)


#: Request fields that are not inputs: the page cannot enter a list of names or a
#: mapping, and the route only echoes ``color_by_magnitude``.
_OMITTED = ("body_filter", "kind_scale", "color_by_magnitude")
#: The overlay draws every kind for ``bias``, because no wrench has that kind.
_FORCE_TYPES = sorted(VALID_FORCE_TYPES - {"bias"})


def _choices(options: list[str], default: list[str]) -> dict[str, Any]:
    """Return the schema of a list whose items are ``options``."""
    items = {"type": "string", "enum": options}
    return {"type": "array", "items": items, "uniqueItems": True, "default": default}


def _input_schema() -> dict[str, Any]:
    """Return the request's schema, limited to what the overlay can draw."""
    schema = build_strict_input_schema(ForceOverlayRequest)
    properties = schema["properties"]
    for name in _OMITTED:
        del properties[name]
    # No force type at all would draw every kind.
    force_types = _choices(_FORCE_TYPES, ["applied"]) | {"minItems": 1}
    properties["force_types"] = {"title": "Force Types"} | force_types
    groups = _choices(sorted(GROUP_LABELS), sorted(DEFAULT_GROUPS))
    properties["groups"] = {"title": "Groups"} | groups
    schema["if"] = {"properties": {"scale_mode": {"enum": ["body_weight", "peak"]}}}
    schema["then"] = {
        "required": ["reference_force_n"],
        "properties": {"reference_force_n": {"type": "number"}},
    }
    return schema


def force_overlays_contract() -> ToolContract:
    """Return the version-1 contract of the ``force_overlays`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
