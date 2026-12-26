"""Headless tool contract for the Swing Objective Lab tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from typing import Any

from src.api.routes.swing_objectives import SwingObjectiveCompareRequest
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "swing_objective_lab"
TITLE = "Swing Objective Lab"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("golfer", "Golfer & Club"),
    ("optimization", "Optimization"),
)
# (input, control, group, unit); help text is derived from the request model.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None], ...] = (
    ("arm_mass_kg", "number", "golfer", "kg"),
    ("shaft_mass_kg", "number", "golfer", "kg"),
    ("clubhead_mass_kg", "number", "golfer", "kg"),
    ("arm_length_m", "number", "golfer", "m"),
    ("club_length_m", "number", "golfer", "m"),
    ("top_arm_angle_rad", "number", "golfer", "rad"),
    ("top_wrist_cock_rad", "number", "golfer", "rad"),
    ("duration_s", "number", "optimization", "s"),
    ("hub_torque_nm", "number", "optimization", "N*m"),
    ("wrist_torque_nm", "number", "optimization", "N*m"),
    ("node_count", "number", "optimization", None),
    ("objective_keys", "select", "optimization", None),
)
# The keys of Tools' ``SWING_OBJECTIVES``, in its order. Listed here because the
# optimizer is optional at runtime and the contract is built at server start.
OBJECTIVE_KEYS = (
    "clubhead_speed",
    "centrifugal",
    "coriolis",
    "energy_transfer",
    "impulse_transfer",
    "hand_path_impulse",
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("comparison", "application/json", "download", "Swing Objective Comparison"),
)


def _input_schema() -> dict[str, Any]:
    """Return the request's schema with choosable objectives.

    ``preset_name`` is left out: the route only uses it as a label, so it would
    look like a choice that changes nothing.
    """
    schema = build_strict_input_schema(SwingObjectiveCompareRequest)
    properties = schema["properties"]
    del properties["preset_name"]
    objectives = properties["objective_keys"]
    del objectives["anyOf"]
    objectives |= {
        "type": "array",
        "items": {"type": "string", "enum": list(OBJECTIVE_KEYS)},
        "minItems": 2,
        "uniqueItems": True,
        "default": list(OBJECTIVE_KEYS),
    }
    return schema


def swing_objective_lab_contract() -> ToolContract:
    """Return the version-1 contract of the ``swing_objective_lab`` tile."""
    schema = _input_schema()
    props = schema["properties"]
    field_specs = tuple(
        (name, control, group, unit, str(props[name]["description"]))
        for name, control, group, unit in _FIELDS
    )
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_GROUPS, field_specs),
        results=build_result_hints(_RESULTS),
    )
