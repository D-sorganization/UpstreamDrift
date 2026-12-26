"""Headless tool contract for the Actuator Controls tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from src.api.models.requests import (
    VALID_ACTUATOR_CONTROL_TYPES,
    ActuatorCommandRequest,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "actuator_controls"
TITLE = "Actuator Controls"

_GROUPS: tuple[tuple[str, str], ...] = (("command", "Actuator Command"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("actuator_index", "number", "command", None, "Index of the actuator (>= 0)."),
    ("value", "number", "command", None, "Command value for the selected control."),
    ("control_type", "select", "command", None, "Actuator control law type."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("actuator_command", "application/json", "download", "Actuator Command Result"),
)


def actuator_controls_contract() -> ToolContract:
    """Return the version-1 contract of the ``actuator_controls`` tile."""
    schema = build_strict_input_schema(
        ActuatorCommandRequest,
        enums={"control_type": tuple(sorted(VALID_ACTUATOR_CONTROL_TYPES))},
    )
    # Not an input: the page cannot enter a mapping, and the route never reads it.
    del schema["properties"]["parameters"]
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
