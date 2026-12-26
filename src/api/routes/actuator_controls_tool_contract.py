"""Headless tool contract for the Actuator Controls tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from typing import Any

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

#: Request fields that are not inputs: the page cannot enter a mapping, and
#: ``parameters`` is a mapping of polynomial coefficients or PD gains.
_OMITTED = ("parameters",)


def _input_schema() -> dict[str, Any]:
    """Return the request's schema, limited to what the page can enter."""
    schema = build_strict_input_schema(
        ActuatorCommandRequest,
        enums={"control_type": tuple(sorted(VALID_ACTUATOR_CONTROL_TYPES))},
    )
    properties = schema["properties"]
    for name in _OMITTED:
        del properties[name]
    return schema


def actuator_controls_contract() -> ToolContract:
    """Return the version-1 contract of the ``actuator_controls`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
