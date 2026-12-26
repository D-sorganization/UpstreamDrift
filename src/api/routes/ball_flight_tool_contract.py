"""Headless versioned tool contract for the Shot Tracer tile (Epic #17252).

Defines the schema-driven contract directly from ``BallFlightSimulationRequest``
without exposing a top-level ``router`` so ``route_registry.py`` skips this module
until batch registration in ``src/api/routes/tool_contracts.py``.
"""

from __future__ import annotations

from typing import Literal

from src.api.routes.ball_flight import BallFlightSimulationRequest
from src.shared.python.physics.flight_models import FlightModelType
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "shot_tracer"
TITLE = "Shot Tracer"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("launch", "Launch Conditions"),
    ("environment", "Wind & Atmosphere"),
    ("model", "Flight Model & Integration"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None], ...] = (
    ("ball_speed_mps", "number", "launch", "m/s"),
    ("launch_angle_deg", "number", "launch", "deg"),
    ("azimuth_angle_deg", "number", "launch", "deg"),
    ("spin_rate_rpm", "number", "launch", "rpm"),
    ("spin_axis_tilt_deg", "number", "launch", "deg"),
    ("wind_speed_mps", "number", "environment", "m/s"),
    ("wind_direction_deg", "number", "environment", "deg"),
    ("model_name", "select", "model", None),
    ("max_time_s", "number", "model", "s"),
    ("time_step_s", "number", "model", "s"),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("trajectory", "application/json", "download", "Ball Flight Trajectory"),
)


def shot_tracer_contract() -> ToolContract:
    """Return the version-1 contract of the ``shot_tracer`` launcher tile.

    ``models`` is left out: it overrides ``model_name``, and the page sends an
    unused multiple choice as an empty list, which the request refuses.
    """
    schema = build_strict_input_schema(
        BallFlightSimulationRequest,
        enums={"model_name": tuple(model.value for model in FlightModelType)},
    )
    properties = schema["properties"]
    del properties["models"]
    fields = tuple(
        (name, control, group, unit, str(properties[name]["description"]))
        for name, control, group, unit in _FIELDS
    )
    return ToolContract(
        schema_version=SCHEMA_VERSION,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_GROUPS, fields),
        results=build_result_hints(_RESULTS),
    )
