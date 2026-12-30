"""Headless tool contract for the Ball Flight Simulator tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.shared.python.physics.atmosphere import (
    MAX_VALID_ALTITUDE_M,
    MAX_VALID_TEMPERATURE_C,
    MIN_VALID_ALTITUDE_M,
    MIN_VALID_TEMPERATURE_C,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "ball_flight_simulator"
TITLE = "Ball Flight Simulator"
# ``BallFlightSimulator`` refuses a launch direction outside these limits.
_MAX_LAUNCH_ANGLE_DEG = 90.0
_MAX_AZIMUTH_DEG = 180.0

_FLIGHT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("launch", "Launch Conditions"),
    ("environment", "Environment"),
)
_FLIGHT_CONTROLS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("ball_speed_ms", "number", "launch", "m/s", "Initial ball speed (>= 0 m/s)."),
    ("launch_angle_deg", "number", "launch", "deg", "Vertical launch angle."),
    (
        "azimuth_deg",
        "number",
        "launch",
        "deg",
        "Horizontal launch direction (0 = at the target, positive = left).",
    ),
    ("backspin_rpm", "number", "launch", "rpm", "Backspin magnitude (>= 0 rpm)."),
    (
        "sidespin_rpm",
        "number",
        "launch",
        "rpm",
        "Sidespin rate (positive = rightward curve).",
    ),
    ("wind_speed_ms", "number", "environment", "m/s", "Wind speed (>= 0 m/s)."),
    (
        "wind_direction_deg",
        "number",
        "environment",
        "deg",
        "Direction wind blows toward (0 = tailwind, 90 = to the left, 180 = headwind).",
    ),
    ("altitude_m", "number", "environment", "m", "Altitude above sea level (ISA)."),
    ("temperature_c", "number", "environment", "C", "Reference air temperature (ISA)."),
)
_FLIGHT_OUTPUTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("trajectory", "application/json", "kinematics_3d", "Ball Flight Trajectory"),
    ("summary", "application/json", "report_preview", "Ball Flight Summary"),
)


class BallFlightSimulatorContractInputs(BaseModel):
    """Input model aligned with ``LaunchConditions`` and ISA environment bounds.

    Bounds mirror ``LaunchConditions.from_user_units``, the launch contract of
    ``BallFlightSimulator``, ``EnvironmentalConditions.from_altitude`` (via
    ``atmosphere`` constants), and ``build_wind_vector`` / ``combine_spins`` with
    no invented caps.
    """

    ball_speed_ms: float = Field(
        default=72.87,
        ge=0.0,
        description="Initial ball speed [m/s] (GUI default ~163 mph).",
    )
    launch_angle_deg: float = Field(
        default=11.0,
        ge=-_MAX_LAUNCH_ANGLE_DEG,
        le=_MAX_LAUNCH_ANGLE_DEG,
        description="Vertical launch angle [degrees].",
    )
    azimuth_deg: float = Field(
        default=0.0,
        ge=-_MAX_AZIMUTH_DEG,
        le=_MAX_AZIMUTH_DEG,
        description="Horizontal launch direction [degrees]; positive = left.",
    )
    backspin_rpm: float = Field(
        default=2500.0,
        ge=0.0,
        description="Backspin rate [rpm].",
    )
    sidespin_rpm: float = Field(
        default=0.0,
        description="Sidespin rate [rpm]; positive = fade/slice rightward curve.",
    )
    wind_speed_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wind speed [m/s].",
    )
    wind_direction_deg: float = Field(
        default=0.0,
        description="Direction wind blows toward [degrees].",
    )
    altitude_m: float = Field(
        default=0.0,
        ge=MIN_VALID_ALTITUDE_M,
        le=MAX_VALID_ALTITUDE_M,
        description="Altitude above mean sea level [m].",
    )
    temperature_c: float = Field(
        default=15.0,
        ge=MIN_VALID_TEMPERATURE_C,
        le=MAX_VALID_TEMPERATURE_C,
        description="Ground/reference temperature [C].",
    )


def ball_flight_simulator_contract() -> ToolContract:
    """Return the version-1 contract of the ``ball_flight_simulator`` tile."""
    inputs = BallFlightSimulatorContractInputs()
    return ToolContract(
        tool_id=TOOL_ID,
        title=TITLE,
        schema_version=SCHEMA_VERSION,
        input_schema=build_strict_input_schema(
            BallFlightSimulatorContractInputs,
            defaults=inputs,
        ),
        ui_hints=build_ui_hints(_FLIGHT_SECTIONS, _FLIGHT_CONTROLS),
        results=build_result_hints(_FLIGHT_OUTPUTS),
    )
