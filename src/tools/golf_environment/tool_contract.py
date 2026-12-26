"""Headless tool contract for the Golf Environment tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.golf_environment.shots import load_shots_settings
from src.tools.native_viewer_export.display_units import DISTANCE_UNITS
from src.tools.native_viewer_export.shot_setup import load_shot_setup_settings

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "golf_environment"
TITLE = "Golf Environment"
# The exporter refuses a larger club roll or ball shift.
_LIMITS = load_shot_setup_settings()

_COURSE_GROUPS: tuple[tuple[str, str], ...] = (
    ("swing", "Swing"),
    ("hole", "Course Hole"),
    ("display", "Display Units"),
    ("shot", "Shot Setup"),
)
_COURSE_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("bundle", "file", "swing", None, "Swing input bundle (.npz) to take shots from."),
    ("swing_name", "text", "swing", None, "Name of the swing."),
    ("club", "text", "swing", None, "Club of the swing, such as Driver or 7-iron."),
    ("hole_preset", "select", "hole", None, "Course hole preset from shots settings."),
    ("hole_length_m", "number", "hole", "m", "Optional tee-to-pin override (> 0 m)."),
    ("distance_unit", "select", "display", None, "Distance display unit."),
    (
        "distance_decimals",
        "number",
        "display",
        None,
        "Non-negative decimal places for displayed distances.",
    ),
    (
        "club_roll_deg",
        "number",
        "shot",
        "deg",
        "Club roll in the hands (positive opens the face).",
    ),
    (
        "ball_shift_m",
        "number",
        "shot",
        "m",
        "Ball position shift (positive = toward the target).",
    ),
)
_COURSE_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("hole_shots", "application/json", "dispersion_chart", "Hole Shots Table"),
    ("hole_figure", "image/png", "report_preview", "Hole Trajectory Figure"),
)


class GolfEnvironmentContractInputs(BaseModel):
    """Input model aligned with ``shots.py`` and ``DisplayUnits`` preconditions."""

    bundle: str = Field(min_length=1, description="Swing input bundle file.")
    swing_name: str = Field(pattern=r"\S", description="Swing name.")
    club: str = Field(pattern=r"\S", description="Club label of the swing.")
    hole_preset: str = Field(
        default="par4",
        description="Hole preset key from shots_settings.json.",
    )
    hole_length_m: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional positive tee-to-pin hole length override [m].",
    )
    distance_unit: str = Field(
        default="yd",
        description="Distance unit for labels.",
    )
    distance_decimals: int = Field(
        default=0,
        ge=0,
        le=6,
        description="Decimal places of distance labels.",
    )
    club_roll_deg: float = Field(
        default=0.0,
        ge=-_LIMITS.max_abs_roll_deg,
        le=_LIMITS.max_abs_roll_deg,
        description="Club roll angle in hands [degrees].",
    )
    ball_shift_m: float = Field(
        default=0.0,
        ge=-_LIMITS.max_abs_ball_shift_m,
        le=_LIMITS.max_abs_ball_shift_m,
        description="Ball placement shift [m].",
    )


def golf_environment_contract() -> ToolContract:
    """Return the version-1 contract of the ``golf_environment`` tile."""
    hole_cfg = load_shots_settings()["hole"]
    preset_keys = tuple(sorted(hole_cfg["presets"]))
    schema = build_strict_input_schema(
        GolfEnvironmentContractInputs,
        enums={
            "hole_preset": preset_keys,
            "distance_unit": DISTANCE_UNITS,
        },
    )
    schema["properties"]["hole_preset"]["default"] = str(hole_cfg["default"])
    return ToolContract(
        results=build_result_hints(_COURSE_RESULTS),
        ui_hints=build_ui_hints(_COURSE_GROUPS, _COURSE_FIELDS),
        input_schema=schema,
        title=TITLE,
        tool_id=TOOL_ID,
        schema_version=SCHEMA_VERSION,
    )
