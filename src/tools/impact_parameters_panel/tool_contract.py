"""Headless tool contract for the Impact Parameters tile (Epic #17252).

Describes the launch-monitor target-frame and display inputs as strict JSON
Schema with UI hints and result viewers without importing PyQt6 or ``src.api``,
so the contract can be served over HTTP and rendered by the schema-driven
React/Tauri client.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.shared.python.impact_parameters.panel_model import UNITS
from src.shared.python.impact_parameters.target_frame import (
    HANDEDNESS,
    UD_DEFAULT_FRAME_ID,
    UD_DEFAULT_TARGET_DIR,
    UD_DEFAULT_UP,
)
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints

TOOL_ID = "impact_parameters"
TOOL_TITLE = "Impact Parameters"

ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
Handedness = Literal["right", "left"]
SpeedUnit = Literal["mph", "m/s"]

DEFAULT_HANDEDNESS: Handedness = "right"
DEFAULT_SPEED_UNIT: SpeedUnit = "mph"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Input Source"),
    ("frame", "Target Line Frame"),
    ("display", "Display"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    (
        "source_path",
        "file",
        "source",
        None,
        "Optional path to a swing export JSON or C3D capture file.",
    ),
    (
        "impact_time_s",
        "number",
        "source",
        "s",
        "Optional explicit impact timestamp override (>= 0 s).",
    ),
    (
        "handedness",
        "select",
        "frame",
        None,
        "Golfer handedness; left mirrors lateral sign conventions only.",
    ),
    (
        "heading_deg",
        "number",
        "frame",
        "deg",
        "Counter-clockwise rotation of the default target line about up.",
    ),
    (
        "target_dir",
        "vector3",
        "frame",
        None,
        "Horizontal unit vector pointing toward the target (world frame).",
    ),
    (
        "up",
        "vector3",
        "frame",
        None,
        "Unit up vector orthogonal to target_dir (ADR-0041 default Z-up).",
    ),
    (
        "ball_m",
        "vector3",
        "frame",
        "m",
        "Ball position in world coordinates.",
    ),
    (
        "ground_height_m",
        "number",
        "frame",
        "m",
        "Ground plane height along the up axis.",
    ),
    (
        "frame_id",
        "text",
        "frame",
        None,
        "Human-readable frame label recorded alongside computed results.",
    ),
    (
        "units",
        "select",
        "display",
        None,
        "Speed unit for clubhead speed rows ('mph' or 'm/s').",
    ),
    (
        "include_d_plane",
        "toggle",
        "display",
        None,
        "Include D-plane and path-view angles in the returned card payload.",
    ),
    (
        "include_unavailable_reasons",
        "toggle",
        "display",
        None,
        "Preserve explicit reasons for unavailable quantities instead of zeroing.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("impact_card", "application/json", "report_preview", "Impact Parameters Card"),
    (
        "impact_parameters_json",
        "application/json",
        "download",
        "Impact Parameters JSON",
    ),
)


class ImpactParametersToolInputs(BaseModel):
    """Flat, validated inputs for the headless ``impact_parameters`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    source_path: str = ""
    impact_time_s: float | None = Field(default=None, ge=0.0)
    handedness: Handedness = DEFAULT_HANDEDNESS
    heading_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    target_dir: tuple[float, float, float] = UD_DEFAULT_TARGET_DIR
    up: tuple[float, float, float] = UD_DEFAULT_UP
    ball_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_height_m: float = 0.0
    frame_id: str = UD_DEFAULT_FRAME_ID
    units: SpeedUnit = DEFAULT_SPEED_UNIT
    include_d_plane: bool = True
    include_unavailable_reasons: bool = True


def _ui_hints() -> UiHints:
    """Return UI groups and ordered field hints for ``ImpactParametersToolInputs``."""
    groups = [{"id": gid, "title": title} for gid, title in _GROUPS]
    fields: dict[str, dict[str, Any]] = {}
    orders: dict[str, int] = {}
    for name, control, group, unit, text in _FIELDS:
        order = orders.get(group, 0)
        orders[group] = order + 1
        hint: dict[str, Any] = {
            "control": control,
            "group": group,
            "order": order,
            "help": text,
        }
        if unit is not None:
            hint["unit"] = unit
        fields[name] = hint
    return UiHints.model_validate({"groups": groups, "fields": fields})


def _input_schema() -> dict[str, Any]:
    """Return strict JSON Schema for ``ImpactParametersToolInputs`` with defaults."""
    schema = TypeAdapter(ImpactParametersToolInputs).json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    defaults = ImpactParametersToolInputs()
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
        default_val = getattr(defaults, name)
        prop["default"] = (
            list(default_val) if isinstance(default_val, tuple) else default_val
        )
    if tuple(HANDEDNESS) != ("right", "left"):
        raise ValueError(f"target_frame.HANDEDNESS drifted: {HANDEDNESS!r}")
    if tuple(UNITS) != ("mph", "m/s"):
        raise ValueError(f"panel_model.UNITS drifted: {UNITS!r}")
    properties["handedness"]["enum"] = list(HANDEDNESS)
    properties["units"]["enum"] = list(UNITS)
    return schema


def _result_hints() -> tuple[ResultHint, ...]:
    """Return the ordered result viewer hints for ``impact_parameters``."""
    return tuple(
        ResultHint(kind=kind, media_type=media_type, viewer=viewer, title=title)
        for kind, media_type, viewer, title in _RESULTS
    )


def impact_parameters_contract() -> ToolContract:
    """Return the version-1 contract of the ``impact_parameters`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=_result_hints(),
    )


__all__ = [
    "DEFAULT_HANDEDNESS",
    "DEFAULT_SPEED_UNIT",
    "TOOL_ID",
    "TOOL_TITLE",
    "Handedness",
    "ImpactParametersToolInputs",
    "ResultViewer",
    "SpeedUnit",
    "impact_parameters_contract",
]
