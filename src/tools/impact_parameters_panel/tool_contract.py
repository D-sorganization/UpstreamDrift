"""Headless tool contract for the Impact Parameters tile (Epic #17252).

Describes the launch-monitor target-frame and display inputs as strict JSON
Schema with UI hints and result viewers without importing PyQt6 or ``src.api``,
so the contract can be served over HTTP and rendered by the schema-driven
React/Tauri client.

``target_dir`` is the single canonical target-line direction vector matching
:class:`src.shared.python.impact_parameters.target_frame.TargetFrame`; the
redundant ``heading_deg`` field is intentionally omitted to avoid conflicting
orientation inputs.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.impact_parameters.panel_model import UNITS
from src.shared.python.impact_parameters.target_frame import (
    HANDEDNESS,
    UD_DEFAULT_FRAME_ID,
    UD_DEFAULT_TARGET_DIR,
    UD_DEFAULT_UP,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "impact_parameters"
TOOL_TITLE = "Impact Parameters"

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
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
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
    target_dir: tuple[float, float, float] = UD_DEFAULT_TARGET_DIR
    up: tuple[float, float, float] = UD_DEFAULT_UP
    ball_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_height_m: float = 0.0
    frame_id: str = UD_DEFAULT_FRAME_ID
    units: SpeedUnit = DEFAULT_SPEED_UNIT
    include_d_plane: bool = True
    include_unavailable_reasons: bool = True


def _input_schema() -> dict[str, Any]:
    """Return strict JSON Schema for ``ImpactParametersToolInputs`` with defaults."""
    if tuple(HANDEDNESS) != ("right", "left"):
        raise ValueError(f"target_frame.HANDEDNESS drifted: {HANDEDNESS!r}")
    if tuple(UNITS) != ("mph", "m/s"):
        raise ValueError(f"panel_model.UNITS drifted: {UNITS!r}")
    return build_strict_input_schema(
        ImpactParametersToolInputs,
        defaults=ImpactParametersToolInputs(),
        enums={
            "handedness": HANDEDNESS,
            "units": UNITS,
        },
    )


def impact_parameters_contract() -> ToolContract:
    """Return the version-1 contract of the ``impact_parameters`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "DEFAULT_HANDEDNESS",
    "DEFAULT_SPEED_UNIT",
    "TOOL_ID",
    "TOOL_TITLE",
    "Handedness",
    "ImpactParametersToolInputs",
    "SpeedUnit",
    "impact_parameters_contract",
]
