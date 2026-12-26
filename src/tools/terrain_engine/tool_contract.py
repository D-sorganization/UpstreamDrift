"""Headless tool contract for the Terrain Engine tile (Epic #17252)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.shared.python.physics.terrain_presets import get_environment_preset_names
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "terrain_engine"
TITLE = "Terrain Engine"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("environment", "Environment"),
    ("geometry", "Geometry & Slope"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("preset", "select", "environment", None, "Procedural golf environment preset."),
    ("width", "number", "geometry", "m", "Optional width override (> 0)."),
    ("length", "number", "geometry", "m", "Optional length override (> 0)."),
    (
        "slope_angle_deg",
        "number",
        "geometry",
        "deg",
        "Uniform terrain slope angle in [-45, 45] degrees.",
    ),
    (
        "slope_direction_deg",
        "number",
        "geometry",
        "deg",
        "Downslope azimuth in [0, 360) degrees.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("terrain", "application/json", "download", "Terrain Specification JSON"),
)


class TerrainEngineContractInputs(BaseModel):
    """Input model mirroring ``CreateEnvironmentRequest`` with bounds."""

    preset: str = Field(
        default="fairway", description="Preset name from terrain_presets."
    )
    width: float | None = Field(
        default=None, gt=0.0, description="Optional width override (meters)."
    )
    length: float | None = Field(
        default=None, gt=0.0, description="Optional length override (meters)."
    )
    slope_angle_deg: float = Field(
        default=0.0, ge=-45.0, le=45.0, description="Slope angle (degrees)."
    )
    slope_direction_deg: float = Field(
        default=0.0, ge=0.0, lt=360.0, description="Slope direction (degrees)."
    )


def terrain_engine_contract() -> ToolContract:
    """Return the version-1 contract of the ``terrain_engine`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            TerrainEngineContractInputs,
            defaults=TerrainEngineContractInputs(),
            enums={"preset": tuple(get_environment_preset_names())},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
