"""Headless tool contract for the Swing -> Flight Pipeline tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.shared.python.physics.swing_state_providers import (
    DEFAULT_CLUBHEAD_SPEED_MS,
    available_swing_state_providers,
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
TOOL_ID = "swing_flight_pipeline"
TITLE = "Swing → Flight Pipeline"

_PIPELINE_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Engine Source"),
    ("swing", "Swing Impact Parameters"),
)
_PIPELINE_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "provider_id",
        "select",
        "source",
        None,
        "Where the swing comes from: these inputs, or a physics engine swing.",
    ),
    (
        "clubhead_speed_ms",
        "number",
        "swing",
        "m/s",
        "Clubhead speed at impact (> 0 m/s).",
    ),
    (
        "loft_deg",
        "number",
        "swing",
        "deg",
        "Clubface loft angle strictly between 0 and 90 degrees.",
    ),
    (
        "clubhead_mass_kg",
        "number",
        "swing",
        "kg",
        "Effective clubhead mass (> 0 kg); an engine swing uses its model's own.",
    ),
)
_PIPELINE_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("trajectory", "application/json", "kinematics_3d", "Ball Flight Trajectory"),
    ("summary", "application/json", "report_preview", "Pipeline Metrics Summary"),
)


class SwingFlightPipelineContractInputs(BaseModel):
    """Input model aligned with ``SwingStateConfig`` and provider contracts.

    Bounds mirror ``_BaseSwingStateProvider.get_swing_state`` in
    ``src/shared/python/physics/swing_state_providers.py`` with no invented caps.
    """

    provider_id: str = Field(
        default="manual",
        description="Registered swing-state provider identifier.",
    )
    clubhead_speed_ms: float = Field(
        default=DEFAULT_CLUBHEAD_SPEED_MS,
        gt=0.0,
        description="Clubhead speed at impact [m/s].",
    )
    loft_deg: float = Field(
        default=10.5,
        gt=0.0,
        lt=90.0,
        description="Clubface loft angle [degrees], in (0, 90).",
    )
    clubhead_mass_kg: float = Field(
        default=0.200,
        gt=0.0,
        description="Effective clubhead mass [kg].",
    )


def swing_flight_pipeline_contract() -> ToolContract:
    """Return the version-1 contract of the ``swing_flight_pipeline`` tile."""
    # The function lists every known provider. The desktop disables the ones that
    # cannot run here, and a run would refuse them.
    provider_ids = tuple(
        provider.provider_id
        for provider in available_swing_state_providers()
        if provider.is_available()
    )
    schema = build_strict_input_schema(
        SwingFlightPipelineContractInputs,
        defaults=SwingFlightPipelineContractInputs(),
        enums={"provider_id": provider_ids},
    )
    return ToolContract(
        schema_version=SCHEMA_VERSION,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_PIPELINE_GROUPS, _PIPELINE_FIELDS),
        results=build_result_hints(_PIPELINE_RESULTS),
    )
