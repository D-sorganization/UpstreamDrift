"""Headless tool contract for the Golf Simulation Suite tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
Omits ``model_path`` so no raw server filesystem path is exposed to clients.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.models.requests import (
    MAX_SIMULATION_DURATION,
    MAX_TIMESTEP,
    MIN_TIMESTEP,
    VALID_ENGINE_TYPES,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "golf_simulation_suite"
TITLE = "Golf Simulation Suite"

_GROUPS: tuple[tuple[str, str], ...] = (("simulation", "Simulation"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("engine_type", "select", "simulation", None, "Physics engine backend."),
    (
        "duration",
        "number",
        "simulation",
        "s",
        "Simulation duration in (0, 300] seconds.",
    ),
    (
        "timestep",
        "number",
        "simulation",
        "s",
        "Optional integration timestep in [1e-6, 0.1] seconds.",
    ),
    (
        "allow_remainder_step",
        "toggle",
        "simulation",
        None,
        "Permit a variable remainder step for non-divisible durations.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "simulation_result",
        "application/json",
        "download",
        "Simulation Trajectory Result",
    ),
)


class GolfSimulationContractInputs(BaseModel):
    """Input model mirroring ``SimulationRequest`` without ``model_path``."""

    engine_type: str = Field(..., description="Physics engine identifier.")
    duration: float = Field(
        default=1.0,
        gt=0.0,
        le=MAX_SIMULATION_DURATION,
        description="Simulation duration in seconds.",
    )
    timestep: float | None = Field(
        default=None,
        ge=MIN_TIMESTEP,
        le=MAX_TIMESTEP,
        description="Optional simulation timestep in seconds.",
    )
    allow_remainder_step: bool = Field(
        default=True,
        description="Permit a variable remainder step for non-divisible durations.",
    )


def golf_simulation_suite_contract() -> ToolContract:
    """Return the version-1 contract of the ``golf_simulation_suite`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            GolfSimulationContractInputs,
            enums={"engine_type": tuple(sorted(VALID_ENGINE_TYPES))},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
