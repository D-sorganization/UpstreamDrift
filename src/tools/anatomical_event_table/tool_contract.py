"""Headless tool contract for the Anatomical Event Table tile (Epic #17252).

Describes the inputs for loading and filtering an ``upstreamdrift.anatomical_event_table``
JSON export as strict JSON Schema with UI hints and result viewers, without
importing PyQt6 or ``src.api``, so the contract can be served over HTTP and
rendered by the schema-driven React/Tauri client.

``handedness`` defaults to ``None`` so the loaded export's recorded handedness
is preserved rather than silently overridden.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.anatomical_angles.event_table import TABLE_EVENTS, UNITS
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "anatomical_event_table"
TOOL_TITLE = "Anatomical Event Table"

Handedness = Literal["right", "left"]
AngleUnit = Literal["deg", "rad"]
PhaseFilter = Literal["all", "address", "pelvis_reversal", "top", "impact", "finish"]

DEFAULT_ANGLE_UNIT: AngleUnit = "deg"
DEFAULT_PHASE_FILTER: PhaseFilter = "all"
PHASE_FILTER_OPTIONS: tuple[str, ...] = ("all", *TABLE_EVENTS)

_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Input Export"),
    ("filter", "Event Filtering"),
    ("display", "Display"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "document_path",
        "file",
        "source",
        None,
        "Path to an anatomical event-table JSON export matching schema v2.",
    ),
    (
        "handedness",
        "select",
        "filter",
        None,
        "Optional handedness override; null preserves the loaded document value.",
    ),
    (
        "phase_filter",
        "select",
        "filter",
        None,
        "Restrict table rows to a single swing event or show all events.",
    ),
    (
        "include_unverified",
        "toggle",
        "filter",
        None,
        "Keep rows whose angle value is null alongside their invalid_reason.",
    ),
    (
        "angle_units",
        "select",
        "display",
        None,
        "Display unit for anatomical angle values ('deg' or 'rad').",
    ),
    (
        "decimal_places",
        "number",
        "display",
        None,
        "Number of decimal places for formatted angle values (0 to 6).",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "event_table_preview",
        "application/json",
        "report_preview",
        "Anatomical Event Table",
    ),
    (
        "event_table_json",
        "application/json",
        "download",
        "Anatomical Event Table JSON",
    ),
    (
        "event_table_csv",
        "text/csv",
        "download",
        "Anatomical Event Table CSV",
    ),
)


class AnatomicalEventTableToolInputs(BaseModel):
    """Flat, validated inputs for the headless ``anatomical_event_table`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    document_path: str = ""
    handedness: Handedness | None = None
    phase_filter: PhaseFilter = DEFAULT_PHASE_FILTER
    include_unverified: bool = True
    angle_units: AngleUnit = DEFAULT_ANGLE_UNIT
    decimal_places: int = Field(default=1, ge=0, le=6)


def _input_schema() -> dict[str, Any]:
    """Return strict JSON Schema for ``AnatomicalEventTableToolInputs`` with defaults."""
    expected_phases = (
        "all",
        "address",
        "pelvis_reversal",
        "top",
        "impact",
        "finish",
    )
    if expected_phases != PHASE_FILTER_OPTIONS:
        raise ValueError(f"event_table.TABLE_EVENTS drifted: {TABLE_EVENTS!r}")
    if UNITS.get("angle") != DEFAULT_ANGLE_UNIT:
        raise ValueError(f"event_table.UNITS['angle'] drifted: {UNITS!r}")
    return build_strict_input_schema(
        AnatomicalEventTableToolInputs,
        defaults=AnatomicalEventTableToolInputs(),
        enums={"phase_filter": PHASE_FILTER_OPTIONS},
    )


def anatomical_event_table_contract() -> ToolContract:
    """Return the version-1 contract of the ``anatomical_event_table`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "DEFAULT_ANGLE_UNIT",
    "DEFAULT_PHASE_FILTER",
    "PHASE_FILTER_OPTIONS",
    "TOOL_ID",
    "TOOL_TITLE",
    "AnatomicalEventTableToolInputs",
    "AngleUnit",
    "Handedness",
    "PhaseFilter",
    "anatomical_event_table_contract",
]
