"""Headless tool contract for the Anatomical Event Table tile (Epic #17252).

Describes the one input of the tool, an ``upstreamdrift.anatomical_event_table``
JSON export, as strict JSON Schema with UI hints and result viewers, without
importing PyQt6 or ``src.api``, so the contract can be served over HTTP and
rendered by the schema-driven React/Tauri client.

There are no display inputs: ``event_table_view`` is the one formatting rule that
the desktop and the web share. Handedness is not one either, because the export
has already resolved its lead and trail sides from it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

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

_GROUPS: tuple[tuple[str, str], ...] = (("source", "Input Export"),)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "document_path",
        "file",
        "source",
        None,
        "Path to an anatomical event-table JSON export matching schema v2.",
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

    document_path: str = Field(min_length=1)


def anatomical_event_table_contract() -> ToolContract:
    """Return the version-1 contract of the ``anatomical_event_table`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=build_strict_input_schema(AnatomicalEventTableToolInputs),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "AnatomicalEventTableToolInputs",
    "anatomical_event_table_contract",
]
