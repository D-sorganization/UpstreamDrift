"""Headless tool contract for the Data Explorer tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from typing import get_args

from pydantic import Field

from src.api.routes.data_explorer import DatasetFilterRequest, FilterOperator
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "data_explorer"
TITLE = "Data Explorer (Import & Visualize)"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("dataset", "Dataset"),
    ("filter", "Filter"),
    ("pagination", "Pagination"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("dataset", "text", "dataset", None, "File name of an imported or saved dataset."),
    ("column", "text", "filter", None, "Column name to filter on."),
    (
        "operator",
        "select",
        "filter",
        None,
        "eq and ne compare text exactly (45 is not 45.0); gt to lte compare numbers.",
    ),
    ("value", "text", "filter", None, "Value to compare with."),
    ("limit", "number", "pagination", None, "Maximum rows to return [1, 10000]."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("filtered_rows", "application/json", "download", "Filtered Dataset Rows"),
)


class DataExplorerContractInputs(DatasetFilterRequest):
    """``DatasetFilterRequest`` plus the dataset its route takes in the URL."""

    dataset: str = Field(
        ...,
        min_length=1,
        pattern=r"\S",
        description="Dataset file name.",
    )


def data_explorer_contract() -> ToolContract:
    """Return the version-1 contract of the ``data_explorer`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            DataExplorerContractInputs,
            enums={"operator": tuple(get_args(FilterOperator))},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
