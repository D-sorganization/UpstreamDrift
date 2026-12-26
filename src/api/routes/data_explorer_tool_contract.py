"""Headless tool contract for the Data Explorer tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from typing import get_args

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
    ("filter", "Filter"),
    ("pagination", "Pagination"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("column", "text", "filter", None, "Column name to filter on."),
    ("operator", "select", "filter", None, "Comparison operator."),
    ("value", "text", "filter", None, "Filter value (string-encoded)."),
    ("limit", "number", "pagination", None, "Maximum rows to return [1, 10000]."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("filtered_rows", "application/json", "download", "Filtered Dataset Rows"),
)


def data_explorer_contract() -> ToolContract:
    """Return the version-1 contract of the ``data_explorer`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            DatasetFilterRequest,
            enums={"operator": tuple(get_args(FilterOperator))},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
