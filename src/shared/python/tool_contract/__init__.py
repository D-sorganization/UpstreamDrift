"""One versioned, Qt-free description of a tool for schema-driven tool pages."""

from __future__ import annotations

from .contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
    known_tile_ids,
    ordered_fields,
    render_tool_contract_schema,
    validate_against_manifest,
)
from .registry import ToolContractRegistry, UnknownToolContractError

__all__ = [
    "FieldHint",
    "GroupHint",
    "ResultHint",
    "ToolContract",
    "ToolContractRegistry",
    "UiHints",
    "UnknownToolContractError",
    "known_tile_ids",
    "ordered_fields",
    "render_tool_contract_schema",
    "validate_against_manifest",
]
