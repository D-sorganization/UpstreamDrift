"""One versioned, Qt-free description of a tool for schema-driven tool pages."""

from __future__ import annotations

from .contract import (
    ControlKind,
    FieldHint,
    GroupHint,
    ResultHint,
    ResultViewer,
    ToolContract,
    UiHints,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
    known_tile_ids,
    ordered_fields,
    render_tool_contract_schema,
    validate_against_manifest,
)
from .inputs import (
    InputError,
    InvalidToolInputsError,
    input_digest,
    validate_inputs,
)
from .registry import ToolContractRegistry, UnknownToolContractError
from .runners import (
    DuplicateToolRunnerError,
    ToolRunRecord,
    ToolRunner,
    ToolRunnerKindsError,
    ToolRunnerRegistrationError,
    ToolRunnerRegistry,
    UnknownToolRunnerError,
)

__all__ = [
    "ControlKind",
    "DuplicateToolRunnerError",
    "FieldHint",
    "GroupHint",
    "InputError",
    "InvalidToolInputsError",
    "ResultHint",
    "ResultViewer",
    "ToolContract",
    "ToolContractRegistry",
    "ToolRunRecord",
    "ToolRunner",
    "ToolRunnerKindsError",
    "ToolRunnerRegistrationError",
    "ToolRunnerRegistry",
    "UiHints",
    "UnknownToolContractError",
    "UnknownToolRunnerError",
    "build_result_hints",
    "build_strict_input_schema",
    "build_ui_hints",
    "input_digest",
    "known_tile_ids",
    "ordered_fields",
    "render_tool_contract_schema",
    "validate_against_manifest",
    "validate_inputs",
]
