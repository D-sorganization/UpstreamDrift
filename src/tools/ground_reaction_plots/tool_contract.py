"""Headless tool contract for the Ground Reaction Plots tile (Refs #17252).

The tool plots a model ground-reaction file and can overlay one plate trial.
The trial's declarations are the rows of ``plate_import_form.FORM_FIELDS``:
names, choices, initial values and which rows are required all come from there,
so inputs this contract accepts are ones ``context_from_form`` can read.
Nothing here imports PyQt6 or ``src.api``.
"""

from __future__ import annotations

from typing import Any

from src.shared.python.impact_parameters.target_frame import UD_DEFAULT_TARGET_DIR
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_ui_hints,
)
from src.tools.ground_reaction_plots.plate_import_form import FORM_FIELDS, FormField

TOOL_ID = "ground_reaction_plots"
TOOL_TITLE = "Ground Reaction Plots"

_TEXT = {"type": "string", "pattern": r"\S", "maxLength": 512}
_REAL = {"type": "number"}
_NON_NEGATIVE = {"type": "number", "minimum": 0}
_POSITIVE = {"type": "number", "exclusiveMinimum": 0}
_VECTOR = {"type": "array", "items": _REAL, "minItems": 3, "maxItems": 3}

# The two files the desktop buttons open; a plate trial needs a model to sit on.
_FILES: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "ground_reaction_file",
        "file",
        "Source",
        None,
        "Model ground reaction saved as JSON.",
    ),
    ("plate_file", "file", "Source", None, "Plate trial to overlay (optional)."),
)
# (control, unit, value rule) of every form row that is not a choice.
_ROWS: dict[str, tuple[ControlKind, str | None, dict[str, Any]]] = {
    "device": ("text", None, _TEXT),
    "uncertainty_source": ("text", None, _TEXT),
    "force_floor_n": ("number", "N", _POSITIVE),
    "force_fraction": ("number", None, _NON_NEGATIVE),
    "cop_m": ("number", "m", _POSITIVE),
    "sensing_depth_m": ("number", "m", _NON_NEGATIVE),
    "sensing_depth_sigma_m": ("number", "m", _NON_NEGATIVE),
    "capacity_n": ("number", "N", _POSITIVE),
    "skew_s": ("number", "s", _NON_NEGATIVE),
    "origin_m": ("vector3", "m", _VECTOR),
    "target_dir": (
        "vector3",
        None,
        {**_VECTOR, "default": list(UD_DEFAULT_TARGET_DIR)},
    ),
    "offset_s": ("number", "s", _REAL),
    "sigma_offset_s": ("number", "s", _NON_NEGATIVE),
    "derived_from_model": ("text", None, _TEXT),
    "alignment_note": ("text", None, _TEXT),
}
_GROUPS = (
    ("Source", "Source Files"),
    ("Plate", "Plate Declarations"),
    ("Stance", "Stance Placement"),
    ("Clock", "Clock Alignment"),
)
# No shared viewer draws force vectors yet, so the traces are a download.
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("grf_summary", "application/json", "report_preview", "GRF & CoP Summary"),
    ("force_traces", "application/json", "download", "Ground Reaction Series JSON"),
    ("plate_record", "application/json", "download", "Declared Plate Record JSON"),
)


def _row(field: FormField) -> tuple[ControlKind, str | None, dict[str, Any]]:
    """Return the control, unit and value rule of one form row."""
    if field.choices:
        rule = {"type": "string", "enum": [*field.choices], "default": field.initial}
        return "select", None, rule
    return _ROWS[field.key]


def _input_schema() -> dict[str, Any]:
    """Build the strict schema, with the form's own rules for a plate trial."""
    rules = {name: _TEXT for name, *_ in _FILES}
    rules |= {field.key: _row(field)[2] for field in FORM_FIELDS}
    declared = [f.key for f in FORM_FIELDS if f.required and not f.initial]
    fitted = {"properties": {"alignment_kind": {"const": "cross_correlation"}}}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            name: {"title": name.replace("_", " ").title(), **rule}
            for name, rule in rules.items()
        },
        "required": ["ground_reaction_file"],
        "allOf": [
            {"if": {"required": ["plate_file"]}, "then": {"required": declared}},
            {
                "if": fitted,
                "then": {"required": ["derived_from_model"]},
                "else": {"properties": {"derived_from_model": {"const": None}}},
            },
        ],
    }


def ground_reaction_plots_contract() -> ToolContract:
    """Return the version-1 contract of the ``ground_reaction_plots`` tile."""
    rows = ((field, *_row(field)[:2]) for field in FORM_FIELDS)
    declared = tuple((f.key, ctrl, f.section, unit, f.label) for f, ctrl, unit in rows)
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, (*_FILES, *declared)),
        results=build_result_hints(_RESULTS),
    )


__all__ = ["TOOL_ID", "TOOL_TITLE", "ground_reaction_plots_contract"]
