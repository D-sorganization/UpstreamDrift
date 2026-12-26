"""Headless versioned tool contract for Ground Reaction Plots (Refs #17252).

Defines ``ground_reaction_plots_contract()`` without importing PyQt6 or
``src.api``. Choice enums and coverage defaults come directly from
``plate_import_form`` and ``src.shared.python.force_plates``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.force_plates.open_fp_format.declared_import import (
    COP_SKEW_CHOICES,
)
from src.shared.python.force_plates.open_fp_format.overlay_file import DEFAULT_COVERAGE
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.ground_reaction_plots.plate_import_form import (
    ALIGNMENT_KINDS,
    HANDEDNESS_CHOICES,
)

TOOL_ID = "ground_reaction_plots"
TOOL_TITLE = "Ground Reaction Plots"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class GroundReactionPlotsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for force-plate import and GRF plotting."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    plate_file: str | None = Field(default=None, min_length=1, max_length=512)
    handedness: str = "RH"
    alignment_kind: str = "manual"
    cop_skew: str = "unknown"
    min_coverage: float = Field(default=DEFAULT_COVERAGE, gt=0.0)
    cross_correlation_model: str | None = Field(
        default=None, min_length=1, max_length=128
    )


_GROUPS = (
    ("source", "Force Plate Source"),
    ("plate", "Plate Declarations"),
    ("alignment", "Clock Alignment"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    (
        "plate_file",
        "file",
        "source",
        None,
        "Optional path to a declared force-plate trial file.",
    ),
    ("handedness", "select", "plate", None, "Golfer handedness (RH or LH)."),
    (
        "cop_skew",
        "select",
        "plate",
        None,
        "Center-of-pressure channel skew assumption.",
    ),
    (
        "min_coverage",
        "number",
        "plate",
        "sigma",
        "Minimum uncertainty coverage factor (> 0).",
    ),
    (
        "alignment_kind",
        "select",
        "alignment",
        None,
        "Clock mapping method onto model time.",
    ),
    (
        "cross_correlation_model",
        "text",
        "alignment",
        None,
        "Model identifier when alignment_kind is cross_correlation.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("grf_summary", "application/json", "report_preview", "GRF & CoP Summary"),
    ("force_traces", "application/json", "kinematics_3d", "Force-Plate Vector Traces"),
    ("plate_record", "application/json", "download", "Declared Plate Record JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with live enums from ``plate_import_form``."""
    schema = GroundReactionPlotsToolInputs.model_json_schema()
    properties = schema["properties"]
    properties["alignment_kind"]["enum"] = list(ALIGNMENT_KINDS)
    properties["handedness"]["enum"] = list(HANDEDNESS_CHOICES)
    properties["cop_skew"]["enum"] = list(COP_SKEW_CHOICES)
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Ground Reaction Plots groups and fields."""
    fields: dict[str, dict[str, Any]] = {}
    group_orders: dict[str, int] = {}
    for name, control, group, unit, help_text in _FIELDS:
        order = group_orders.get(group, 0)
        group_orders[group] = order + 1
        entry: dict[str, Any] = {
            "control": control,
            "group": group,
            "order": order,
            "help": help_text,
        }
        if unit is not None:
            entry["unit"] = unit
        fields[name] = entry
    groups = [{"id": gid, "title": title} for gid, title in _GROUPS]
    return UiHints.model_validate({"groups": groups, "fields": fields})


def ground_reaction_plots_contract() -> ToolContract:
    """Return the versioned headless contract for ``ground_reaction_plots``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "GroundReactionPlotsToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "ground_reaction_plots_contract",
]
