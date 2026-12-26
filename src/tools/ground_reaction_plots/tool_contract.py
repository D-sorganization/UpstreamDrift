"""Headless versioned tool contract for Ground Reaction Plots (Refs #17252).

Defines ``ground_reaction_plots_contract()`` without importing PyQt6 or
``src.api``. Choice enums and coverage defaults come directly from
``plate_import_form`` and ``src.shared.python.force_plates``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.force_plates.open_fp_format.declared_import import (
    COP_SKEW_CHOICES,
)
from src.shared.python.force_plates.open_fp_format.overlay_file import DEFAULT_COVERAGE
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.ground_reaction_plots.plate_import_form import (
    ALIGNMENT_KINDS,
    HANDEDNESS_CHOICES,
)

TOOL_ID = "ground_reaction_plots"
TOOL_TITLE = "Ground Reaction Plots"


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


_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Force Plate Source"),
    ("plate", "Plate Declarations"),
    ("alignment", "Clock Alignment"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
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
    """Build strict JSON Schema with live enums from ``plate_import_form``."""
    return build_strict_input_schema(
        GroundReactionPlotsToolInputs,
        defaults=GroundReactionPlotsToolInputs(),
        enums={
            "alignment_kind": ALIGNMENT_KINDS,
            "handedness": HANDEDNESS_CHOICES,
            "cop_skew": COP_SKEW_CHOICES,
        },
    )


def ground_reaction_plots_contract() -> ToolContract:
    """Return the versioned headless contract for ``ground_reaction_plots``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "GroundReactionPlotsToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "ground_reaction_plots_contract",
]
