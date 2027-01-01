"""Headless versioned tool contract for the Spine Viewer tile (Refs #17252).

Defines ``spine_viewer_contract()`` without importing PyQt6, ``matplotlib``,
or ``src.api``.

Scope (viewer-only receipt inspection):
- The scientific status banner is always displayed by the viewer and is NOT
  configurable or hideable via contract inputs.
- Study-request parameters (``coupling_law``, ``study_id``, ``asset_id``,
  ``motion_path``) belong to the solver runner request rather than this
  receipt-viewer contract and are intentionally omitted.
- ``angle_stack`` is omitted because spine study receipts do not carry raw
  pose histories.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "spine_viewer"
TOOL_TITLE = "Spine Viewer"
LoadQuantity = Literal["compression", "tension", "ap_shear", "ml_shear"]


class SpineViewerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for viewing verified spine study receipts."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    receipt_path: str = Field(min_length=1, max_length=512)
    load_quantity: LoadQuantity = "compression"


_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Study Receipt"),
    ("display", "Display Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "receipt_path",
        "file",
        "source",
        None,
        "Hash-verified spine study receipt to show.",
    ),
    (
        "load_quantity",
        "select",
        "display",
        "N",
        "Spinal load component displayed in the heatmap.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("load_heatmap", "application/json", "report_preview", "Spinal Load Heatmap"),
    ("study_receipt", "application/json", "download", "Verified Study Receipt JSON"),
)


def spine_viewer_contract() -> ToolContract:
    """Return the versioned headless contract for the ``spine_viewer`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=build_strict_input_schema(SpineViewerToolInputs),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "LoadQuantity",
    "SpineViewerToolInputs",
    "spine_viewer_contract",
]
