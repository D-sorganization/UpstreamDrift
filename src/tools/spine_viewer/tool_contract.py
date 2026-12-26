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

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)

TOOL_ID = "spine_viewer"
TOOL_TITLE = "Spine Viewer"
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
LoadQuantity = Literal["compression", "tension", "ap_shear", "ml_shear"]

_LOAD_QUANTITIES: tuple[LoadQuantity, ...] = (
    "compression",
    "tension",
    "ap_shear",
    "ml_shear",
)


class SpineViewerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for viewing verified spine study receipts."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    receipt_path: str | None = Field(default=None, min_length=1, max_length=512)
    load_quantity: LoadQuantity = "compression"


_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Study Receipt"),
    ("display", "Display Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
    (
        "receipt_path",
        "file",
        "source",
        None,
        "Optional path to a hash-verified spine study receipt.",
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


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with explicit load-quantity enum order."""
    schema = SpineViewerToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    properties["load_quantity"]["enum"] = list(_LOAD_QUANTITIES)
    return schema


def _build_hints() -> UiHints:
    """Build typed ``UiHints`` with per-group page ordering."""
    grouped = {gid: [f for f in _FIELDS if f[2] == gid] for gid, _ in _GROUPS}
    hints = {
        name: FieldHint(control=ctrl, group=grp, order=idx, unit=unit, help=text)
        for gid, items in grouped.items()
        for idx, (name, ctrl, grp, unit, text) in enumerate(items)
    }
    return UiHints(
        groups=tuple(GroupHint(id=gid, title=title) for gid, title in _GROUPS),
        fields=hints,
    )


def spine_viewer_contract() -> ToolContract:
    """Return the versioned headless contract for the ``spine_viewer`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_build_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "ControlName",
    "LoadQuantity",
    "ResultViewer",
    "SpineViewerToolInputs",
    "spine_viewer_contract",
]
