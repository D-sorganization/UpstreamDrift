"""Headless versioned tool contract for the Spine Viewer tile (Refs #17252).

Defines ``spine_viewer_contract()`` without importing PyQt6, ``matplotlib``,
or ``src.api``. Coupling laws come directly from
``src.shared.python.spine.coupling_data.available_laws``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.spine.coupling_data import available_laws
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints

TOOL_ID = "spine_viewer"
TOOL_TITLE = "Spine Viewer"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
LoadQuantity = Literal["compression", "tension", "ap_shear", "ml_shear"]
ScientificStatusFilter = Literal["all", "qualified", "unqualified"]

_LOAD_QUANTITIES: tuple[LoadQuantity, ...] = (
    "compression",
    "tension",
    "ap_shear",
    "ml_shear",
)


class SpineViewerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for viewing verified spine study receipts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    receipt_path: str | None = Field(default=None, min_length=1, max_length=512)
    load_quantity: LoadQuantity = "compression"
    coupling_law: str = Field(
        default_factory=lambda: sorted(available_laws())[0], min_length=1
    )
    scientific_status_filter: ScientificStatusFilter = "all"
    show_unqualified_banner: bool = True


_GROUPS = (
    ("source", "Study Receipt"),
    ("display", "Display Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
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
    (
        "coupling_law",
        "select",
        "display",
        None,
        "Regional coupling distribution law used for display.",
    ),
    (
        "scientific_status_filter",
        "select",
        "display",
        None,
        "Filter views by receipt scientific qualification status.",
    ),
    (
        "show_unqualified_banner",
        "toggle",
        "display",
        None,
        "Display an explicit banner when a receipt is unqualified.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("load_heatmap", "application/json", "report_preview", "Spinal Load Heatmap"),
    ("angle_stack", "application/json", "kinematics_3d", "Segmental Angle Stack"),
    ("study_receipt", "application/json", "download", "Verified Study Receipt JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with live coupling-law and load-quantity enums."""
    laws = sorted(available_laws())
    schema = SpineViewerToolInputs.model_json_schema()
    properties = schema["properties"]
    properties["load_quantity"]["enum"] = list(_LOAD_QUANTITIES)
    properties["coupling_law"]["enum"] = laws
    properties["coupling_law"]["default"] = laws[0]
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Spine Viewer input groups and fields."""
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


def spine_viewer_contract() -> ToolContract:
    """Return the versioned headless contract for the ``spine_viewer`` tile."""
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
    "SpineViewerToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "spine_viewer_contract",
]
