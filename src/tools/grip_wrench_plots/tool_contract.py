"""Headless versioned tool contract for Grip Wrench Plots (Refs #17252).

Defines ``grip_wrench_plots_contract()`` without importing PyQt6 or
``src.api``. All categorical enums come directly from
``src.shared.python.loop_nullspace.sensitivity_options.option_catalogue``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.loop_nullspace.sensitivity_options import option_catalogue
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints

TOOL_ID = "grip_wrench_plots"
TOOL_TITLE = "Grip Wrench Plots"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


def _first_id(key: str) -> str:
    """Return the first canonical option id from ``option_catalogue()[key]``."""
    return str(option_catalogue()[key][0]["id"])


class GripWrenchPlotsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for grip-wrench sensitivity plotting."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    disturbance_name: str = Field(
        default="shoulder_noise", min_length=1, max_length=128
    )
    stage: str = Field(default_factory=lambda: _first_id("stages"), min_length=1)
    spectrum: str = Field(default_factory=lambda: _first_id("spectra"), min_length=1)
    persistent: bool = False
    units: str = Field(default="N*m", min_length=1, max_length=32)
    channels: str = Field(default="shoulder=0.004", min_length=1, max_length=512)
    bandwidth_hz: float | None = Field(default=None, gt=0.0)
    mechanism: str = Field(
        default_factory=lambda: _first_id("mechanisms"), min_length=1
    )
    outcome: str = Field(default_factory=lambda: _first_id("outcomes"), min_length=1)


_GROUPS = (
    ("disturbance", "Disturbance Declaration"),
    ("analysis", "Sensitivity Analysis"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("disturbance_name", "text", "disturbance", None, "Label for the disturbance."),
    ("stage", "select", "disturbance", None, "Torque/state injection stage."),
    ("spectrum", "select", "disturbance", None, "Disturbance noise spectrum."),
    (
        "persistent",
        "toggle",
        "disturbance",
        None,
        "Whether disturbance persists throughout the swing.",
    ),
    ("units", "text", "disturbance", None, "Declared units for channel variances."),
    (
        "channels",
        "text",
        "disturbance",
        None,
        "Comma-separated name=variance channel declarations.",
    ),
    (
        "bandwidth_hz",
        "number",
        "disturbance",
        "Hz",
        "Optional finite positive bandwidth cutoff.",
    ),
    ("mechanism", "select", "analysis", None, "Nullspace sensitivity mechanism id."),
    ("outcome", "select", "analysis", None, "Target swing outcome id."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "sensitivity_report",
        "application/json",
        "report_preview",
        "Sensitivity Summary",
    ),
    ("wrench_traces", "application/json", "kinematics_3d", "Grip Wrench Traces"),
    (
        "sensitivity_record",
        "application/json",
        "download",
        "Sensitivity Record JSON",
    ),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with live enums from ``option_catalogue()``."""
    cat = option_catalogue()
    schema = GripWrenchPlotsToolInputs.model_json_schema()
    properties = schema["properties"]
    for field_name, cat_key in (
        ("stage", "stages"),
        ("spectrum", "spectra"),
        ("mechanism", "mechanisms"),
        ("outcome", "outcomes"),
    ):
        ids = [str(entry["id"]) for entry in cat[cat_key]]
        properties[field_name]["enum"] = ids
        properties[field_name]["default"] = ids[0]
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Grip Wrench Plots groups and fields."""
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


def grip_wrench_plots_contract() -> ToolContract:
    """Return the versioned headless contract for ``grip_wrench_plots``."""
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
    "GripWrenchPlotsToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "grip_wrench_plots_contract",
]
