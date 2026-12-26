"""Headless versioned tool contract for Grip Wrench Plots (Refs #17252).

Defines ``grip_wrench_plots_contract()`` without importing PyQt6 or
``src.api``.

Contract scope:
- ``H-NOISE-SIGNAL-DEPENDENT`` is intentionally omitted because this flat
  contract does not expose ``signal_gain`` / ``signal_bounds``.
- ``pink`` spectrum is intentionally omitted because this contract does not
  expose ``band_hz`` (two-element bandpass tuple).
- Bandwidth rule: ``ornstein_uhlenbeck`` (when ``persistent=False``) requires
  ``bandwidth_hz > 0``; ``white`` and ``persistent=True`` require
  ``bandwidth_hz is None``.
- Desktop engine and ``strategy_set`` selectors are omitted here; defaults
  delegate to the full backend strategy catalogue.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.shared.python.loop_nullspace.sensitivity_options import option_catalogue
from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)
from src.tools.grip_wrench_plots.variability_request import parse_channels

TOOL_ID = "grip_wrench_plots"
TOOL_TITLE = "Grip Wrench Plots"
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]

_EXCLUDED_MECHANISMS = frozenset({"H-NOISE-SIGNAL-DEPENDENT"})
_EXCLUDED_SPECTRA = frozenset({"pink"})
_DEFAULT_MECHANISM = "H-GEOMETRIC-PRELOAD"


def _allowed_ids(key: str, *, exclude: frozenset[str] = frozenset()) -> list[str]:
    """Return catalogue ids for *key*, excluding unsupported entries."""
    return [
        str(entry["id"])
        for entry in option_catalogue()[key]
        if str(entry["id"]) not in exclude
    ]


class GripWrenchPlotsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for grip-wrench sensitivity plotting."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    disturbance_name: str = Field(
        default="shoulder_noise", min_length=1, max_length=128
    )
    stage: str = Field(default_factory=lambda: _allowed_ids("stages")[0], min_length=1)
    spectrum: str = Field(default="white", min_length=1)
    persistent: bool = False
    units: str = Field(default="N*m", min_length=1, max_length=32)
    channels: str = Field(default="shoulder=0.004", min_length=1, max_length=512)
    bandwidth_hz: float | None = Field(default=None, gt=0.0)
    mechanism: str = Field(default=_DEFAULT_MECHANISM, min_length=1)
    outcome: str = Field(
        default_factory=lambda: _allowed_ids("outcomes")[0], min_length=1
    )

    @field_validator("channels")
    @classmethod
    def _validate_channels(cls, value: str) -> str:
        """Delegate channel syntax and finiteness checks to ``parse_channels``."""
        parse_channels(value)
        return value

    @model_validator(mode="after")
    def _validate_bandwidth_rule(self) -> GripWrenchPlotsToolInputs:
        """Mirror ``DisturbanceSpec`` bandwidth rules for white/OU/persistent."""
        if self.persistent:
            if self.bandwidth_hz is not None:
                raise ValueError("persistent disturbances must omit bandwidth_hz")
            return self
        if self.spectrum == "ornstein_uhlenbeck" and self.bandwidth_hz is None:
            raise ValueError("ornstein_uhlenbeck spectrum requires bandwidth_hz > 0")
        if self.spectrum == "white" and self.bandwidth_hz is not None:
            raise ValueError("white spectrum must not specify bandwidth_hz")
        return self


_GROUPS: tuple[tuple[str, str], ...] = (
    ("disturbance", "Disturbance Declaration"),
    ("analysis", "Sensitivity Analysis"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
    ("disturbance_name", "text", "disturbance", None, "Label for the disturbance."),
    ("stage", "select", "disturbance", None, "Torque/state injection stage."),
    (
        "spectrum",
        "select",
        "disturbance",
        None,
        "Disturbance noise spectrum (white or ornstein_uhlenbeck).",
    ),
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
        "Required (> 0) for ornstein_uhlenbeck; omitted for white or persistent.",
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
    """Build strict JSON Schema with runnable enums from ``option_catalogue()``."""
    schema = GripWrenchPlotsToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    enum_map = (
        ("stage", _allowed_ids("stages")),
        ("spectrum", _allowed_ids("spectra", exclude=_EXCLUDED_SPECTRA)),
        ("mechanism", _allowed_ids("mechanisms", exclude=_EXCLUDED_MECHANISMS)),
        ("outcome", _allowed_ids("outcomes")),
    )
    for field_name, ids in enum_map:
        properties[field_name]["enum"] = ids
        properties[field_name]["default"] = (
            _DEFAULT_MECHANISM if field_name == "mechanism" else ids[0]
        )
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


def grip_wrench_plots_contract() -> ToolContract:
    """Return the versioned headless contract for ``grip_wrench_plots``."""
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
    "GripWrenchPlotsToolInputs",
    "ResultViewer",
    "grip_wrench_plots_contract",
]
