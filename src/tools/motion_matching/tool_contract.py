"""Headless versioned tool contract for the Motion Matching Pipeline (Refs #17252).

Defines ``motion_matching_contract()`` without importing PyQt6. Option enums
are injected dynamically from :mod:`src.tools.motion_matching.pipeline`, so the
contract stays in lockstep with ``MatchRequest``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.motion_matching import pipeline

TOOL_ID = "motion_matching"
TOOL_TITLE = "Motion Matching Pipeline"

NeuralMode = Literal["classical", "preview", "verified"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class MotionMatchingToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs matching ``pipeline.MatchRequest``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    capture: str = "driver"
    club: str = "driver"
    backend: str = "mujoco"
    ik_backend: str = "lm"
    tracking: str = "kkt"
    step_mode: str = "physical"
    solver: str = "quadprog"
    stature_m: float = Field(default=1.71, gt=0.0)
    mass_kg: float = Field(default=78.0, gt=0.0)
    trunk_scale: float = Field(default=1.15, gt=0.0)
    arm_scale: float = Field(default=1.10, gt=0.0)
    shoulder_scale: float = Field(default=1.0, gt=0.0)
    free_wrists: bool = False
    bound_wrists: bool = False
    fit_closure: bool = False
    zmp_filter: bool = False
    shooting_fit: int = Field(default=0, ge=0, strict=True)
    shooting_gain: float = Field(default=0.7, ge=0.0, le=1.0)
    cutoff_hz: float | None = Field(default=None, gt=0.0, lt=180.0)
    neural_mode: NeuralMode = "classical"
    allow_fallback: bool = True
    output_name: str | None = Field(default=None, min_length=1, max_length=128)


_GROUPS = (
    ("run", "Capture & Engine"),
    ("subject", "Subject Anthropometry"),
    ("constraints", "Constraints & Filtering"),
    ("neural", "Neural Mode"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("capture", "select", "run", None, "Capture dataset to match."),
    ("club", "select", "run", None, "Club model for the matching run."),
    ("backend", "select", "run", None, "Physics engine backend."),
    ("ik_backend", "select", "run", None, "Inverse kinematics solver backend."),
    ("tracking", "select", "run", None, "Dynamic tracking backend."),
    ("step_mode", "select", "run", None, "Integration stepping mode."),
    ("solver", "select", "run", None, "QP solver backend."),
    ("output_name", "text", "run", None, "Optional custom output directory name."),
    ("stature_m", "number", "subject", "m", "Subject standing stature."),
    ("mass_kg", "number", "subject", "kg", "Subject body mass."),
    ("trunk_scale", "number", "subject", None, "Trunk segment scale factor."),
    ("arm_scale", "number", "subject", None, "Arm segment scale factor."),
    ("shoulder_scale", "number", "subject", None, "Shoulder width scale factor."),
    ("free_wrists", "toggle", "constraints", None, "Leave wrist joints unconstrained."),
    ("bound_wrists", "toggle", "constraints", None, "Bind wrist joint limits."),
    ("fit_closure", "toggle", "constraints", None, "Enable loop-closure fitting."),
    ("zmp_filter", "toggle", "constraints", None, "Apply ZMP feasibility filter."),
    ("shooting_fit", "number", "constraints", None, "Shooting-fit iteration count."),
    ("shooting_gain", "slider", "constraints", None, "Shooting-fit correction gain."),
    (
        "cutoff_hz",
        "number",
        "constraints",
        "Hz",
        "Optional low-pass filter cutoff below Nyquist (180 Hz).",
    ),
    ("neural_mode", "select", "neural", None, "Classical or neural execution mode."),
    (
        "allow_fallback",
        "toggle",
        "neural",
        None,
        "Permit fallback to classical solver when neural mode is unavailable.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("receipt", "application/json", "report_preview", "Matching Acceptance Receipt"),
    ("kinematics_3d", "application/json", "kinematics_3d", "Matched 3-D Kinematics"),
    ("model_document", "application/json", "download", "Anthropometric Model Spec"),
)


def _input_schema() -> dict[str, Any]:
    """Build the JSON Schema with live option enums from ``pipeline``."""
    schema = MotionMatchingToolInputs.model_json_schema()
    properties = schema["properties"]
    enums = {
        "capture": pipeline.CAPTURES,
        "club": pipeline.CLUBS,
        "backend": pipeline.BACKENDS,
        "ik_backend": pipeline.IK_BACKENDS,
        "tracking": pipeline.TRACKING_BACKENDS,
        "step_mode": pipeline.STEP_MODES,
        "solver": pipeline.SOLVERS,
    }
    for name, values in enums.items():
        properties[name]["enum"] = list(values)
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Motion Matching input groups and fields."""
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


def motion_matching_contract() -> ToolContract:
    """Return the versioned headless contract for the ``motion_matching`` tile."""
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
    "MotionMatchingToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "motion_matching_contract",
]
