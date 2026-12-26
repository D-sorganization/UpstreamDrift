"""Headless versioned tool contract for Shadow Tracker (Refs #17252).

Defines ``shadow_tracker_contract()`` without importing PyQt6, ``cv2``, or
``src.api``. Server filesystem paths (``video_path``, ``bundle_path``) are
intentionally omitted; media and session bundles are bound through the API
artifact channel instead.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.shadow_tracker.service import WorstFrameMetric
from src.shared.python.shadow_tracker.source_records import RightsStatus
from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)

TOOL_ID = "shadow_tracker"
TOOL_TITLE = "Shadow Tracker"
ControlType = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]


class ShadowTrackerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for Shadow Tracker import, review, and fit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    shot_id: str = Field(default="shot-001", min_length=1, max_length=128)
    swing_id: str = Field(default="swing-001", min_length=1, max_length=128)
    camera_id: str = Field(default="camera-001", min_length=1, max_length=128)
    subject_id: str = Field(default="subject-001", min_length=1, max_length=128)
    max_frames: int | None = Field(default=None, ge=0)
    rights_status: RightsStatus = "unknown"
    rights_note: str = Field(default="", max_length=512)
    worst_frame_metric: WorstFrameMetric = "mask_coverage"
    worst_frame_top_n: int = Field(default=10, ge=1, le=500)
    candidate_count: int = Field(default=8, ge=1, le=256)
    objective_profile: str = Field(default="default", min_length=1, max_length=64)
    budget_seconds: float = Field(default=30.0, gt=0.0, le=3600.0)


_SECTIONS: tuple[GroupHint, ...] = (
    GroupHint(id="session", title="Session & Rights"),
    GroupHint(id="review", title="Worst-Frame Review"),
    GroupHint(id="fit", title="Fit Request"),
)

# (field, control, group, unit, help)
_FIELD_SPECS: tuple[tuple[str, ControlType, str, str | None, str], ...] = (
    ("shot_id", "text", "session", None, "Logical shot identifier."),
    ("swing_id", "text", "session", None, "Logical swing identifier."),
    ("camera_id", "text", "session", None, "Camera identifier for video import."),
    ("subject_id", "text", "session", None, "Subject identifier for video import."),
    ("max_frames", "number", "session", "frames", "Optional frame decode cap."),
    ("rights_status", "select", "session", None, "Media usage rights status."),
    ("rights_note", "text", "session", None, "Optional provenance or rights note."),
    (
        "worst_frame_metric",
        "select",
        "review",
        None,
        "Metric used to rank worst frames for review navigation.",
    ),
    (
        "worst_frame_top_n",
        "number",
        "review",
        "frames",
        "Maximum number of ranked worst frames to return.",
    ),
    ("candidate_count", "number", "fit", None, "Number of fit candidates to evaluate."),
    ("objective_profile", "text", "fit", None, "Named optimization objective profile."),
    ("budget_seconds", "number", "fit", "s", "Wall-clock optimization budget."),
)

_OUTPUTS: tuple[ResultHint, ...] = (
    ResultHint(
        kind="session_bundle",
        media_type="application/json",
        viewer="download",
        title="Shadow Tracker Session Bundle",
    ),
    ResultHint(
        kind="worst_frame_report",
        media_type="application/json",
        viewer="report_preview",
        title="Worst-Frame Review Report",
    ),
    ResultHint(
        kind="fit_trajectory",
        media_type="application/json",
        viewer="kinematics_3d",
        title="Fitted Articulated Trajectory",
    ),
)


def _hints_model() -> UiHints:
    """Assemble typed UI hints for Shadow Tracker sections and fields."""
    counters: defaultdict[str, int] = defaultdict(int)
    mapping: dict[str, FieldHint] = {}
    for field_id, control_kind, section, unit, description in _FIELD_SPECS:
        slot = counters[section]
        counters[section] = slot + 1
        mapping[field_id] = FieldHint(
            control=control_kind, group=section, order=slot, unit=unit, help=description
        )
    return UiHints(groups=_SECTIONS, fields=mapping)


def shadow_tracker_contract() -> ToolContract:
    """Return the versioned headless contract for the ``shadow_tracker`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=ShadowTrackerToolInputs.model_json_schema(),
        ui_hints=_hints_model(),
        results=_OUTPUTS,
    )


__all__ = [
    "ShadowTrackerToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "shadow_tracker_contract",
]
