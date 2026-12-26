"""Headless versioned tool contract for Starting-Pose Matcher (Refs #17252).

Defines ``starting_pose_matcher_contract()`` without importing PyQt6. Option
enums and defaults are sourced directly from ``core`` and ``session_schema``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.starting_pose_matcher import core, session_schema

TOOL_ID = "starting_pose_matcher"
TOOL_TITLE = "Starting-Pose Matcher"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class StartingPoseMatcherToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for the starting-pose matcher tool."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    use_body_target: bool = True
    use_club_target: bool = True
    use_ball_target: bool = False
    phase: str = core.DEFAULT_PHASE
    event_preset: str = core.DEFAULT_EVENT_PRESET
    body_skeleton_style: str = session_schema.DEFAULT_BODY_SKELETON_STYLE
    playback_speed: float = Field(default=1.0, gt=0.0)
    trail_frames: int = Field(
        default=session_schema.DEFAULT_TRAIL_FRAMES, ge=0, strict=True
    )
    loop: bool = True


_GROUPS = (
    ("sources", "Target Sources"),
    ("alignment", "Alignment & Events"),
    ("playback", "Playback"),
    ("display", "Display"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("use_body_target", "toggle", "sources", None, "Include body marker target."),
    ("use_club_target", "toggle", "sources", None, "Include club marker target."),
    ("use_ball_target", "toggle", "sources", None, "Include ball target reference."),
    ("phase", "select", "alignment", None, "Swing phase window to align."),
    ("event_preset", "select", "alignment", None, "Named swing event label preset."),
    ("playback_speed", "number", "playback", "x", "Playback speed multiplier (> 0)."),
    (
        "trail_frames",
        "number",
        "playback",
        "frames",
        "Number of trailing frames drawn in preview.",
    ),
    ("loop", "toggle", "playback", None, "Loop animated marker playback."),
    (
        "body_skeleton_style",
        "select",
        "display",
        None,
        "Body skeleton rendering style.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "pose_preview_3d",
        "application/json",
        "kinematics_3d",
        "3-D Aligned Pose Preview",
    ),
    ("alignment_summary", "application/json", "report_preview", "Alignment Summary"),
    ("session_json", "application/json", "download", "Matcher Session JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with live enums from ``core`` and ``session_schema``."""
    schema = StartingPoseMatcherToolInputs.model_json_schema()
    properties = schema["properties"]
    properties["phase"]["enum"] = list(core.PHASE_KEYS)
    properties["event_preset"]["enum"] = sorted(core.EVENT_LABEL_PRESETS)
    properties["body_skeleton_style"]["enum"] = list(
        session_schema.BODY_SKELETON_STYLES
    )
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Starting-Pose Matcher groups and fields."""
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


def starting_pose_matcher_contract() -> ToolContract:
    """Return the versioned headless contract for ``starting_pose_matcher``."""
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
    "StartingPoseMatcherToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "starting_pose_matcher_contract",
]
