"""Headless versioned tool contract for Starting-Pose Matcher (Refs #17252).

Defines ``starting_pose_matcher_contract()`` without importing PyQt6. Option
enums and defaults are sourced directly from ``core`` and ``session_schema``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.starting_pose_matcher import core, session_schema

TOOL_ID = "starting_pose_matcher"
TOOL_TITLE = "Starting-Pose Matcher"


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


_GROUPS: tuple[tuple[str, str], ...] = (
    ("sources", "Target Sources"),
    ("alignment", "Alignment & Events"),
    ("playback", "Playback"),
    ("display", "Display"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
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
    """Build strict JSON Schema with live enums from ``core`` and ``session_schema``."""
    return build_strict_input_schema(
        StartingPoseMatcherToolInputs,
        defaults=StartingPoseMatcherToolInputs(),
        enums={
            "phase": core.PHASE_KEYS,
            "event_preset": sorted(core.EVENT_LABEL_PRESETS),
            "body_skeleton_style": session_schema.BODY_SKELETON_STYLES,
        },
    )


def starting_pose_matcher_contract() -> ToolContract:
    """Return the versioned headless contract for ``starting_pose_matcher``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "StartingPoseMatcherToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "starting_pose_matcher_contract",
]
