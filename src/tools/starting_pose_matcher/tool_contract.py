"""Headless tool contract for the Motion-Match Preview tile (Refs #17252).

The tile is ``motion_target_preview``; ``starting_pose_matcher``, this
package's name, is only its deprecated alias. The tool draws what it loads, so
at least one capture file is required. Choices, defaults and limits come from
``core``, ``session_schema`` and the loaders. Nothing here imports PyQt6.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.motion_matching.load_club_target import ALLOWED_SHEETS
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.starting_pose_matcher import core, session_schema

TOOL_ID = "motion_target_preview"
TOOL_TITLE = "Motion-Match Preview"

_ALIGN = session_schema.AlignOptionsBlock()
_PLAYBACK = session_schema.PlaybackState()


class MotionTargetPreviewToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for the motion-target preview tool."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    club_file: str | None = Field(default=None, pattern=r"\S", max_length=512)
    club_sheet: str | None = None
    include_ball: bool = False
    body_file: str | None = Field(default=None, pattern=r"\S", max_length=512)
    time_alignment: Literal["impact", "address"] = session_schema.DEFAULT_TIME_ALIGNMENT
    # Limits of the desktop spin boxes.
    sample_rate_hz: float = Field(default=_ALIGN.sample_rate_hz, ge=50, le=10000)
    simulation_time_s: float = Field(default=_ALIGN.simulation_time_s, ge=0.05, le=5)
    phase: str = core.DEFAULT_PHASE
    manual_start: int | None = Field(default=None, ge=0)
    manual_end: int | None = Field(default=None, ge=0)
    event_preset: str = core.DEFAULT_EVENT_PRESET
    playback_speed: float = _PLAYBACK.speed
    trail_frames: int = Field(default=_PLAYBACK.trail_frames, ge=0, le=600)
    loop: bool = _PLAYBACK.loop
    body_skeleton_style: str = session_schema.DEFAULT_BODY_SKELETON_STYLE


_GROUPS: tuple[tuple[str, str], ...] = (
    ("sources", "Target Sources"),
    ("alignment", "Alignment & Events"),
    ("playback", "Playback"),
    ("display", "Display"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("club_file", "file", "sources", None, "Club capture (xlsx, xlsm, mat or c3d)."),
    ("club_sheet", "select", "sources", None, "Workbook sheet of an Excel club file."),
    ("include_ball", "toggle", "sources", None, "Add the ball at club impact."),
    ("body_file", "file", "sources", None, "Body-marker capture (c3d)."),
    ("time_alignment", "select", "alignment", None, "Event the clocks line up on."),
    ("sample_rate_hz", "number", "alignment", "Hz", "Rate of the shared time grid."),
    ("simulation_time_s", "number", "alignment", "s", "Length of the time grid."),
    ("phase", "select", "alignment", None, "Swing phase window to show."),
    ("manual_start", "number", "alignment", "frames", "First frame, manual phase."),
    ("manual_end", "number", "alignment", "frames", "Last frame, manual phase."),
    ("event_preset", "select", "alignment", None, "Named swing event label preset."),
    ("playback_speed", "select", "playback", "x", "Playback speed multiplier."),
    ("trail_frames", "number", "playback", "frames", "Trailing frames to draw."),
    ("loop", "toggle", "playback", None, "Loop animated marker playback."),
    ("body_skeleton_style", "select", "display", None, "Body skeleton style."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("target_preview_3d", "application/json", "kinematics_3d", "3-D Target Preview"),
    ("alignment_summary", "application/json", "report_preview", "Alignment Summary"),
    ("session_json", "application/json", "download", "Preview Session JSON"),
)


def _when(condition: dict[str, Any], *needed: str) -> dict[str, Any]:
    """Require the ``needed`` inputs whenever ``condition`` holds."""
    return {"if": condition, "then": {"required": list(needed)}}


def _is(field: str, rule: dict[str, Any]) -> dict[str, Any]:
    """Return the condition that ``field`` is given and satisfies ``rule``."""
    return {"properties": {field: rule}, "required": [field]}


def _with_file_rules(schema: dict[str, Any]) -> dict[str, Any]:
    """Add the rules the loaders apply to the files."""
    properties = schema["properties"]
    # An optional input is left out, never sent as null.
    for name, prop in properties.items():
        if "anyOf" in prop:
            properties[name] = {"title": prop["title"], **prop["anyOf"][0]}
    properties["club_sheet"]["enum"] = sorted(ALLOWED_SHEETS)
    properties["playback_speed"]["enum"] = list(session_schema.ALLOWED_SPEEDS)
    excel = {"pattern": r"\.[xX][lL][sS][xXmM]?$"}
    schema["allOf"] = [
        # Without a body file there is nothing to draw but the club.
        _when({"not": {"required": ["body_file"]}}, "club_file"),
        _when(_is("include_ball", {"const": True}), "club_file"),
        _when(_is("club_file", excel), "club_sheet"),
        _when(_is("phase", {"const": "manual"}), "manual_start", "manual_end"),
    ]
    return schema


def motion_target_preview_contract() -> ToolContract:
    """Return the version-1 contract of the ``motion_target_preview`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_with_file_rules(
            build_strict_input_schema(
                MotionTargetPreviewToolInputs,
                defaults=MotionTargetPreviewToolInputs(),
                enums={
                    "phase": core.PHASE_KEYS,
                    "event_preset": sorted(core.EVENT_LABEL_PRESETS),
                    "body_skeleton_style": session_schema.BODY_SKELETON_STYLES,
                },
            )
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "MotionTargetPreviewToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "motion_target_preview_contract",
]
