"""Headless tool contract for the Motion Capture tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from src.api.routes.motion_capture import CaptureSessionRequest
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "motion_capture"
TITLE = "Motion Capture"
_SOURCE_TYPES = ("c3d", "openpose", "mediapipe")

_GROUPS: tuple[tuple[str, str], ...] = (("session", "Capture Session"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("source_type", "select", "session", None, "Motion capture source backend."),
    ("frame_rate", "number", "session", "Hz", "Target capture frame rate (> 0)."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("capture_session", "application/json", "download", "Motion Capture Session"),
)


def motion_capture_contract() -> ToolContract:
    """Return the version-1 contract of the ``motion_capture`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            CaptureSessionRequest,
            enums={"source_type": _SOURCE_TYPES},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
