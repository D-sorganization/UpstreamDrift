"""Headless tool contract for the Motion Capture tile (Epic #17252).

Describes the import of one C3D file (``POST /tools/motion-capture/upload-c3d``).
A capture session is not offered: the route never adds a frame to one, so its
recording is always empty.

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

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

_GROUPS: tuple[tuple[str, str], ...] = (("recording", "Recording"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("source_file", "file", "recording", None, "C3D motion capture file to import."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("recording", "application/json", "download", "Recording Summary"),
)


class MotionCaptureContractInputs(BaseModel):
    """The C3D file to import; its frame rate and markers come from the file."""

    source_file: str = Field(
        ...,
        pattern=r"\.[cC]3[dD]$",
        max_length=512,
        description="C3D motion capture file.",
    )


def motion_capture_contract() -> ToolContract:
    """Return the version-1 contract of the ``motion_capture`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(MotionCaptureContractInputs),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
