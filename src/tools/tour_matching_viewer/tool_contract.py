"""Headless tool contract for the Tour Matching Viewer tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.tour_matching_viewer.core import ENGINE_COLORS

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "tour_matching_viewer"
TITLE = "Tour Matching Viewer"

_CAMERA_VIEWS: tuple[str, ...] = (
    "perspective",
    "front",
    "side",
    "top",
    "isometric",
)
_APPEARANCE_PRESETS: tuple[str, ...] = (
    "default",
    "high_contrast",
    "residual_vectors",
    "dots_and_mesh",
)

_VIEWER_SECTIONS: tuple[tuple[str, str], ...] = (
    ("replay", "Replay Selection"),
    ("display", "Viewport & Overlay"),
)
_VIEWER_CONTROLS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("engine_name", "select", "replay", None, "Physics engine replay color/label."),
    ("frame_index", "number", "replay", None, "Zero-based frame index to inspect."),
    ("camera_view", "select", "display", None, "3D camera viewpoint orientation."),
    ("appearance_preset", "select", "display", None, "Visual rendering preset."),
    (
        "show_residual_vectors",
        "toggle",
        "display",
        None,
        "Overlay marker residual vectors.",
    ),
)
_VIEWER_OUTPUTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("replay_frames", "application/json", "kinematics_3d", "3D Kinematic Replay"),
    (
        "residual_summary",
        "application/json",
        "report_preview",
        "Marker Residual Summary",
    ),
)


class TourMatchingViewerContractInputs(BaseModel):
    """Input model aligned with ``TourMatchingViewerWidget`` controls.

    Omits raw server filesystem replay/spec paths; engine options derive
    directly from ``ENGINE_COLORS``.
    """

    engine_name: str = Field(
        default="default",
        description="Engine label key from ENGINE_COLORS.",
    )
    camera_view: str = Field(
        default="perspective",
        description="Camera orientation preset.",
    )
    appearance_preset: str = Field(
        default="default",
        description="Visual appearance preset.",
    )
    frame_index: int = Field(
        default=0,
        ge=0,
        description="Non-negative discrete frame index.",
    )
    show_residual_vectors: bool = Field(
        default=False,
        description="Show marker residual vectors in the viewport.",
    )


def tour_matching_viewer_contract() -> ToolContract:
    """Return the version-1 contract of the ``tour_matching_viewer`` tile."""
    options = {
        "engine_name": tuple(ENGINE_COLORS),
        "camera_view": _CAMERA_VIEWS,
        "appearance_preset": _APPEARANCE_PRESETS,
    }
    schema = build_strict_input_schema(
        TourMatchingViewerContractInputs,
        defaults=TourMatchingViewerContractInputs(),
        enums=options,
    )
    return ToolContract(
        tool_id=TOOL_ID,
        schema_version=SCHEMA_VERSION,
        title=TITLE,
        ui_hints=build_ui_hints(_VIEWER_SECTIONS, _VIEWER_CONTROLS),
        input_schema=schema,
        results=build_result_hints(_VIEWER_OUTPUTS),
    )
