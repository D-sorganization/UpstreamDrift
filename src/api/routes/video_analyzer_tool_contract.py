"""Headless tool contract for the Video Analyzer tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.config import (
    DEFAULT_CONFIDENCE,
    MAX_CONFIDENCE,
    MIN_CONFIDENCE,
    VALID_ESTIMATOR_TYPES,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "video_analyzer"
TITLE = "Video Analyzer (Pose & Motion Tracking)"

_GROUPS: tuple[tuple[str, str], ...] = (("analysis", "Pose Estimation"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("estimator_type", "select", "analysis", None, "Pose estimator backend."),
    (
        "min_confidence",
        "number",
        "analysis",
        None,
        "Minimum keypoint confidence threshold in [0.0, 1.0].",
    ),
    ("enable_smoothing", "toggle", "analysis", None, "Apply temporal smoothing."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("video_analysis", "application/json", "download", "Video Pose Analysis"),
)


class VideoAnalyzerContractInputs(BaseModel):
    """Input model matching ``/analyze/video`` query options without file upload."""

    estimator_type: str = Field(
        default="mediapipe", description="Pose estimator backend type."
    )
    min_confidence: float = Field(
        default=DEFAULT_CONFIDENCE,
        ge=MIN_CONFIDENCE,
        le=MAX_CONFIDENCE,
        description="Minimum confidence threshold.",
    )
    enable_smoothing: bool = Field(
        default=True, description="Enable temporal smoothing of detected keypoints."
    )


def video_analyzer_contract() -> ToolContract:
    """Return the version-1 contract of the ``video_analyzer`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(
            VideoAnalyzerContractInputs,
            enums={"estimator_type": tuple(sorted(VALID_ESTIMATOR_TYPES))},
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
