"""Headless versioned tool contract for Launch Monitor Analytics (Refs #17252).

Defines ``launch_monitor_analytics_contract()`` without importing PyQt6 or
``src.api``. Categorical enums come directly from ``src.tools.launch_monitor_model``.

The ``dispersion`` viewer is intentionally omitted until the contract exposes
explicit forward and lateral dispersion columns.
"""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)
from src.tools.launch_monitor_model import (
    AnalysisMode,
    CorrelationMethod,
    MissingPolicy,
)

TOOL_ID = "launch_monitor_analytics"
TOOL_TITLE = "Launch Monitor Analytics"
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class LaunchMonitorAnalyticsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs mirroring ``FlexibleAnalysisRequest``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    outcome: str = Field(default="carry_distance", min_length=1, max_length=128)
    predictors: list[str] = Field(
        default_factory=lambda: ["club_speed"],
        min_length=1,
    )
    analysis_mode: AnalysisMode = "comprehensive"
    correlation_method: CorrelationMethod = "pearson"
    missing_policy: MissingPolicy = "pairwise"
    group_by: str | None = Field(default=None, min_length=1, max_length=128)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    min_samples: int = Field(default=10, ge=3, strict=True)
    allow_aggregate: bool = False

    @field_validator("predictors")
    @classmethod
    def _validate_predictors(cls, values: list[str]) -> list[str]:
        """Require unique non-empty predictor names matching ``FlexibleAnalysisRequest``."""
        if not values:
            raise ValueError("At least one predictor is required")
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("predictors must contain non-empty column names")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("predictors must be unique")
        return cleaned


_GROUPS: tuple[tuple[str, str], ...] = (
    ("analysis", "Analysis Setup"),
    ("statistics", "Statistical Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
    ("outcome", "text", "analysis", None, "Target numeric metric column to analyze."),
    (
        "predictors",
        "text",
        "analysis",
        None,
        "Non-empty list of unique predictor metric column names.",
    ),
    ("analysis_mode", "select", "analysis", None, "Statistical analysis mode."),
    (
        "group_by",
        "text",
        "analysis",
        None,
        "Optional grouping column for stratified analysis.",
    ),
    (
        "correlation_method",
        "select",
        "statistics",
        None,
        "Correlation estimator (pearson, spearman, or kendall).",
    ),
    (
        "missing_policy",
        "select",
        "statistics",
        None,
        "Policy for missing observations (pairwise, listwise, or fail).",
    ),
    (
        "confidence_level",
        "slider",
        "statistics",
        None,
        "Confidence interval level strictly between 0.5 and 1.0.",
    ),
    (
        "min_samples",
        "number",
        "statistics",
        None,
        "Minimum valid sample count per estimate (>= 3).",
    ),
    (
        "allow_aggregate",
        "toggle",
        "statistics",
        None,
        "Permit analysis over pre-aggregated summary rows.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("analysis_report", "application/json", "report_preview", "Analysis Report"),
    (
        "reproducibility_manifest",
        "application/json",
        "download",
        "Reproducibility Manifest JSON",
    ),
)


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with explicit enum order and predictor constraints."""
    schema = LaunchMonitorAnalyticsToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    properties["analysis_mode"]["enum"] = list(get_args(AnalysisMode))
    properties["correlation_method"]["enum"] = list(get_args(CorrelationMethod))
    properties["missing_policy"]["enum"] = list(get_args(MissingPolicy))
    properties["predictors"]["default"] = ["club_speed"]
    properties["predictors"]["minItems"] = 1
    properties["predictors"]["uniqueItems"] = True
    properties["predictors"]["items"] = {"type": "string", "minLength": 1}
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


def launch_monitor_analytics_contract() -> ToolContract:
    """Return the versioned headless contract for ``launch_monitor_analytics``."""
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
    "LaunchMonitorAnalyticsToolInputs",
    "ResultViewer",
    "launch_monitor_analytics_contract",
]
