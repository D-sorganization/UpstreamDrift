"""Headless versioned tool contract for Launch Monitor Analytics (Refs #17252).

Defines ``launch_monitor_analytics_contract()`` without importing PyQt6 or
``src.api``. Categorical enums come directly from ``src.tools.launch_monitor_model``.
"""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.launch_monitor_model import (
    AnalysisMode,
    CorrelationMethod,
    MissingPolicy,
)

TOOL_ID = "launch_monitor_analytics"
TOOL_TITLE = "Launch Monitor Analytics"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class LaunchMonitorAnalyticsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs mirroring ``FlexibleAnalysisRequest``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    outcome: str = Field(default="carry_m", min_length=1, max_length=128)
    analysis_mode: AnalysisMode = "comprehensive"
    correlation_method: CorrelationMethod = "pearson"
    missing_policy: MissingPolicy = "pairwise"
    group_by: str | None = Field(default=None, min_length=1, max_length=128)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    min_samples: int = Field(default=10, ge=3, strict=True)
    allow_aggregate: bool = False


_GROUPS = (
    ("analysis", "Analysis Setup"),
    ("statistics", "Statistical Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("outcome", "text", "analysis", None, "Target numeric metric column to analyze."),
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
    ("dispersion", "application/json", "dispersion_chart", "Shot Dispersion Summary"),
    (
        "reproducibility_manifest",
        "application/json",
        "download",
        "Reproducibility Manifest JSON",
    ),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with explicit enum order from ``launch_monitor_model``."""
    schema = LaunchMonitorAnalyticsToolInputs.model_json_schema()
    properties = schema["properties"]
    properties["analysis_mode"]["enum"] = list(get_args(AnalysisMode))
    properties["correlation_method"]["enum"] = list(get_args(CorrelationMethod))
    properties["missing_policy"]["enum"] = list(get_args(MissingPolicy))
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Launch Monitor Analytics groups and fields."""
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


def launch_monitor_analytics_contract() -> ToolContract:
    """Return the versioned headless contract for ``launch_monitor_analytics``."""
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
    "LaunchMonitorAnalyticsToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "launch_monitor_analytics_contract",
]
