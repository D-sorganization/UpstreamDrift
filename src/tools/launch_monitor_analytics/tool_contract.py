"""Headless versioned tool contract for Launch Monitor Analytics (Refs #17252).

Defines ``launch_monitor_analytics_contract()`` without importing PyQt6 or
``src.api``. Categorical enums come directly from ``src.tools.launch_monitor_model``
and metric column names come from ``shared.python.launch_monitor.schema.METRICS``.

``predictors`` uses ``control="select"`` with ``items.enum`` so the React client
(``ui/src/api/toolContract.ts`` / ``toolInputs.ts``) renders a multi-select and
submits a JSON array of strings matching ``FlexibleAnalysisRequest.predictors``.

The ``dispersion`` viewer is intentionally omitted until the contract exposes
explicit forward and lateral dispersion columns.
"""

from __future__ import annotations

from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from shared.python.launch_monitor.schema import METRICS
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.launch_monitor_model import (
    AnalysisMode,
    CorrelationMethod,
    MissingPolicy,
)

TOOL_ID = "launch_monitor_analytics"
TOOL_TITLE = "Launch Monitor Analytics"
_METRIC_NAMES: tuple[str, ...] = tuple(sorted(METRICS))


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

    @field_validator("outcome")
    @classmethod
    def _validate_outcome(cls, value: str) -> str:
        """Require outcome to be a canonical metric column name."""
        cleaned = value.strip()
        if cleaned not in METRICS:
            raise ValueError(f"Unknown outcome metric {value!r}")
        return cleaned

    @field_validator("predictors")
    @classmethod
    def _validate_predictors(cls, values: list[str]) -> list[str]:
        """Require unique canonical metric names matching ``FlexibleAnalysisRequest``."""
        if not values:
            raise ValueError("At least one predictor is required")
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("predictors must contain non-empty column names")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("predictors must be unique")
        unknown = [v for v in cleaned if v not in METRICS]
        if unknown:
            raise ValueError(f"Unknown predictor metric(s): {unknown}")
        return cleaned


_GROUPS: tuple[tuple[str, str], ...] = (
    ("analysis", "Analysis Setup"),
    ("statistics", "Statistical Options"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("outcome", "select", "analysis", None, "Target canonical numeric metric column."),
    (
        "predictors",
        "select",
        "analysis",
        None,
        "Non-empty multi-select of unique canonical predictor metric columns.",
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


def _with_predictor_rules(schema: dict[str, Any]) -> dict[str, Any]:
    """Limit the predictors to a non-empty choice of known metrics."""
    predictors = schema["properties"]["predictors"]
    predictors["minItems"] = 1
    predictors["uniqueItems"] = True
    predictors["items"] = {"type": "string", "enum": list(_METRIC_NAMES)}
    return schema


def launch_monitor_analytics_contract() -> ToolContract:
    """Return the versioned headless contract for ``launch_monitor_analytics``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_with_predictor_rules(
            build_strict_input_schema(
                LaunchMonitorAnalyticsToolInputs,
                defaults=LaunchMonitorAnalyticsToolInputs(),
                enums={
                    "outcome": _METRIC_NAMES,
                    "analysis_mode": get_args(AnalysisMode),
                    "correlation_method": get_args(CorrelationMethod),
                    "missing_policy": get_args(MissingPolicy),
                },
            )
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "LaunchMonitorAnalyticsToolInputs",
    "launch_monitor_analytics_contract",
]
