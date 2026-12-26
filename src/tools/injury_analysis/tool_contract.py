"""Headless versioned tool contract for the Injury Risk Analysis tile (Refs #17252).

Defines ``injury_analysis_contract()`` without importing PyQt6 or OpenCV at
module import time. Evaluations delegate directly to
:class:`src.shared.python.injury.injury_risk.InjuryRiskScorer`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.injury.injury_risk import (
    InjuryRiskReport,
    InjuryRiskScorer,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_ui_hints,
)

TOOL_ID = "injury_analysis"
TOOL_TITLE = "Injury Risk Analysis"

InjuryRegionName = Literal["low_back", "hip", "shoulder", "elbow", "wrist", "knee"]
Handedness = Literal["right", "left"]
RiskProfile = Literal["screening", "detailed"]


def _default_focus_regions() -> list[InjuryRegionName]:
    return ["low_back", "elbow", "shoulder"]


class InjuryAnalysisToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for ``InjuryRiskScorer.score``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    focus_regions: list[InjuryRegionName] = Field(
        default_factory=_default_focus_regions,
        min_length=1,
    )
    handedness: Handedness = "right"
    risk_profile: RiskProfile = "screening"
    peak_compression_bw: float = Field(default=3.5, ge=0.0, le=20.0)
    peak_lateral_shear_bw: float = Field(default=0.4, ge=0.0, le=5.0)
    x_factor_stretch_deg: float = Field(default=42.0, ge=0.0, le=100.0)
    sequence_timing_error: float = Field(default=0.04, ge=0.0, le=2.0)
    tempo_ratio: float = Field(default=3.0, gt=0.0, le=10.0)
    early_extension_cm: float = Field(default=3.0, ge=0.0, le=40.0)
    acwr: float = Field(default=1.0, ge=0.0, le=5.0)
    weekly_swings: int = Field(default=350, ge=0, le=5000, strict=True)


_GROUPS: tuple[tuple[str, str], ...] = (
    ("scope", "Assessment Scope"),
    ("spinal", "Spinal Loading"),
    ("technique", "Swing Mechanics"),
    ("workload", "Training Load"),
)

_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("focus_regions", "select", "scope", None, "Body regions highlighted in report."),
    ("handedness", "select", "scope", None, "Golfer handedness."),
    ("risk_profile", "select", "scope", None, "Screening or detailed risk report."),
    (
        "peak_compression_bw",
        "number",
        "spinal",
        "BW",
        "Peak L4-L5 compression (multiples of body weight).",
    ),
    (
        "peak_lateral_shear_bw",
        "number",
        "spinal",
        "BW",
        "Peak lumbar lateral shear (multiples of body weight).",
    ),
    (
        "x_factor_stretch_deg",
        "number",
        "spinal",
        "deg",
        "Peak pelvis-thorax separation angle.",
    ),
    (
        "sequence_timing_error",
        "number",
        "technique",
        "s",
        "Deviation from proximal-distal kinematic sequence.",
    ),
    (
        "tempo_ratio",
        "number",
        "technique",
        None,
        "Backswing-to-downswing duration ratio (~3.0 optimal).",
    ),
    (
        "early_extension_cm",
        "number",
        "technique",
        "cm",
        "Pelvis displacement toward ball during downswing.",
    ),
    ("acwr", "number", "workload", None, "Acute:Chronic Workload Ratio (0.8-1.3)."),
    ("weekly_swings", "number", "workload", None, "Full swings per week."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("risk_report", "application/json", "report_preview", "Injury Risk Assessment"),
    ("risk_export", "application/json", "download", "Injury Risk Report JSON"),
)


def evaluate_injury_risk(
    values: Mapping[str, Any] | InjuryAnalysisToolInputs,
) -> InjuryRiskReport:
    """Validate flat tool inputs and run ``InjuryRiskScorer.score``."""
    parsed = (
        values
        if isinstance(values, InjuryAnalysisToolInputs)
        else InjuryAnalysisToolInputs.model_validate(values)
    )
    spinal = SimpleNamespace(
        peak_compression_bw=parsed.peak_compression_bw,
        peak_lateral_shear_bw=parsed.peak_lateral_shear_bw,
        x_factor=SimpleNamespace(x_factor_stretch=parsed.x_factor_stretch_deg),
    )
    swing_metrics = {
        "sequence_timing_error": parsed.sequence_timing_error,
        "tempo_ratio": parsed.tempo_ratio,
        "early_extension": parsed.early_extension_cm,
    }
    training_load = {
        "acwr": parsed.acwr,
        "weekly_swings": parsed.weekly_swings,
    }
    return InjuryRiskScorer().score(
        spinal_result=spinal,
        swing_metrics=swing_metrics,
        training_load=training_load,
    )


def injury_analysis_contract() -> ToolContract:
    """Return the version-1 headless contract for the ``injury_analysis`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=InjuryAnalysisToolInputs.model_json_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "InjuryAnalysisToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "evaluate_injury_risk",
    "injury_analysis_contract",
]
