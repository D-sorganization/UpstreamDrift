"""Headless versioned tool contract for Putting Analytics (Refs #17252).

Defines ``putting_analytics_contract()`` without importing PyQt6 or ``src.api``.
Bounds and enums are sourced directly from ``putting_analytics.service`` and
``putting_analytics_gui.core``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.putting_analytics import service as pa_service
from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.putting_analytics_gui import core as pa_core

TOOL_ID = "putting_analytics"
TOOL_TITLE = "Putting Analytics"
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class PuttingAnalyticsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs bounded by ``putting_analytics.service``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: str = "optimize"
    objective: str = "sg"
    distance_ft: float = Field(default=10.0, gt=0.0, le=pa_service.MAX_DISTANCE_FT)
    grade_pct: float = Field(default=0.0, ge=0.0, le=pa_service.MAX_GRADE_PCT)
    aspect_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    stimp: float = Field(
        default=10.0,
        ge=pa_service.STIMP_RANGE[0],
        le=pa_service.STIMP_RANGE[1],
    )
    line_sd_deg: float = Field(default=1.0, ge=0.0, le=15.0)
    speed_sd: float = Field(default=0.08, ge=0.0, le=1.0)
    n_samples: int = Field(default=200, ge=1, le=pa_service.MAX_ROLLOUTS, strict=True)
    seed: int = Field(default=0, ge=0, le=2**31 - 1, strict=True)


_GROUPS = (
    ("study", "Study Setup"),
    ("green", "Green Conditions"),
    ("dispersion", "Stroke Dispersion"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("mode", "select", "study", None, "Analytics study mode."),
    (
        "objective",
        "select",
        "study",
        None,
        "Optimization objective ('sg' or 'must_make').",
    ),
    ("n_samples", "number", "study", None, "Monte Carlo rollout sample count."),
    ("seed", "number", "study", None, "Deterministic PRNG seed."),
    ("distance_ft", "number", "green", "ft", "Putt distance to cup."),
    ("grade_pct", "number", "green", "%", "Green slope grade percentage."),
    ("aspect_deg", "number", "green", "deg", "Slope fall-line aspect angle."),
    ("stimp", "slider", "green", "ft", "Green speed Stimpmeter rating."),
    ("line_sd_deg", "number", "dispersion", "deg", "Start-line standard deviation."),
    ("speed_sd", "number", "dispersion", None, "Fractional speed standard deviation."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("study_report", "application/json", "report_preview", "Study Summary Report"),
    ("dispersion", "application/json", "dispersion_chart", "Putt Dispersion Chart"),
    ("study_record", "application/json", "download", "Full Study Record JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Build JSON Schema with live enums from ``core`` and ``service``."""
    schema = PuttingAnalyticsToolInputs.model_json_schema()
    properties = schema["properties"]
    properties["mode"]["enum"] = list(pa_core.MODES)
    properties["objective"]["enum"] = list(pa_service.OBJECTIVES)
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Putting Analytics input groups and fields."""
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


def putting_analytics_contract() -> ToolContract:
    """Return the versioned headless contract for the ``putting_analytics`` tile."""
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
    "PuttingAnalyticsToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "putting_analytics_contract",
]
