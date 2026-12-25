"""Pure headless summary presentation (no Qt), extracted from ``gui._completed`` (#17262)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .core import PATTERN_NAMES

SUMMARY_HEADERS: tuple[str, ...] = (
    "Pattern",
    "Nominal Delivered Loft (°)",
    "Lateral SD",
    "Aimed Hit Rate",
    "Aimed RMSE",
    "Mean Carry",
    "Model SG",
)

_COLUMNS: tuple[tuple[str, str], ...] = (
    ("aimed_lateral_sd_m", "{:.2f} m"),
    ("aimed_target_hit_fraction", "{:.1%}"),
    ("aimed_target_rmse_m", "{:.2f} m"),
    ("mean_carry_m", "{:.1f} m"),
    ("mean_strokes_gained", "{:+.3f}"),
)


@dataclass(frozen=True)
class SummaryPresentation:
    """Display-ready summary rows and scoring text for one saved summary."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    scoring_text: str


def _finite_real(value: Any, field: str) -> float:
    """Validate a present numeric field, refusing bool/non-finite/wrong type."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a real number, not bool")
    if not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number, got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        raise ValueError(
            f"{field} must be finite and float-representable, got an oversized integer"
        ) from None
    if not finite:
        raise ValueError(f"{field} must be finite, got {value!r}")
    return float(value)


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a Mapping, got {type(value).__name__}")
    return value


def _required(summary: Mapping[str, Any], key: str, field: str) -> Any:
    if key not in summary:
        raise ValueError(f"{field} is missing")
    return summary[key]


def build_summary_presentation(summary: Mapping[str, Any]) -> SummaryPresentation:
    """Build rows/scoring text exactly as frozen desktop output.

    Preconditions: summary/patterns/config are Mappings; loft and every
    present numeric field are finite non-bool reals; available scoring has
    pattern entries and finite intervals with lower_95 <= upper_95.
    Postconditions: absent pattern fields render ``Unavailable``; present
    invalid fields are refused instead of rendered.
    """
    _mapping(summary, "summary")
    patterns = _mapping(
        _required(summary, "patterns", "summary.patterns"), "summary.patterns"
    )
    config = _mapping(_required(summary, "config", "summary.config"), "summary.config")
    loft = _finite_real(config.get("loft_deg"), "config.loft_deg")

    scoring_raw = summary.get("course_scoring") or summary.get("approach_scoring", {})
    scoring_field = (
        "course_scoring" if summary.get("course_scoring") else "approach_scoring"
    )
    scoring = _mapping(scoring_raw, scoring_field)
    status = scoring.get("status", "available")
    if not isinstance(status, str):
        raise TypeError(f"{scoring_field}.status must be a string")
    scoring_available = status == "available"

    scoring_patterns: Mapping[str, Any] = {}
    if scoring_available:
        scoring_patterns = _mapping(
            _required(scoring, "patterns", f"{scoring_field}.patterns"),
            f"{scoring_field}.patterns",
        )

    rows: list[tuple[str, ...]] = []
    for name in PATTERN_NAMES:
        if name not in patterns:
            raise ValueError(f"summary.patterns.{name} is missing")
        stats = dict(_mapping(patterns[name], f"patterns.{name}"))
        if scoring_available:
            if name not in scoring_patterns:
                raise ValueError(f"{scoring_field}.patterns.{name} is missing")
            stats.update(
                _mapping(scoring_patterns[name], f"{scoring_field}.patterns.{name}")
            )
        cells = [name, f"{loft:.1f}°"]
        for field, template in _COLUMNS:
            if field not in stats:
                cells.append("Unavailable")
            else:
                cells.append(template.format(_finite_real(stats[field], field)))
        rows.append(tuple(cells))

    if scoring_available:
        paired = _mapping(
            _required(
                scoring, "paired_benefit_vs_straight", "paired_benefit_vs_straight"
            ),
            "paired_benefit_vs_straight",
        )
        intervals = []
        for interval_name, values_raw in paired.items():
            if not isinstance(interval_name, str):
                raise TypeError("paired_benefit_vs_straight keys must be strings")
            values = _mapping(values_raw, f"paired_benefit_vs_straight.{interval_name}")
            estimate = _finite_real(values.get("estimate"), "estimate")
            lower = _finite_real(values.get("lower_95"), "lower_95")
            upper = _finite_real(values.get("upper_95"), "upper_95")
            if lower > upper:
                raise ValueError(
                    f"paired_benefit_vs_straight.{interval_name}: "
                    f"lower_95 must not exceed upper_95, got {lower}/{upper}"
                )
            intervals.append(
                f"{interval_name}: {estimate:+.3f} [{lower:+.3f}, {upper:+.3f}] strokes"
            )
        scenario = scoring.get("scenario", "Historical Tour Course Scoring Hypothesis")
        if not isinstance(scenario, str):
            raise TypeError("scenario must be a string")
        scoring_text = (
            f"Model-Conditional Strokes Gained: {scenario}. It Is Not a "
            f"Player-Score Prediction. Paired Difference vs. Straight (95% Monte "
            f"Carlo Interval): {'; '.join(intervals)}."
        )
    else:
        reason = scoring.get("reason", "unsupported target geometry")
        if not isinstance(reason, str):
            raise TypeError("reason must be a string")
        scoring_text = (
            "Model-Conditional Strokes Gained Is Unavailable for This Configuration: "
            f"{reason}"
        )

    return SummaryPresentation(
        headers=SUMMARY_HEADERS, rows=tuple(rows), scoring_text=scoring_text
    )
