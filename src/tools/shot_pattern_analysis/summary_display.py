"""Toolkit-independent result table and conditional scoring explanation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from .core import PATTERN_NAMES

_COLUMNS = (
    ("aimed_lateral_sd_m", "{:.2f} m"),
    ("aimed_target_hit_fraction", "{:.1%}"),
    ("aimed_target_rmse_m", "{:.2f} m"),
    ("mean_carry_m", "{:.1f} m"),
    ("mean_strokes_gained", "{:+.3f}"),
)


@dataclass(frozen=True)
class SummaryDisplay:
    """One immutable snapshot suitable for table and text clients."""

    headers: ClassVar[tuple[str, ...]] = (
        "Pattern",
        "Nominal Delivered Loft (°)",
        "Lateral SD",
        "Aimed Hit Rate",
        "Aimed RMSE",
        "Mean Carry",
        "Model SG",
    )
    rows: tuple[tuple[str, ...], ...]
    scoring: str


def _scoring_text(scoring: Mapping[str, Any], scoring_available: bool) -> str:
    if scoring_available:
        paired = scoring["paired_benefit_vs_straight"]
        intervals = "; ".join(
            f"{name}: {values['estimate']:+.3f} "
            f"[{values['lower_95']:+.3f}, {values['upper_95']:+.3f}] strokes"
            for name, values in paired.items()
        )
        scenario = scoring.get("scenario", "Historical Tour Course Scoring Hypothesis")
        scoring_text = (
            f"Model-Conditional Strokes Gained: {scenario}. It Is Not a "
            f"Player-Score Prediction. Paired Difference vs. Straight (95% Monte "
            f"Carlo Interval): {intervals}."
        )
    else:
        scoring_text = (
            "Model-Conditional Strokes Gained Is Unavailable for This Configuration: "
            f"{scoring.get('reason', 'unsupported target geometry')}"
        )
    return scoring_text


def summary_display(summary: Mapping[str, Any]) -> SummaryDisplay:
    """Format a complete saved comparison without changing the report.

    Require every named pattern. Missing optional statistics remain visibly
    unavailable. Legacy approach reports use the same display contract.
    """
    patterns = summary["patterns"]
    loft = f"{summary['config']['loft_deg']:.1f}°"
    scoring = summary.get("course_scoring") or summary.get("approach_scoring", {})
    available = scoring.get("status", "available") == "available"
    rows = []
    for name in PATTERN_NAMES:
        if name not in patterns:
            raise ValueError(f"Missing comparison pattern: {name}")
        stats = dict(patterns[name])
        if available:
            stats.update(scoring["patterns"][name])
        cells = tuple(
            template.format(stats[field]) if field in stats else "Unavailable"
            for field, template in _COLUMNS
        )
        rows.append((name, loft, *cells))
    return SummaryDisplay(tuple(rows), _scoring_text(scoring, available))
