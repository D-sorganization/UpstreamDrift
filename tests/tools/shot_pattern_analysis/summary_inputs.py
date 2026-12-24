"""Recorded summary inputs for both the desktop and headless B3 checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
GOLDEN = HERE / "fixtures" / "summary_display.json"
REPORTS = HERE.parents[2] / "docs/research/shot_pattern_analysis/corrected_results"
DRIVER = "driver_fixed_loft_sd1_scale1"
CASES = (
    DRIVER,
    "seven_iron_fixed_loft_sd1_scale1",
    "pitching_wedge_shaft_rotation_sd2_scale2",
    "unavailable",
    "approach_scoring_defaults",
)


def recorded_summary(case: str) -> dict[str, Any]:
    """Replay existing reports plus controlled missing-score and approach-key variants."""
    source = DRIVER if case in {"unavailable", "approach_scoring_defaults"} else case
    report: dict[str, Any] = json.loads(
        (REPORTS / source / "summary.json").read_text(encoding="utf-8")
    )
    if case == "unavailable":
        report["course_scoring"] = {
            "status": "unavailable",
            "reason": "unsupported target geometry",
        }
    if case == "approach_scoring_defaults":
        # Single runs write this key; dropping status and scenario pins the defaults.
        scoring = report.pop("course_scoring")
        report["approach_scoring"] = {
            key: scoring[key] for key in ("patterns", "paired_benefit_vs_straight")
        }
    return report
