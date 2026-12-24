"""Parity with the recorded B3 desktop outputs, independent of Qt."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from src.tools.shot_pattern_analysis.summary_display import summary_display

pytestmark = pytest.mark.unit
HERE = Path(__file__).parent
REPORTS = HERE.parents[2] / "docs/research/shot_pattern_analysis/corrected_results"
DRIVER = "driver_fixed_loft_sd1_scale1"


def _report(name: str) -> dict[str, Any]:
    report: dict[str, Any] = json.loads(
        (REPORTS / name / "summary.json").read_text(encoding="utf-8")
    )
    return report


def test_desktop_parity_without_gui_or_solver() -> None:
    """Preserve displayed order, rounding, signs, intervals and missing values."""
    expected = json.loads(
        (HERE / "fixtures/summary_display.json").read_text(encoding="utf-8")
    )
    assert {DRIVER, "unavailable", "approach_scoring_defaults"} <= expected.keys()
    for name, golden in expected.items():
        synthetic = name in {"unavailable", "approach_scoring_defaults"}
        report = _report(DRIVER if synthetic else name)
        if name == "unavailable":
            report["course_scoring"] = {
                "status": "unavailable",
                "reason": "unsupported target geometry",
            }
        elif name == "approach_scoring_defaults":
            scoring = report.pop("course_scoring")
            for key in ("status", "scenario"):
                scoring.pop(key, None)
            report["approach_scoring"] = scoring
        original = deepcopy(report)
        result = summary_display(report)
        assert list(result.headers) == golden["headers"]
        assert [list(row) for row in result.rows] == golden["rows"]
        assert result.scoring == golden["scoring"]
        assert report == original


def test_legacy_approach_scoring_preserves_the_same_output() -> None:
    """Legacy reports may name the scoring section differently."""
    report = _report(DRIVER)
    expected = summary_display(report)
    report["approach_scoring"] = report.pop("course_scoring")
    assert summary_display(report) == expected


def test_missing_pattern_is_rejected_before_partial_render() -> None:
    """Reject incomplete comparisons without partially updating a table."""
    report = _report(DRIVER)
    del report["patterns"]["Fade"]
    with pytest.raises(ValueError, match="Fade"):
        summary_display(report)
