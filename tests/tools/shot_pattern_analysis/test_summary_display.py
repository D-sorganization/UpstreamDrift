"""Parity with the recorded B3 desktop outputs, independent of Qt."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from src.tools.shot_pattern_analysis.summary_display import summary_display

from .summary_inputs import CASES, DRIVER, GOLDEN, recorded_summary

pytestmark = pytest.mark.unit


def test_missing_recording_cannot_fall_back_to_driver() -> None:
    """A missing report must never silently reuse another club's output."""
    with pytest.raises(FileNotFoundError):
        recorded_summary("missing_club_recording")


def test_desktop_parity_without_gui_or_solver() -> None:
    """Preserve displayed order, rounding, signs, intervals and missing values."""
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert set(CASES) == expected.keys()
    for name in CASES:
        golden = expected[name]
        report = recorded_summary(name)
        original = deepcopy(report)
        result = summary_display(report)
        assert list(result.headers) == golden["headers"]
        assert [list(row) for row in result.rows] == golden["rows"]
        assert result.scoring == golden["scoring"]
        assert report == original


def test_legacy_approach_scoring_preserves_the_same_output() -> None:
    """Legacy reports may name the scoring section differently."""
    report = recorded_summary(DRIVER)
    expected = summary_display(report)
    report["approach_scoring"] = report.pop("course_scoring")
    assert summary_display(report) == expected


def test_missing_pattern_is_rejected_before_partial_render() -> None:
    """Reject incomplete comparisons without partially updating a table."""
    report = recorded_summary(DRIVER)
    del report["patterns"]["Fade"]
    with pytest.raises(ValueError, match="Fade"):
        summary_display(report)
