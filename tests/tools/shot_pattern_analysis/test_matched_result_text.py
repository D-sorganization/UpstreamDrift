"""Headless matched-study formatters (#17254): move parity with the GUI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.tools.shot_pattern_analysis.matched_result_text import (
    format_matched_course_scoring,
)

pytestmark = pytest.mark.unit

CAVEAT = (
    "Caveats: Model-conditional historical PGA Tour benchmark (approximate baseline "
    "fit; not player-specific). Flat hypothetical geometry; carry landing is final "
    "lie without roll, hazards, or obstruction. Intervals describe Monte Carlo "
    "sampling only."
)
IRON_SCORING = {
    "status": "conditional_only",
    "paired_n": 5,
    "total_n": 8,
    "target_x_m": 150.0,
    "green_radius_m": 10.0,
    "scenario": "Test approach",
}
DRIVER_SCORING = {
    "status": "available",
    "club_id": "driver",
    "hole_distance_m": 420.0,
    "fairway_half_width_m": 16.0,
    "paired_n": 8,
    "total_n": 8,
    "patterns": {
        "Straight": {"mean_strokes_gained": 0.1234},
        "Draw": {"mean_strokes_gained": -0.05},
        "Fade": {"mean_strokes_gained": None},
    },
    "paired_benefit_vs_straight": {
        "Draw": {"estimate": 0.02, "lower_95": -0.01, "upper_95": 0.05},
        "Fade": {"estimate": None},
    },
}


def test_module_imports_without_pyqt6() -> None:
    code = (
        "import sys; sys.modules['PyQt6'] = None; "
        "import src.tools.shot_pattern_analysis.matched_result_text; "
        "assert not any(m.startswith('PyQt6.') for m in sys.modules)"
    )
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(root)}
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=root,
        env=env,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("scoring", "kwargs", "expected"),
    [
        (None, {}, "Model-conditional strokes gained: Not available in saved results."),
        (
            {
                "status": "unavailable",
                "reason": "fewer_than_two_common_supported_shots",
                "paired_n": 1,
                "total_n": 4,
            },
            {},
            "Model-conditional strokes gained is unavailable: Insufficient common "
            "supported shots (1/4 common pairs; minimum 2 required).",
        ),
        (
            {"status": "unavailable", "reason": "x"},
            {"club_id": "custom"},
            "Model-conditional strokes gained is unavailable for custom club: No "
            "published baseline context (only Driver, 7-Iron, and Pitching Wedge "
            "illustrative presets are supported).",
        ),
    ],
)
def test_scoring_unavailable_branches(scoring, kwargs, expected) -> None:
    assert format_matched_course_scoring(scoring, **kwargs) == expected


def test_scoring_driver_full_characterization() -> None:
    assert format_matched_course_scoring(DRIVER_SCORING) == (
        "Scenario: Historical PGA tee shot on a flat hole with a fairway corridor "
        "(420 m hole, 32 m fairway corridor).\n"
        "Common supported pairs: 8/8 (all samples).\n"
        "Mean Strokes Gained: Straight: +0.1234; Draw: -0.050; Fade: unavailable.\n"
        "Paired Difference vs. Straight (95% Monte Carlo Interval): "
        "Draw: +0.020 [-0.010, +0.050] strokes; Fade: unavailable.\n" + CAVEAT
    )


def test_scoring_conditional_iron() -> None:
    assert format_matched_course_scoring(
        IRON_SCORING, club_id="seven_iron", target_x_m=180.0
    ) == (
        "Scenario: Test approach (150.0 m fairway start, 10 m green radius).\n"
        "Common supported pairs: 5/8 (conditional on common supported indices only; "
        "full population unavailable due to unsupported terminal lies).\n"
        "Mean Strokes Gained: unavailable.\n"
        "Paired Difference vs. Straight (95% Monte Carlo Interval): unavailable.\n"
        + CAVEAT
    )
