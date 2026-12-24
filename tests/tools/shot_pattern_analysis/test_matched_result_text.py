"""Headless matched-study formatters (#17254): move parity with the GUI."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.tools.shot_pattern_analysis.matched_result_text import (
    format_matched_course_scoring,
    format_scenario_context,
    format_supported_population,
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


def test_fewer_pairs_without_counts_never_fabricates_zero_denominator() -> None:
    """Missing counts must not be filled in as 0/0 (review 6500088549)."""
    text = format_matched_course_scoring(
        {"status": "unavailable", "reason": "fewer_than_two_common_supported_shots"}
    )
    assert "0/0" not in text
    assert "minimum 2" in text


def test_partial_pair_counts_stay_unspecified() -> None:
    assert (
        format_supported_population({"status": "conditional_only", "paired_n": 5})
        == "Common supported pairs: unspecified population."
    )


@pytest.mark.parametrize("call", ["scenario_context", "supported_population"])
def test_public_helpers_refuse_non_mapping_payload(call: str) -> None:
    """The two promoted helpers reject a non-Mapping rather than AttributeError."""
    with pytest.raises(TypeError):
        if call == "scenario_context":
            format_scenario_context(None, None, None)  # type: ignore[arg-type]
        else:
            format_supported_population(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "club_id"),
    [
        ("hole_distance_m", "seven_iron"),
        ("fairway_half_width_m", "driver"),
        ("green_radius_m", "seven_iron"),
    ],
)
def test_bool_distance_is_refused_not_misclassified(field: str, club_id: str) -> None:
    """A bool is an integer impostor: refuse it instead of rendering True/False."""
    scoring = {"status": "available", "club_id": club_id, field: True}
    with pytest.raises(TypeError):
        format_matched_course_scoring(scoring)
    with pytest.raises(TypeError):
        format_scenario_context(scoring, club_id, None)


def test_bool_pair_counts_are_refused() -> None:
    scoring = {
        "status": "unavailable",
        "reason": "fewer_than_two_common_supported_shots",
        "paired_n": True,
        "total_n": False,
    }
    with pytest.raises(TypeError):
        format_matched_course_scoring(scoring)
    with pytest.raises(TypeError):
        format_supported_population({**scoring, "status": "conditional_only"})


def test_overflowing_corridor_width_is_refused() -> None:
    """1e308 passes a finite check but 2 * width overflows to inf."""
    scoring = {
        "status": "available",
        "club_id": "driver",
        "fairway_half_width_m": 1e308,
    }
    with pytest.raises(ValueError):
        format_matched_course_scoring(scoring)
    with pytest.raises(ValueError):
        format_scenario_context({"fairway_half_width_m": 1e308}, "driver", None)


@pytest.mark.parametrize("target_x_m", [math.inf, -150.0])
def test_non_finite_or_negative_target_distance_is_refused(
    target_x_m: float,
) -> None:
    with pytest.raises(ValueError):
        format_matched_course_scoring(
            {"status": "available", "club_id": "seven_iron"}, target_x_m=target_x_m
        )


def test_bool_target_distance_is_refused() -> None:
    with pytest.raises(TypeError):
        format_matched_course_scoring(
            {"status": "available", "club_id": "seven_iron"}, target_x_m=True
        )


@pytest.mark.parametrize("field", ["hole_distance_m", "fairway_half_width_m"])
def test_negative_saved_distance_is_refused(field: str) -> None:
    scoring = {"status": "available", "club_id": "driver", field: -16.0}
    with pytest.raises(ValueError):
        format_matched_course_scoring(scoring)
    with pytest.raises(ValueError):
        format_scenario_context({field: -16.0}, "driver", None)


def test_negative_green_radius_is_refused() -> None:
    scoring = {"status": "available", "club_id": "seven_iron", "green_radius_m": -10.0}
    with pytest.raises(ValueError):
        format_matched_course_scoring(scoring)
    with pytest.raises(ValueError):
        format_scenario_context({"green_radius_m": -10.0}, "seven_iron", None)


@pytest.mark.parametrize(("paired_n", "total_n"), [(-5, -2), (10, 5)])
def test_invalid_pair_counts_are_refused(paired_n: int, total_n: int) -> None:
    scoring = {"status": "conditional_only", "paired_n": paired_n, "total_n": total_n}
    with pytest.raises(ValueError):
        format_supported_population(scoring)
    with pytest.raises(ValueError):
        format_matched_course_scoring(scoring)


def test_large_but_finite_geometry_still_renders() -> None:
    """The overflow guard must not refuse geometry that stays representable."""
    assert format_scenario_context(
        {"hole_distance_m": 420.0, "fairway_half_width_m": 1e300}, "driver", None
    ) == (
        "Scenario: Historical PGA tee shot on a flat hole with a fairway corridor "
        "(420 m hole, 2e+300 m fairway corridor)."
    )
