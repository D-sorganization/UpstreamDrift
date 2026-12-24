"""Headless matched-study result text (#17254): move parity with the GUI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.tools.shot_pattern_analysis.matched_result_text import (
    MatchedResultText,
    format_matched_course_scoring,
    format_scenario_context,
    format_supported_population,
    matched_result_text,
    read_matched_summary,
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
NOMINAL = {"face_deg": 1.25, "path_deg": -1.75, "speed_mps": 32.0, "residual_m": 0.012}
CLUB = {"club_id": "seven_iron", "loft_deg": 34.0, "lie_deg": 62.0, "shaft_lean_deg": 0}


def _summary() -> dict:
    return {
        "status": "completed",
        "config": {"club": CLUB, "target_x_m": None},
        "target_x_m": 180.0,
        "nominals": dict.fromkeys(("Straight", "Draw", "Fade"), NOMINAL),
        "summary": {
            name: {
                "total_n": 8,
                "supported_n": 7,
                "unsupported_reasons": {"a": 1},
                "realized_face_path_correlation": None if name == "Fade" else -0.42,
            }
            for name in ("Straight", "Draw", "Fade")
        },
        "course_scoring": IRON_SCORING,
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
            "x",
            {},
            "Model-conditional strokes gained: Invalid scoring payload format.",
        ),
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
        (
            {"status": "unavailable", "reason": "boom"},
            {},
            "Model-conditional strokes gained is unavailable for this "
            "configuration: boom.",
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


def test_scoring_conditional_iron_and_empty_available() -> None:
    iron = format_matched_course_scoring(
        IRON_SCORING, club_id="seven_iron", target_x_m=180.0
    )
    assert iron == (
        "Scenario: Test approach (150.0 m fairway start, 10 m green radius).\n"
        "Common supported pairs: 5/8 (conditional on common supported indices only; "
        "full population unavailable due to unsupported terminal lies).\n"
        "Mean Strokes Gained: unavailable.\n"
        "Paired Difference vs. Straight (95% Monte Carlo Interval): unavailable.\n"
        + CAVEAT
    )
    empty = format_matched_course_scoring({"status": "available"})
    assert empty.splitlines()[:2] == [
        "Scenario: Historical PGA approach to a centered circular green with rough "
        "outside.",
        "Common supported pairs: unspecified population.",
    ]


def test_supported_population_all_samples_and_bool_rejected() -> None:
    full = {"status": "available", "paired_n": 8, "total_n": 8}
    assert format_supported_population(full) == (
        "Common supported pairs: 8/8 (all samples)."
    )
    bad = {"paired_n": True, "total_n": 8}
    assert format_supported_population(bad).endswith("unspecified population.")


def test_matched_result_text_full_summary_characterization(tmp_path: Path) -> None:
    out = matched_result_text(_summary(), tmp_path)
    assert isinstance(out, MatchedResultText)
    row = (
        "+1.25°/-1.75°; 71.6 mph; 34.00° loft; 0.012 m residual; 7/8 supported; "
        "empirical face/path ρ={rho}; unsupported={{'a': 1}}"
    )
    assert out.result == (
        "Target: 180.0 m (matched within this lean setting). Solved nominal "
        "deliveries (face/path; club speed; delivered loft; residual):\n"
        f"Straight: {row.format(rho='-0.420')}\n"
        f"Draw: {row.format(rho='-0.420')}\n"
        f"Fade: {row.format(rho='unavailable')}\n"
        f"Results saved in {tmp_path}"
    )
    assert out.status == (
        "Matched study complete. Density is conditional on supported airborne shots "
        "where any attempts were unsupported."
    )
    assert out.scoring == format_matched_course_scoring(
        IRON_SCORING, club_id="seven_iron", target_x_m=180.0
    )
    assert out.available is True


def test_matched_result_text_unavailable_minimal(tmp_path: Path) -> None:
    out = matched_result_text({"status": "unavailable"}, tmp_path)
    assert out.available is False
    assert out.result == (
        "No matched density was generated because the nominal setup is unavailable. "
        f"Reason: unspecified. Results saved in {tmp_path}"
    )
    assert out.status == (
        "Study completed with unavailable nominal geometry; no endpoint figures "
        "were fabricated."
    )
    assert out.scoring == (
        "Model-conditional strokes gained is unavailable because the nominal "
        "delivery could not be solved."
    )


def test_read_matched_summary_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
    assert read_matched_summary(tmp_path) == _summary()


def test_matched_result_text_rejects_non_mapping(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="summary"):
        matched_result_text([], tmp_path)  # type: ignore[arg-type]
