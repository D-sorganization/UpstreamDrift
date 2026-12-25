"""Headless summary presenter (#17262): exact parity with frozen desktop output."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.tools.shot_pattern_analysis.summary_presenter import build_summary_presentation

pytestmark = pytest.mark.unit

HERE = Path(__file__).parent
GOLDEN = HERE / "fixtures" / "summary_display.json"
REPORTS = HERE.parents[2] / "docs/research/shot_pattern_analysis/corrected_results"
CASES = (
    "driver_fixed_loft_sd1_scale1",
    "seven_iron_fixed_loft_sd1_scale1",
    "pitching_wedge_shaft_rotation_sd2_scale2",
    "unavailable",
    "approach_scoring_defaults",
)


def recorded_summary(case: str) -> dict[str, Any]:
    """Replay the B3 recorded reports and controlled variants (no Qt)."""
    source = case if (REPORTS / case).is_dir() else CASES[0]
    report: dict[str, Any] = json.loads(
        (REPORTS / source / "summary.json").read_text(encoding="utf-8")
    )
    if case == "unavailable":
        report["course_scoring"] = {
            "status": "unavailable",
            "reason": "unsupported target geometry",
        }
    if case == "approach_scoring_defaults":
        scoring = report.pop("course_scoring")
        report["approach_scoring"] = {
            key: scoring[key] for key in ("patterns", "paired_benefit_vs_straight")
        }
    return report


def _synthetic() -> dict[str, Any]:
    fields = {
        "aimed_lateral_sd_m": 1.2,
        "aimed_target_hit_fraction": 0.5,
        "aimed_target_rmse_m": 2.0,
        "mean_carry_m": 100.0,
    }
    return {
        "config": {"loft_deg": 24.0},
        "patterns": {name: dict(fields) for name in ("Straight", "Draw", "Fade")},
        "course_scoring": {
            "status": "available",
            "scenario": "test scenario",
            "patterns": {
                name: {"mean_strokes_gained": 0.25}
                for name in ("Straight", "Draw", "Fade")
            },
            "paired_benefit_vs_straight": {
                "Draw": {"estimate": 0.01, "lower_95": -0.01, "upper_95": 0.03},
                "Fade": {"estimate": -0.02, "lower_95": -0.04, "upper_95": 0.0},
            },
        },
    }


def test_recorded_summaries_match_frozen_desktop_output_without_qt() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for case in CASES:
        shown = build_summary_presentation(recorded_summary(case))
        assert list(shown.headers) == golden[case]["headers"]
        assert [list(row) for row in shown.rows] == golden[case]["rows"]
        assert shown.scoring_text == golden[case]["scoring"]


def test_synthetic_rows_and_intervals_exact() -> None:
    shown = build_summary_presentation(_synthetic())
    assert shown.rows[0] == (
        "Straight",
        "24.0°",
        "1.20 m",
        "50.0%",
        "2.00 m",
        "100.0 m",
        "+0.250",
    )
    assert shown.scoring_text == (
        "Model-Conditional Strokes Gained: test scenario. It Is Not a "
        "Player-Score Prediction. Paired Difference vs. Straight (95% Monte "
        "Carlo Interval): Draw: +0.010 [-0.010, +0.030] strokes; "
        "Fade: -0.020 [-0.040, +0.000] strokes."
    )


def test_missing_scoring_field_renders_unavailable_but_present_field_formats() -> None:
    summary = _synthetic()
    del summary["patterns"]["Draw"]["mean_carry_m"]
    shown = build_summary_presentation(summary)
    assert shown.rows[1][5] == "Unavailable"
    assert shown.rows[1][6] == "+0.250"


def test_falsy_course_scoring_falls_back_to_approach_scoring() -> None:
    summary = _synthetic()
    approach = copy.deepcopy(summary.pop("course_scoring"))
    del approach["status"]
    del approach["scenario"]
    summary["course_scoring"] = {}
    summary["approach_scoring"] = approach
    shown = build_summary_presentation(summary)
    assert "Historical Tour Course Scoring Hypothesis" in shown.scoring_text
    assert shown.rows[0][6] == "+0.250"


def test_unavailable_scoring_without_reason_uses_default_reason() -> None:
    summary = _synthetic()
    summary["course_scoring"] = {"status": "unavailable"}
    shown = build_summary_presentation(summary)
    assert shown.scoring_text == (
        "Model-Conditional Strokes Gained Is Unavailable for This "
        "Configuration: unsupported target geometry"
    )
    assert all(row[6] == "Unavailable" for row in shown.rows)


def test_module_imports_and_renders_without_pyqt6() -> None:
    code = (
        "import sys; sys.modules['PyQt6'] = None; "
        "from src.tools.shot_pattern_analysis.summary_presenter import "
        "build_summary_presentation; "
        "shown = build_summary_presentation({'config': {'loft_deg': 10.0}, "
        "'patterns': {'Straight': {}, 'Draw': {}, 'Fade': {}}, "
        "'course_scoring': {'status': 'unavailable', 'reason': 'x'}}); "
        "assert shown.rows[0][2] == 'Unavailable'; "
        "assert not any(m.startswith('PyQt6.') for m in sys.modules)"
    )
    root = Path(__file__).resolve().parents[3]
    tools_src = root / "vendor" / "ud-tools" / "src"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            (str(root), str(tools_src), str(tools_src / "shared" / "python"))
        ),
    }
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=root,
        env=env,
    )
    assert done.returncode == 0, done.stderr


def test_gui_consumes_presenter_without_inline_copy() -> None:
    gui_source = (HERE.parents[2] / "src/tools/shot_pattern_analysis/gui.py").read_text(
        encoding="utf-8"
    )
    assert "build_summary_presentation(result[" in gui_source
    assert "aimed_lateral_sd_m" not in gui_source
    assert "paired_benefit_vs_straight" not in gui_source


def test_summary_must_be_mapping() -> None:
    with pytest.raises(TypeError, match="summary must be a Mapping"):
        build_summary_presentation([("config", {})])  # type: ignore[arg-type]


_DELETE = object()
_D = "course_scoring.paired_benefit_vs_straight.Draw"


@pytest.mark.parametrize(
    ("path", "value", "error", "match"),
    [
        ("patterns", _DELETE, ValueError, "summary.patterns is missing"),
        ("config", _DELETE, ValueError, "summary.config is missing"),
        ("config.loft_deg", True, TypeError, "not bool"),
        ("config.loft_deg", math.nan, ValueError, "must be finite"),
        ("config.loft_deg", math.inf, ValueError, "must be finite"),
        ("config.loft_deg", "24.0", TypeError, "must be a real number"),
        ("patterns.Straight", [1], TypeError, "patterns.Straight"),
        ("patterns.Draw.aimed_lateral_sd_m", False, TypeError, "not bool"),
        ("patterns.Draw.mean_carry_m", math.inf, ValueError, "must be finite"),
        ("patterns.Draw.mean_carry_m", "far", TypeError, "must be a real number"),
        ("course_scoring", "available", TypeError, "must be a Mapping"),
        ("course_scoring.patterns", _DELETE, ValueError, "patterns is missing"),
        ("course_scoring.patterns.Fade", _DELETE, ValueError, "Fade is missing"),
        (
            "course_scoring.paired_benefit_vs_straight",
            _DELETE,
            ValueError,
            "is missing",
        ),
        (f"{_D}.lower_95", 0.05, ValueError, "must not exceed upper_95"),
        (f"{_D}.estimate", math.nan, ValueError, "estimate must be finite"),
        ("course_scoring.scenario", 3.5, TypeError, "scenario must be a string"),
    ],
)
def test_contract_refusals(path, value, error, match) -> None:  # noqa: ANN001
    root: Any = _synthetic()
    keys = path.split(".")
    node = root
    for key in keys[:-1]:
        node = node[key]
    if value is _DELETE:
        del node[keys[-1]]
    else:
        node[keys[-1]] = value
    with pytest.raises(error, match=match):
        build_summary_presentation(root)
