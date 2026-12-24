"""B3. Freeze the existing presenter against recorded analysis reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.shot_pattern_analysis.gui import MainWidget  # noqa: E402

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
    """Replay existing reports plus controlled missing-score and approach-key variants."""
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
        # Single runs write this key; dropping status and scenario pins the defaults.
        scoring = report.pop("course_scoring")
        report["approach_scoring"] = {
            key: scoring[key] for key in ("patterns", "paired_benefit_vs_straight")
        }
    return report


def test_missing_recording_cannot_fall_back_to_driver() -> None:
    """A missing report must never silently reuse another club's output."""
    with pytest.raises(FileNotFoundError):
        recorded_summary("missing_club_recording")


def capture(widget: MainWidget, case: str, output: Path) -> dict[str, Any]:
    """Read displayed text, without recomputing or rounding any statistic."""
    widget._completed({"summary": recorded_summary(case), "output_dir": output})
    table = widget.summary_table
    headers = []
    for column in range(table.columnCount()):
        header = table.horizontalHeaderItem(column)
        assert header is not None
        headers.append(header.text())
    rows = []
    for row in range(table.rowCount()):
        cells = []
        for column in range(table.columnCount()):
            item = table.item(row, column)
            assert item is not None
            cells.append(item.text())
        rows.append(cells)
    return {
        "headers": headers,
        "rows": rows,
        "scoring": widget.scoring_label.text(),
    }


def test_recorded_summaries_match_desktop_output(qtbot: QtBot, tmp_path: Path) -> None:
    """Exercise repeated completions, including clearing stale scoring text."""
    widget = MainWidget()
    qtbot.addWidget(widget)
    try:
        actual = {case: capture(widget, case, tmp_path) for case in CASES}
        assert actual == json.loads(GOLDEN.read_text(encoding="utf-8"))
    finally:
        assert widget.cleanup()
        widget.close()
