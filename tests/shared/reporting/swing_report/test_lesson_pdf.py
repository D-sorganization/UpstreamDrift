"""The lesson PDF projects selected plots only, never the full report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.reporting.swing_report import validate_swing_report
from src.shared.python.reporting.swing_report.cli import main
from src.shared.python.reporting.swing_report.view_model import (
    MODE_CUSTOM,
    ReportViewModel,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
FIXTURE = Path(__file__).resolve().parents[3] / "fixtures/swing_report/valid_full.json"


def _model(doc, *ids):
    model = ReportViewModel(validate_swing_report(doc))
    if ids:
        model.set_mode(MODE_CUSTOM)
        model.set_custom_selection(ids)
    return model


def test_explicit_choice_is_the_only_page_and_has_no_extra_files(valid_full, tmp_path):
    reader = pytest.importorskip("pypdf").PdfReader
    valid_full["plots"][1]["title"] = "private-title"
    valid_full["report_id"] = "private-report"
    out = tmp_path / "lesson.pdf"
    model = _model(valid_full, "clubhead_path")
    assert model.export_handout(out) == 1
    pdf = reader(out)
    assert len(pdf.pages) == 1
    assert not pdf.attachments
    text = pdf.pages[0].extract_text()
    assert "Clubhead Position" in text and "X" in text
    assert "Provisional" in text and "Practice" in text
    for token in (
        "Speed",
        "Drake",
        "drake",
        "Face Angle",
        "private-",
        "cap-anon",
        "run-mujoco",
    ):
        assert token not in text + str(pdf.metadata)


def test_full_is_limited_to_the_reviewed_rows(valid_full, tmp_path):
    output = tmp_path / "sheet.pdf"
    assert _model(valid_full).export_handout(output) == 2
    assert output.read_bytes().startswith(b"%PDF")
    assert list(tmp_path.iterdir()) == [output]


def test_unselected_quantities_cannot_change_a_page(valid_full, tmp_path):
    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    _model(valid_full, "clubhead_path").export_handout(first)
    valid_full["quantities"][0]["series"][0]["values"][0] = 87654
    _model(valid_full, "clubhead_path").export_handout(second)
    assert first.read_bytes() == second.read_bytes()


def test_native_samples_and_null_gap_survive_the_graph(valid_full):
    from src.shared.python.reporting.swing_report.lesson_pdf import lesson_figure

    quantity = valid_full["quantities"][0]
    for series in quantity["series"]:
        series["time_s"] = [-0.1, -0.07, 0.03]
        series["values"] = [8.0, None, 6.0]
    quantity["uncertainty"].update(lower=[7.0, 0.0, 5.0], upper=[8.0, 0.0, 6.0])
    report = validate_swing_report(valid_full)
    figure = lesson_figure(report.quantities[0], 1, 1)
    values, bounds = figure.axes
    np.testing.assert_allclose(values.lines[0].get_xdata(), [-0.1, -0.07, 0.03])
    np.testing.assert_allclose(values.lines[0].get_ydata(), [8, np.nan, 6])
    assert values.lines[0].get_marker() != values.lines[1].get_marker()
    assert values.lines[0].get_linestyle() != values.lines[1].get_linestyle()
    for line in bounds.lines:
        assert np.isnan(line.get_ydata()[1])
    assert not any("outside" in label.get_text() for label in figure.texts)


def test_bounds_do_not_masquerade_as_target_or_confidence_band(valid_full):
    from src.shared.python.reporting.swing_report.lesson_pdf import lesson_figure

    figure = lesson_figure(validate_swing_report(valid_full).quantities[0], 1, 1)
    assert len(figure.axes) == 2
    assert any("outside" in label.get_text() for label in figure.texts)


@pytest.mark.parametrize("case", ["clock", "empty", "axis", "unsupported", "frame"])
def test_incompatible_inputs_never_leave_partial_pages(case, valid_full, tmp_path):
    speed, position = valid_full["quantities"][:2]
    if case == "clock":
        speed["series"][1]["time_s"][1] = 0.012
    elif case == "empty":
        position["series"][0]["values"] = [None] * 3
    elif case == "axis":
        position["series"][0]["channel"] = "private-label"
    elif case == "unsupported":
        valid_full["plots"][1]["kind"] = "bar"
    else:
        position["series"][0]["frame"] = valid_full["plots"][1]["frame"] = "body"
    model = _model(valid_full)
    path = tmp_path / "result.pdf"
    with pytest.raises(ValueError):
        model.export_handout(path)
    assert not path.exists()


def test_never_replace_an_existing_file(valid_full, tmp_path):
    path = tmp_path / "lesson.pdf"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        _model(valid_full).export_handout(path)
    assert path.read_bytes() == b"original"


def test_empty_selection_refused(valid_full, tmp_path):
    model = _model(valid_full)
    model.set_mode(MODE_CUSTOM)
    model.set_custom_selection([])
    with pytest.raises(ValueError, match="select"):
        model.export_handout(tmp_path / "lesson.pdf")


def test_cli_uses_the_same_eligibility_and_save_rules(tmp_path):
    path = tmp_path / "one.pdf"
    command = ["handout", "--report", str(FIXTURE), "--out", str(path), "--plot"]
    assert main([*command, "face_angle_ts"]) == 1
    assert not path.exists()
    assert main([*command, "clubhead_speed_ts"]) == 0
    assert main([*command, "clubhead_path"]) == 2


def test_scalar_scatter_does_not_invent_a_spatial_path(valid_full):
    from src.shared.python.reporting.swing_report.lesson_pdf import lesson_figure

    quantity = validate_swing_report(valid_full).quantities[1]
    values = lesson_figure(quantity, 1, 1, scatter=True).axes[0]
    assert values.lines[0].get_linestyle() == "None"
    assert values.lines[0].get_markevery() is None
    assert values.get_ylabel() == "X position (m)"


def test_cli_help_lists_the_command_and_counts_a_single_page(tmp_path, capsys):
    path = tmp_path / "one.pdf"
    command = ["handout", "--report", str(FIXTURE), "--out", str(path), "--plot"]
    assert main([*command, "clubhead_speed_ts"]) == 0
    assert "Saved 1 page." in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "swing_report handout" in capsys.readouterr().out
