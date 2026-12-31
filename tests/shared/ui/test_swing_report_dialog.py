"""Swing report dialog (#12329): headless, view-model driven."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.shared.python.reporting.swing_report import (  # noqa: E402
    select_plots,
    validate_swing_report,
)
from src.shared.python.reporting.swing_report.exporter import (  # noqa: E402
    load_package,
)
from src.shared.python.reporting.swing_report.view_model import (  # noqa: E402
    ReportViewModel,
)
from src.shared.python.ui.swing_report_dialog import SwingReportDialog  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "swing_report" / "valid_full.json"
MODULES = (
    ROOT / "src/shared/python/ui/swing_report_dialog.py",
    ROOT / "src/shared/python/reporting/swing_report/view_model.py",
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def report():
    return validate_swing_report(json.loads(FIXTURE.read_text(encoding="utf-8")))


@pytest.fixture
def dialog(app, report, tmp_path):
    return SwingReportDialog(report, choose_directory=lambda _p: str(tmp_path / "out"))


def test_withheld_checkbox_disabled_with_visible_reason(dialog):
    box = dialog.plot_checkbox("face_angle_ts")
    assert not box.isEnabled()
    assert "Not Validated" in box.text()
    label = dialog.reason_label("face_angle_ts")
    assert label is not None and not label.isHidden()
    assert "Not validated" in label.text()


def test_advertised_plot_shows_uncertainty(dialog):
    label = dialog.reason_label("clubhead_speed_ts")
    assert label is not None
    assert "provisional_cross_engine_spread" in label.text()


def test_view_model_exposes_no_numeric_value_for_withheld(report):
    row = {r.plot_id: r for r in ReportViewModel(report).rows}["face_angle_ts"]
    assert not row.enabled
    for field in dataclasses.fields(row):
        value = getattr(row, field.name)
        assert not isinstance(value, (int, float)) or isinstance(value, bool)


def test_withheld_plot_cannot_be_selected(report):
    with pytest.raises(ValueError):
        ReportViewModel(report).set_custom_selection(["face_angle_ts"])


def test_plot_choice_preview_cancel_and_apply(dialog, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    file = tmp_path / "saved.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(file), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(file), ""))
    dialog.set_custom_selection(["clubhead_path"])
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    dialog.save_choices_button.click()
    assert json.loads(file.read_bytes())["plots"] == ["clubhead_path"]
    dialog.full_radio.setChecked(True)
    answer = QMessageBox.StandardButton.Cancel
    previews = []

    def show(box):
        previews.append(box.informativeText())
        assert box.defaultButton() == box.button(QMessageBox.StandardButton.Cancel)
        return answer

    monkeypatch.setattr(QMessageBox, "exec", show)
    dialog.load_choices_button.click()
    assert "Clubhead Path" in previews[0]
    assert dialog.full_radio.isChecked()
    answer = QMessageBox.StandardButton.Apply
    dialog.load_choices_button.click()
    assert dialog.custom_radio.isChecked()
    assert dialog.selected_plot_ids() == ("clubhead_path",)
    assert not (tmp_path / "out").exists()


def test_plot_choices_no_match_or_invalid_file_keeps_selection(
    dialog, tmp_path, monkeypatch
):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    file = tmp_path / "empty.json"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(file), ""))
    notices = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: notices.append(args[-1]))
    dialog.set_custom_selection(["clubhead_speed_ts"])
    for content in (
        "{}",
        '{"schema":"upstreamdrift.plot-choices.v1","plots":["face_angle_ts"]}',
    ):
        file.write_text(content)
        dialog.load_choices_button.click()
        assert dialog.selected_plot_ids() == ("clubhead_speed_ts",)
    assert len(notices) == 2
    assert "Face Angle" in notices[-1]


def test_plot_choice_buttons_leave_the_enter_key_with_export(dialog, app):
    """Qt gives Enter to the first button in the layout unless one is chosen."""
    dialog.show()
    app.processEvents()
    assert dialog.export_button.isDefault()
    assert not dialog.save_choices_button.isDefault()


def test_choice_picker_does_not_offer_an_overwrite_it_would_refuse(dialog, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog

    asked = []

    def choose(*args):
        asked.append(args)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    dialog.save_choices_button.click()
    assert asked[0][-1] == QFileDialog.Option.DontConfirmOverwrite


def test_full_selects_all_enabled(dialog):
    assert dialog.selected_plot_ids() == ("clubhead_speed_ts", "clubhead_path")
    assert dialog.plot_checkbox("clubhead_path").isChecked()
    assert not dialog.plot_checkbox("face_angle_ts").isChecked()


def test_custom_round_trips_selection(dialog):
    dialog.set_custom_selection(["clubhead_path"])
    assert dialog.selected_plot_ids() == ("clubhead_path",)
    assert dialog.plot_checkbox("clubhead_path").isChecked()
    assert not dialog.plot_checkbox("clubhead_speed_ts").isChecked()
    dialog.plot_checkbox("clubhead_speed_ts").setChecked(True)
    assert dialog.selected_plot_ids() == ("clubhead_speed_ts", "clubhead_path")
    dialog.full_radio.setChecked(True)
    dialog.custom_radio.setChecked(True)
    assert dialog.selected_plot_ids() == ("clubhead_speed_ts", "clubhead_path")


def test_empty_custom_selection_disables_export(dialog):
    dialog.set_custom_selection([])
    assert not dialog.export_button.isEnabled()


def test_export_calls_select_plots_and_round_trips(dialog, report, tmp_path):
    dialog.set_custom_selection(["clubhead_path"])
    assert dialog.export_selected()
    loaded = load_package(tmp_path / "out")
    assert loaded == select_plots(report, ["clubhead_path"]).report
    assert loaded.scope == "custom"


def test_cancelled_directory_exports_nothing(app, report):
    dlg = SwingReportDialog(report, choose_directory=lambda _p: "")
    assert not dlg.export_selected()


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_no_engine_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    forbidden = [n for n in names if "engine" in n.lower() or "physics" in n.lower()]
    assert forbidden == []


def test_handout_follows_selection_and_has_a_separate_signal(
    dialog, tmp_path, monkeypatch
):
    from PyQt6.QtWidgets import QFileDialog

    path = tmp_path / "sample.pdf"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), "PDF"))
    saved, packages = [], []
    dialog.handout_saved.connect(saved.append)
    dialog.exported.connect(packages.append)
    dialog.set_custom_selection([])
    assert not dialog.handout_button.isEnabled()
    dialog.plot_checkbox("clubhead_speed_ts").setChecked(True)
    dialog.handout_button.click()
    assert saved == [str(path)] and not packages
    assert path.read_bytes().startswith(b"%PDF")


def test_handout_cancel_and_write_error_are_not_success(dialog, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    warnings, saved = [], []
    dialog.handout_saved.connect(saved.append)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    dialog.handout_button.click()
    assert not warnings
    path = tmp_path / "missing" / "sample.pdf"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), "PDF"))
    dialog.handout_button.click()
    assert warnings and not saved


def test_handout_picker_does_not_offer_an_overwrite_it_would_refuse(
    dialog, monkeypatch
):
    from PyQt6.QtWidgets import QFileDialog

    asked = []

    def choose(*args):
        asked.append(args)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    dialog.handout_button.click()
    assert asked[0][-1] == QFileDialog.Option.DontConfirmOverwrite
