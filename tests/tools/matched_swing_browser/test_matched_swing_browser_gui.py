"""Headless PyQt6 GUI tests for Matched Swing Browser (MS-80, #10353).

Validates:
- Headless widget creation with the committed production ledger (>= 40 rows).
- Interactive filtering by engine, capture, lane, verdict, and search text.
- Selecting a run updates five metrics, physical gates, and acceptance badge.
- QMovie initialization and playback for rows with visual GIF artifacts.
- Action buttons enable/disable based on artifact availability.
- Journey test: open browser -> select committed driver run -> verify GIF playback -> open in viewer -> receipt badge (folded in from #10360).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6", reason="Matched Swing Browser requires PyQt6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.tools.matched_swing_browser.gui import (  # noqa: E402
    MatchedSwingBrowserWidget,
    MatchedSwingBrowserWindow,
)
from src.tools.matched_swing_browser.model import (  # noqa: E402
    MatchedSwingBrowserModel,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_APP: QApplication | None = None


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QApplication:
    """Module/session level persistent QApplication to avoid recreation crashes."""
    global _APP
    if _APP is None:
        inst = QApplication.instance()
        _APP = inst if isinstance(inst, QApplication) else QApplication(sys.argv[:1])
    return _APP


@pytest.fixture
def widget(qapp: QApplication) -> Generator[MatchedSwingBrowserWidget, None, None]:
    """Instantiate a MatchedSwingBrowserWidget backed by the committed ledger."""
    w = MatchedSwingBrowserWidget()
    yield w
    w.cleanup()


class TestMatchedSwingBrowserWidget:
    def test_widget_builds_and_populates_production_ledger(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        assert widget.table is not None
        # Must list at least 40 rows per acceptance criteria (production ledger)
        assert widget.table.rowCount() >= 40
        assert widget.total_runs_count >= 40

    def test_filter_by_engine_updates_table(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        initial_count = widget.table.rowCount()
        assert initial_count >= 40

        # Select 'drake' in engine combo
        idx = widget.engine_combo.findText("drake")
        assert idx >= 0
        widget.engine_combo.setCurrentIndex(idx)

        filtered_count = widget.table.rowCount()
        assert 0 < filtered_count < initial_count

        # All displayed rows must have engine 'drake'
        for r in range(filtered_count):
            item = widget.table.item(r, 0)
            assert item is not None
            assert item.text().lower() == "drake"

    def test_search_text_filters_table(self, widget: MatchedSwingBrowserWidget) -> None:
        widget.search_input.setText("driver_g1_drake")
        filtered_count = widget.table.rowCount()
        assert filtered_count >= 1
        for r in range(filtered_count):
            item = widget.table.item(r, 6)  # receipt path column
            assert item is not None
            assert "driver_g1_drake" in item.text()

    def test_reset_filters_restores_all_rows(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        initial_count = widget.table.rowCount()
        widget.engine_combo.setCurrentIndex(1)
        assert widget.table.rowCount() < initial_count

        widget.reset_button.click()
        assert widget.table.rowCount() == initial_count

    def test_filter_replacing_the_first_row_refreshes_the_details(
        self, qapp: QApplication, tmp_path: Path
    ) -> None:
        """A filtered-in first row must not keep the previous run's details."""
        template = MatchedSwingBrowserModel().load_ledger()[0]
        rows = []
        minimal_gif = (
            b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff"
            b"!\xf9\x04\x00\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00"
            b"\x00\x02\x02D\x01\x00;"
        )
        for name, rmse in (("first", 0.010), ("second", 0.020)):
            (tmp_path / f"{name}.gif").write_bytes(minimal_gif)
            rows.append(
                template.model_copy(
                    update={
                        "receipt_path": f"{name}.json",
                        "metrics": template.metrics.model_copy(
                            update={"whole_marker_rmse_m": rmse}
                        ),
                        "artefacts": template.artefacts.model_copy(
                            update={"gif": f"{name}.gif"}
                        ),
                    }
                )
            )
        model = MatchedSwingBrowserModel(tmp_path)
        with patch.object(model, "load_ledger", return_value=rows):
            browser = MatchedSwingBrowserWidget(model=model)
        try:
            assert browser.movie is not None
            assert Path(browser.movie.fileName()).name == "first.gif"
            assert browser.whole_rmse_val.text() == model.format_metric(0.010, "mm")

            browser.search_input.setText("second")

            assert browser.table.rowCount() == 1
            assert browser.whole_rmse_val.text() == model.format_metric(0.020, "mm")
            assert browser.movie is not None
            assert Path(browser.movie.fileName()).name == "second.gif"
        finally:
            browser.cleanup()

    def test_row_selection_displays_metrics_and_badge(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        # Find a row with driver_g1_drake
        target_row = -1
        for r in range(widget.table.rowCount()):
            path_item = widget.table.item(r, 6)
            if path_item and "driver_g1_drake" in path_item.text():
                target_row = r
                break

        assert target_row >= 0
        widget.table.selectRow(target_row)

        # Acceptance badge should display acceptance status (REJECTED)
        assert "REJECTED" in widget.badge_label.text().upper()

        # Metrics panel should display formatted numbers
        whole_text = widget.whole_rmse_val.text()
        assert "mm" in whole_text or whole_text != "—"

    def test_gif_player_starts_on_row_with_gif(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        target_row = -1
        for r in range(widget.table.rowCount()):
            path_item = widget.table.item(r, 6)
            if path_item and "driver_g1_drake" in path_item.text():
                target_row = r
                break

        assert target_row >= 0
        widget.table.selectRow(target_row)

        assert widget.movie is not None
        assert isinstance(widget.movie, QtGui.QMovie)
        assert widget.movie.state() == QtGui.QMovie.MovieState.Running

    @pytest.mark.parametrize("data", [b"not a GIF", b"GIF89a"])
    def test_corrupt_playback_stops_without_retry(
        self,
        widget: MatchedSwingBrowserWidget,
        tmp_path: Path,
        qapp: QApplication,
        data: bytes,
    ) -> None:
        path = tmp_path / "broken.gif"
        path.write_bytes(data)
        start = QtGui.QMovie.start
        attempts = 0

        def bounded_start(movie: QtGui.QMovie) -> None:
            # Let Qt emit its real error and finished signals. Count recursion
            # without allowing a second decode to overflow the native stack.
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                start(movie)

        row = widget._all_rows[0]
        with (
            patch.object(widget._model, "resolve_artifact_path", return_value=path),
            patch.object(QtGui.QMovie, "start", bounded_start),
        ):
            widget._load_gif_artifact(row)
            for _ in range(3):
                qapp.processEvents()
            assert attempts <= 1
            assert widget.movie is None
            assert "No visual playback" in widget._gif_lbl.text()
            for button in (widget._play_btn, widget._pause_btn, widget._restart_btn):
                assert not button.isEnabled()

    def test_finished_playback_defers_restart_and_ignores_stale_signals(
        self, widget: MatchedSwingBrowserWidget, qapp: QApplication
    ) -> None:
        movie = widget.movie
        assert movie is not None
        movie.stop()
        movie.finished.emit()
        assert movie.state() == QtGui.QMovie.MovieState.NotRunning
        qapp.processEvents()
        assert movie.state() == QtGui.QMovie.MovieState.Running

        movie.stop()
        movie.finished.emit()
        assert widget._selected_row is not None
        widget._load_gif_artifact(widget._selected_row)
        replacement = widget.movie
        assert replacement is not None and replacement is not movie
        movie.error.emit(QtGui.QImageReader.ImageReaderError.InvalidDataError)
        qapp.processEvents()
        assert movie.state() == QtGui.QMovie.MovieState.NotRunning
        assert widget.movie is replacement
        replacement.error.emit(QtGui.QImageReader.ImageReaderError.InvalidDataError)
        replacement.finished.emit()
        qapp.processEvents()
        assert widget.movie is None
        assert not widget._play_btn.isEnabled()

    def test_action_buttons_state(self, widget: MatchedSwingBrowserWidget) -> None:
        target_row = -1
        for r in range(widget.table.rowCount()):
            path_item = widget.table.item(r, 6)
            if path_item and "driver_g1_drake" in path_item.text():
                target_row = r
                break

        assert target_row >= 0
        widget.table.selectRow(target_row)

        # driver_g1_drake has candidate.npz, so viewer buttons must be enabled
        assert widget.open_viewer_btn.isEnabled()
        assert widget.open_native_btn.isEnabled()
        assert widget.open_parity_btn.isEnabled()
        assert widget.export_video_button.isEnabled()
        assert widget.export_report_button.isEnabled()

    def test_export_buttons_trigger_export_dialogs(
        self, widget: MatchedSwingBrowserWidget, tmp_path: Path
    ) -> None:
        target_row = -1
        for r in range(widget.table.rowCount()):
            path_item = widget.table.item(r, 6)
            if path_item and "driver_g1_drake" in path_item.text():
                target_row = r
                break
        assert target_row >= 0
        widget.table.selectRow(target_row)

        out_gif = tmp_path / "browser_export.gif"
        out_md = tmp_path / "browser_report.md"

        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(out_gif), "GIF"),
        ):
            with patch("PyQt6.QtWidgets.QMessageBox.information") as mock_info:
                widget.export_video_button.click()
                assert mock_info.called
                assert out_gif.is_file()

        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(out_md), "Markdown"),
        ):
            with patch("PyQt6.QtWidgets.QMessageBox.information") as mock_info:
                widget.export_report_button.click()
                assert mock_info.called
                assert out_md.is_file()


class TestJourneyHeadless:
    """Journey test: open Results Browser -> select driver run -> GIF plays -> open in viewer -> receipt badge."""

    def test_results_browser_journey(self, qapp: QApplication) -> None:
        window = MatchedSwingBrowserWindow()
        widget = window.widget

        try:
            assert widget.table.rowCount() >= 40

            # 1. Pick committed driver run
            target_row = -1
            for r in range(widget.table.rowCount()):
                path_item = widget.table.item(r, 6)
                if path_item and "driver_g1_drake" in path_item.text():
                    target_row = r
                    break
            assert target_row >= 0
            widget.table.selectRow(target_row)

            # 2. Verify GIF plays
            assert widget.movie is not None
            assert widget.movie.isValid()

            # 3. Verify receipt badge
            assert "REJECTED" in widget.badge_label.text().upper()

            # 4. Open in Tour Matching Viewer mock
            with patch(
                "src.tools.tour_matching_viewer.gui.TourMatchingViewerWindow"
            ) as mock_tmv:
                widget.open_viewer_btn.click()
                assert mock_tmv.called
        finally:
            window.close()


class TestOutputPolicyPanel:
    """Each displayed golf output carries its policy status (#10382, MS-108)."""

    def test_panel_lists_every_output_with_a_badge(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        labels = widget.output_status_labels
        assert {"face_angle", "clubhead_speed", "joint_loads"} <= set(labels)
        for label in labels.values():
            assert label.text()
            assert label.toolTip()

    def test_withheld_output_is_never_a_plain_number(
        self, widget: MatchedSwingBrowserWidget
    ) -> None:
        widget.apply_output_policy({"outputs": []})
        face = widget.output_status_labels["face_angle"]
        assert "UNAVAILABLE" in face.text()
        widget.apply_output_policy(None)
        assert "UNAVAILABLE" in widget.output_status_labels["face_angle"].text()
