"""PyQt6 GUI for the Matched Swing Results Browser (MS-80, #10353).

Provides dual-pane browsing of matched swing runs:
- Left pane: filterable table of runs from ``reports/matched_swing_ledger.json``.
- Right pane: receipt summary, five metrics, physical gates, GIF player (QMovie),
  and launcher buttons (Tour Matching Viewer, Native Viewer MS-83, Parity Report).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.motion_matching.ledger_schema import LedgerRow
from src.shared.python.motion_matching.video_frame_source import (
    video_source_blocker,
)
from src.tools.matched_swing_browser.model import (
    MatchedSwingBrowserModel,
    MatchedSwingFilter,
)
from src.tools.matched_swing_browser.output_status import build_output_status_rows
from src.tools.matched_swing_browser.review_layout import (
    AuditField,
    DetailScroll,
    PlaybackView,
)

logger = get_logger(__name__)

__all__ = [
    "MatchedSwingBrowserWidget",
    "MatchedSwingBrowserWindow",
]


class MatchedSwingBrowserWidget(QWidget):
    """Dual-pane desktop widget for browsing matched-swing execution ledger."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        model: MatchedSwingBrowserModel | None = None,
        ledger_path: Path | str | None = None,
    ) -> None:
        """Build the widget and its playback state."""
        super().__init__(parent)
        self._model = model or MatchedSwingBrowserModel()
        self._ledger_path = ledger_path
        self._all_rows: list[LedgerRow] = []
        self._current_filtered_rows: list[LedgerRow] = []
        self._selected_row: LedgerRow | None = None
        self._movie: QtGui.QMovie | None = None

        self._init_ui()
        self.reload_ledger()

    @property
    def table(self) -> QTableWidget:
        """Return the runs table."""
        return self._table

    @property
    def total_runs_count(self) -> int:
        """Return how many ledger rows are loaded."""
        return len(self._all_rows)

    @property
    def engine_combo(self) -> QComboBox:
        """Return the engine filter combo."""
        return self._engine_combo

    @property
    def search_input(self) -> QLineEdit:
        """Return the search field."""
        return self._search_input

    @property
    def reset_button(self) -> QPushButton:
        """Return the filter reset button."""
        return self._reset_btn

    @property
    def badge_label(self) -> QLabel:
        """Return the acceptance badge label."""
        return self._badge_lbl

    @property
    def whole_rmse_val(self) -> QLabel:
        """Return the whole-swing RMSE label."""
        return self._whole_rmse_lbl

    @property
    def output_status_labels(self) -> dict[str, QLabel]:
        """Return the per-output status labels."""
        return self._output_status_lbls

    @property
    def movie(self) -> QtGui.QMovie | None:
        """Return the GIF movie, if one is loaded."""
        return self._movie

    @property
    def open_viewer_btn(self) -> QPushButton:
        """Return the tour-matching viewer button."""
        return self._open_tmv_btn

    @property
    def open_native_btn(self) -> QPushButton:
        """Return the native viewer button."""
        return self._open_native_btn

    @property
    def open_parity_btn(self) -> QPushButton:
        """Return the parity report button."""
        return self._open_parity_btn

    @property
    def export_video_button(self) -> QPushButton:
        """Return the video export button."""
        return self._export_video_btn

    @property
    def export_report_button(self) -> QPushButton:
        """Return the report export button."""
        return self._export_report_btn

    def _init_ui(self) -> None:
        """Build the filter pane and the detail pane."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        layout.addWidget(splitter)

        left_widget = self._create_left_panel()
        right_widget = self._create_right_panel()

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 4)

    def _create_left_panel(self) -> QWidget:
        """Build the ledger table pane."""
        panel = QWidget(self)
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(6)

        filter_group = self._create_filter_group()
        vbox.addWidget(filter_group)

        self._table = QTableWidget(panel)
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            [
                "Engine",
                "Capture",
                "Lane",
                "Horizon",
                "Whole RMSE",
                "Verdict",
                "Receipt Path",
            ]
        )
        header = self._table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setStretchLastSection(True)
        self._table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self._table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        vbox.addWidget(self._table, stretch=1)

        self._count_lbl = QLabel("Showing 0 runs", panel)
        vbox.addWidget(self._count_lbl)
        return panel

    def _create_filter_group(self) -> QGroupBox:
        """Build the engine and search filters."""
        group = QGroupBox("Filter Runs", self)
        grid = QtWidgets.QGridLayout(group)
        grid.setSpacing(4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)

        def add_filter(label: str, row: int, column: int) -> QComboBox:
            # Let each label move above its field when the text no longer fits.
            field = QComboBox(group)
            pair = QtWidgets.QFormLayout()
            pair.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
            pair.setFieldGrowthPolicy(
                QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
            pair.addRow(label, field)
            grid.addLayout(pair, row, column, 1, 2)
            return field

        self._engine_combo = add_filter("Engine:", 0, 0)
        self._capture_combo = add_filter("Capture:", 0, 2)
        self._lane_combo = add_filter("Lane:", 1, 0)
        self._verdict_combo = add_filter("Verdict:", 1, 2)
        self._verdict_combo.addItems(["All", "PASSED", "REJECTED", "UNCLASSIFIED"])
        for field in (
            self._engine_combo,
            self._capture_combo,
            self._lane_combo,
            self._verdict_combo,
        ):
            field.currentIndexChanged.connect(self._apply_filters)

        grid.addWidget(QLabel("Search:"), 2, 0)
        self._search_input = QLineEdit(group)
        self._search_input.setPlaceholderText("Filter by path, sha, reason...")
        self._search_input.textChanged.connect(self._apply_filters)
        grid.addWidget(self._search_input, 2, 1, 1, 2)

        self._reset_btn = QPushButton("Reset", group)
        self._reset_btn.clicked.connect(self._on_reset_filters)
        grid.addWidget(self._reset_btn, 2, 3)
        return group

    def _create_right_panel(self) -> QWidget:
        """Build the detail pane."""
        scroll = DetailScroll(self)
        scroll.setWidgetResizable(True)
        container = QWidget()
        scroll.setWidget(container)

        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(8)

        # Header: Path, Badge, Meta
        vbox.addWidget(self._create_header_card())
        # Standard Metrics
        vbox.addWidget(scroll.adaptive(self._create_metrics_card(), 2))
        # Output policy status (#10382)
        vbox.addWidget(self._create_output_policy_card())
        # Physical Gates
        vbox.addWidget(self._create_gates_card())
        # Visual Playback
        vbox.addWidget(self._create_playback_card())
        # Action Buttons
        vbox.addWidget(scroll.adaptive(self._create_actions_card(), 1))
        vbox.addStretch(1)
        return scroll

    def _create_header_card(self) -> QWidget:
        """Build the selected-run header."""
        card = QGroupBox("Run Summary", self)
        vbox = QVBoxLayout(card)
        vbox.setSpacing(4)

        top_row = QHBoxLayout()
        self._receipt_path_lbl = AuditField(
            "Receipt path", "Select a run to view details", card
        )
        self._receipt_path_lbl.setObjectName("receiptPath")
        self._receipt_path_lbl.setStyleSheet("font-weight: bold;")
        top_row.addWidget(self._receipt_path_lbl, stretch=1)

        self._badge_lbl = QLabel("UNCLASSIFIED", card)
        self._update_badge_style("UNCLASSIFIED")
        top_row.addWidget(self._badge_lbl)
        vbox.addLayout(top_row)

        self._candidate_lbl = AuditField("Candidate SHA", "Candidate: —", card)
        vbox.addWidget(self._candidate_lbl)

        self._meta_lbl = QLabel("Horizon: — | Engine: — | Lane: —", card)
        self._meta_lbl.setWordWrap(True)
        self._meta_lbl.setTextFormat(Qt.TextFormat.PlainText)
        vbox.addWidget(self._meta_lbl)
        return card

    def _create_metrics_card(self) -> QGroupBox:
        """Build the RMSE metrics card."""
        card = QGroupBox("Shared Standardized Metrics", self)
        grid = QtWidgets.QGridLayout(card)
        grid.setSpacing(4)

        grid.addWidget(QLabel("Whole Marker RMSE:"), 0, 0)
        self._whole_rmse_lbl = QLabel("—", card)
        grid.addWidget(self._whole_rmse_lbl, 0, 1)

        grid.addWidget(QLabel("Early Marker RMSE:"), 0, 2)
        self._early_rmse_lbl = QLabel("—", card)
        grid.addWidget(self._early_rmse_lbl, 0, 3)

        grid.addWidget(QLabel("Terminal Marker RMSE:"), 1, 0)
        self._term_rmse_lbl = QLabel("—", card)
        grid.addWidget(self._term_rmse_lbl, 1, 1)

        grid.addWidget(QLabel("Club Marker RMSE:"), 1, 2)
        self._club_rmse_lbl = QLabel("—", card)
        grid.addWidget(self._club_rmse_lbl, 1, 3)

        grid.addWidget(QLabel("Pelvis Yaw RMSE:"), 2, 0)
        self._yaw_rmse_lbl = QLabel("—", card)
        grid.addWidget(self._yaw_rmse_lbl, 2, 1)
        return card

    def _create_output_policy_card(self) -> QGroupBox:
        """Build the output-policy card."""
        card = QGroupBox("Golf Output Status (policy)", self)
        grid = QtWidgets.QGridLayout(card)
        grid.setSpacing(4)
        self._output_status_lbls: dict[str, QLabel] = {}
        for idx, row in enumerate(build_output_status_rows(None)):
            grid.addWidget(QLabel(f"{row.name}:"), idx, 0)
            label = QLabel(row.badge, card)
            label.setToolTip(row.tooltip)
            grid.addWidget(label, idx, 1)
            self._output_status_lbls[row.name] = label
        return card

    def apply_output_policy(self, payload: dict[str, Any] | None) -> None:
        """Show each output's policy status; never a bare value (#10382)."""
        for row in build_output_status_rows(payload):
            label = self._output_status_lbls.get(row.name)
            if label is not None:
                label.setText(row.badge)
                label.setToolTip(row.tooltip)

    def _create_gates_card(self) -> QGroupBox:
        """Build the acceptance-gates card."""
        card = QGroupBox("Physical Gates & Verdicts", self)
        vbox = QVBoxLayout(card)
        vbox.setSpacing(4)

        self._gates_text = QTextEdit(card)
        self._gates_text.setReadOnly(True)
        self._gates_text.setMaximumHeight(100)
        self._gates_text.setPlaceholderText("No physical gates evaluated for this run.")
        vbox.addWidget(self._gates_text)

        self._rejection_lbl = QLabel("", card)
        self._rejection_lbl.setWordWrap(True)
        self._rejection_lbl.setStyleSheet("color: #d32f2f; font-size: 11px;")
        vbox.addWidget(self._rejection_lbl)
        return card

    def _create_playback_card(self) -> QGroupBox:
        """Build the GIF playback card."""
        card = QGroupBox("Visual Playback", self)
        vbox = QVBoxLayout(card)
        vbox.setSpacing(6)

        self._gif_lbl = PlaybackView(card)
        vbox.addWidget(self._gif_lbl)

        ctrl_row = QHBoxLayout()
        self._play_btn = QPushButton("Play", card)
        self._play_btn.clicked.connect(self._on_play_gif)
        self._pause_btn = QPushButton("Pause", card)
        self._pause_btn.clicked.connect(self._on_pause_gif)
        self._restart_btn = QPushButton("Restart", card)
        self._restart_btn.clicked.connect(self._on_restart_gif)

        ctrl_row.addWidget(self._play_btn)
        ctrl_row.addWidget(self._pause_btn)
        ctrl_row.addWidget(self._restart_btn)
        vbox.addLayout(ctrl_row)
        return card

    def _create_actions_card(self) -> QGroupBox:
        """Build the viewer and export actions."""
        from src.tools.matched_swing_browser.frame_export import FrameExport

        card = QGroupBox("Actions & Viewers", self)
        grid = QtWidgets.QGridLayout(card)
        grid.setSpacing(6)

        self._open_tmv_btn = QPushButton("Open in Tour Matching Viewer", card)
        self._open_tmv_btn.clicked.connect(self._on_open_tour_matching_viewer)
        self._open_tmv_btn.setEnabled(False)
        grid.addWidget(self._open_tmv_btn, 0, 0)

        self._open_native_btn = QPushButton("Open in Native Viewer (MS-83)", card)
        self._open_native_btn.clicked.connect(self._on_open_native_viewer)
        self._open_native_btn.setEnabled(False)
        grid.addWidget(self._open_native_btn, 0, 1)

        self._open_parity_btn = QPushButton("Open Parity Report", card)
        self._open_parity_btn.clicked.connect(self._on_open_parity_report)
        self._open_parity_btn.setEnabled(False)
        grid.addWidget(self._open_parity_btn, 1, 0)

        self._view_json_btn = QPushButton("View Receipt JSON", card)
        self._view_json_btn.clicked.connect(self._on_view_receipt_json)
        self._view_json_btn.setEnabled(False)
        grid.addWidget(self._view_json_btn, 1, 1)

        self._export_video_btn = QPushButton("Export Video...", card)
        self._export_video_btn.clicked.connect(self._on_export_video)
        self._export_video_btn.setEnabled(False)
        grid.addWidget(self._export_video_btn, 2, 0)

        self._export_report_btn = QPushButton("Export Report...", card)
        self._export_report_btn.clicked.connect(self._on_export_report)
        self._export_report_btn.setEnabled(False)
        grid.addWidget(self._export_report_btn, 2, 1)
        self._frame_export = FrameExport(card)
        grid.addWidget(self._frame_export, 3, 0)
        return card

    def reload_ledger(self) -> None:
        """Load rows from ledger and populate table and combo filters."""
        self._all_rows = self._model.load_ledger(self._ledger_path)
        self._populate_combo_boxes()
        self._apply_filters()

    def _populate_combo_boxes(self) -> None:
        """Fill combo filters with discovered values from current ledger."""
        for combo, values in (
            (self._engine_combo, self._model.get_unique_engines(self._all_rows)),
            (self._capture_combo, self._model.get_unique_captures(self._all_rows)),
            (self._lane_combo, self._model.get_unique_lanes(self._all_rows)),
        ):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("All")
            for val in values:
                combo.addItem(val)
            combo.blockSignals(False)

    def _apply_filters(self) -> None:
        """Filter cached rows and refresh table view."""
        engine = (
            None
            if self._engine_combo.currentIndex() <= 0
            else self._engine_combo.currentText()
        )
        capture = (
            None
            if self._capture_combo.currentIndex() <= 0
            else self._capture_combo.currentText()
        )
        lane = (
            None
            if self._lane_combo.currentIndex() <= 0
            else self._lane_combo.currentText()
        )
        verdict = (
            None
            if self._verdict_combo.currentIndex() <= 0
            else self._verdict_combo.currentText()
        )
        text = self._search_input.text()

        criteria = MatchedSwingFilter(
            engine=engine,
            capture=capture,
            lane=lane,
            verdict=verdict,
            text=text,
        )
        filtered = self._model.filter_rows(self._all_rows, criteria)
        # Best-candidate wiring (MMR-16 #11102): order the user-filtered rows
        # with rank_candidates so the auto-selected first row is the best
        # comparable candidate (ascending whole_marker_rmse_m among rows that
        # share the capture/drive-mode lens). Rejected rows stay in the table
        # with their verdicts; nothing is hidden by the ranking step.
        self._current_filtered_rows = self._model.rank_candidates(
            filtered,
            capture=capture,
            drive_mode=criteria.drive_mode,
        )
        self._populate_table(self._current_filtered_rows)
        self._count_lbl.setText(
            f"Showing {len(self._current_filtered_rows)} of {len(self._all_rows)} runs"
        )

    def _populate_table(self, rows: list[LedgerRow]) -> None:
        """Render rows into QTableWidget."""
        self._table.blockSignals(True)
        # Without this, reselecting row 0 emits no change and the details go stale.
        self._table.clearSelection()
        self._table.setRowCount(len(rows))

        for idx, row in enumerate(rows):
            verdict = self._model.extract_verdict_string(row)
            whole_rmse = self._model.format_metric(
                row.metrics.whole_marker_rmse_m, "mm"
            )
            horizon_str = f"{row.horizon_s:.2f} s" if row.horizon_s is not None else "—"

            items = [
                QTableWidgetItem(row.engine),
                QTableWidgetItem(row.capture or "—"),
                QTableWidgetItem(row.lane),
                QTableWidgetItem(horizon_str),
                QTableWidgetItem(whole_rmse),
                QTableWidgetItem(verdict),
                QTableWidgetItem(row.receipt_path),
            ]
            for col, item in enumerate(items):
                self._table.setItem(idx, col, item)

        self._table.blockSignals(False)
        if rows:
            self._table.selectRow(0)
        else:
            self._clear_details()

    def _on_selection_changed(self) -> None:
        """Refresh the detail panes for the selected row."""
        selected_indexes = self._table.selectedIndexes()
        if not selected_indexes:
            self._clear_details()
            return
        row_idx = selected_indexes[0].row()
        if 0 <= row_idx < len(self._current_filtered_rows):
            self._display_row_details(self._current_filtered_rows[row_idx])

    def _display_row_details(self, row: LedgerRow) -> None:
        """Render all summary panels for the newly selected row."""
        self._selected_row = row
        self._receipt_path_lbl.setText(row.receipt_path)
        verdict = self._model.extract_verdict_string(row)
        self._badge_lbl.setText(verdict)
        self._update_badge_style(verdict)

        cand = row.candidate_sha or "—"
        self._candidate_lbl.setText(f"Candidate SHA: {cand}")
        horizon = f"{row.horizon_s:.2f} s" if row.horizon_s is not None else "—"
        self._meta_lbl.setText(
            f"Horizon: {horizon} | Engine: {row.engine} | Lane: {row.lane} | Capture: {row.capture or '—'}"
        )

        m = row.metrics
        self._whole_rmse_lbl.setText(
            self._model.format_metric(m.whole_marker_rmse_m, "mm")
        )
        self._early_rmse_lbl.setText(
            self._model.format_metric(m.early_marker_rmse_m, "mm")
        )
        self._term_rmse_lbl.setText(
            self._model.format_metric(m.terminal_marker_rmse_m, "mm")
        )
        self._club_rmse_lbl.setText(
            self._model.format_metric(m.club_marker_rmse_m, "mm")
        )
        self._yaw_rmse_lbl.setText(
            self._model.format_metric(m.pelvis_yaw_rmse_rad, "deg")
        )

        self.apply_output_policy(self._model.load_output_policy(row))
        self._populate_gates_info(row)
        self._load_gif_artifact(row)
        self._frame_export.bind(self._movie)
        self._update_action_buttons(row)

    def _populate_gates_info(self, row: LedgerRow) -> None:
        """Format acceptance gates report for details text box."""
        if not row.acceptance or "gates" not in row.acceptance:
            self._gates_text.setPlainText("No quantitative acceptance gates recorded.")
            self._rejection_lbl.setText(row.reason or "")
            return

        lines: list[str] = []
        gates = row.acceptance.get("gates", [])
        for g in gates:
            name = g.get("name", "gate")
            status = g.get("status", "").upper()
            th = g.get("threshold", 0.0)
            ms = g.get("measured")
            unit = g.get("unit", "m")
            ms_str = f"{ms:.4f}" if ms is not None else "—"
            lines.append(
                f"• {name} [{status}]: measured={ms_str} {unit} (limit={th:.4f} {unit})"
            )

        self._gates_text.setPlainText("\n".join(lines))
        note = row.acceptance.get("qualification_note") or row.reason or ""
        self._rejection_lbl.setText(note)

    def _load_gif_artifact(self, row: LedgerRow) -> None:
        """Safely load and play GIF animation on UI without blocking."""
        self._stop_movie()
        gif_path = self._model.resolve_artifact_path(row, "gif")

        if not gif_path or not gif_path.is_file():
            self._playback_unavailable()
            return

        movie = QtGui.QMovie(str(gif_path))
        movie.setCacheMode(QtGui.QMovie.CacheMode.CacheAll)
        if not movie.isValid():
            self._playback_unavailable()
            return

        movie.setParent(self)
        self._movie = movie
        self._gif_lbl.watch(movie)
        # A valid header can still fail during start(). Qt emits error and
        # finished synchronously in that case. Detach before processing replay.
        movie.error.connect(self._on_movie_error)
        # PyQt6 stubs omit the optional connection type.
        movie.finished.connect(  # type: ignore[call-arg]
            self._resume_finished_movie, Qt.ConnectionType.QueuedConnection
        )
        self._set_playback_controls_enabled(True)
        movie.start()

    def _playback_unavailable(self) -> None:
        self._gif_lbl.setText("No visual playback artifact available")
        self._set_playback_controls_enabled(False)

    @QtCore.pyqtSlot()
    def _on_movie_error(self) -> None:
        """Discard a failed decoder without disturbing a newer selection."""
        if self.sender() is self._movie:
            self._stop_movie()
            self._playback_unavailable()

    def _update_action_buttons(self, row: LedgerRow) -> None:
        """Enable or disable viewer/report buttons based on artifact presence."""
        npz_path = self._model.resolve_artifact_path(row, "npz")
        has_npz = npz_path is not None and npz_path.is_file()
        self._open_tmv_btn.setEnabled(has_npz)
        self._open_native_btn.setEnabled(has_npz)

        parity_path = self._model.resolve_artifact_path(row, "parity")
        self._open_parity_btn.setEnabled(
            parity_path is not None and parity_path.is_file()
        )

        receipt_path = self._model.resolve_artifact_path(row, "receipt")
        has_receipt = receipt_path is not None and receipt_path.is_file()
        self._view_json_btn.setEnabled(has_receipt)

        blocker = video_source_blocker(npz_path) if has_npz else None
        self._export_video_btn.setEnabled(has_npz and blocker is None)
        self._export_video_btn.setToolTip(
            f"Cannot export video: {blocker}" if blocker else ""
        )
        self._export_report_btn.setEnabled(has_receipt)

    def _update_badge_style(self, verdict: str) -> None:
        """Restyle the acceptance badge."""
        if verdict in ("PASSED", "ACCEPTED"):
            self._badge_lbl.setStyleSheet(
                "background-color: #1b5e20; color: #a5d6a7; font-weight: bold; "
                "padding: 4px 10px; border-radius: 12px; border: 1px solid #2e7d32;"
            )
        elif verdict in ("FAILED", "REJECTED"):
            self._badge_lbl.setStyleSheet(
                "background-color: #b71c1c; color: #ef9a9a; font-weight: bold; "
                "padding: 4px 10px; border-radius: 12px; border: 1px solid #c62828;"
            )
        else:
            self._badge_lbl.setStyleSheet(
                "background-color: #424242; color: #e0e0e0; font-weight: bold; "
                "padding: 4px 10px; border-radius: 12px; border: 1px solid #616161;"
            )

    def _set_playback_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable the playback controls."""
        self._play_btn.setEnabled(enabled)
        self._pause_btn.setEnabled(enabled)
        self._restart_btn.setEnabled(enabled)

    @QtCore.pyqtSlot()
    def _resume_finished_movie(self) -> None:
        """Replay only a normal finish from the still-selected movie."""
        movie = self._movie
        if movie is None or self.sender() is not movie:
            return
        if movie.state() == QtGui.QMovie.MovieState.NotRunning:
            movie.start()

    def _on_play_gif(self) -> None:
        """Start or resume GIF playback."""
        if self._movie is None:
            return
        if self._movie.state() == QtGui.QMovie.MovieState.NotRunning:
            self._movie.start()
        else:
            self._movie.setPaused(False)

    def _on_pause_gif(self) -> None:
        """Pause GIF playback."""
        if self._movie:
            self._movie.setPaused(True)

    def _on_restart_gif(self) -> None:
        """Restart the GIF from the first frame."""
        if self._movie:
            self._movie.stop()
            self._movie.start()

    def _stop_movie(self) -> None:
        """Stop playback and drop the movie."""
        if self._movie:
            self._movie.stop()
            self._gif_lbl.release()
            self._movie.deleteLater()
            self._movie = None

    def _clear_details(self) -> None:
        """Clear the detail panes."""
        self._selected_row = None
        self._receipt_path_lbl.setText("No run selected")
        self._badge_lbl.setText("—")
        self._candidate_lbl.setText("Candidate: —")
        self._meta_lbl.setText("Horizon: — | Engine: — | Lane: —")
        for lbl in (
            self._whole_rmse_lbl,
            self._early_rmse_lbl,
            self._term_rmse_lbl,
            self._club_rmse_lbl,
            self._yaw_rmse_lbl,
        ):
            lbl.setText("—")
        self.apply_output_policy(None)
        self._gates_text.clear()
        self._rejection_lbl.clear()
        self._stop_movie()
        self._playback_unavailable()
        self._open_tmv_btn.setEnabled(False)
        self._open_native_btn.setEnabled(False)
        self._frame_export.bind(None)
        self._open_parity_btn.setEnabled(False)
        self._view_json_btn.setEnabled(False)

    def _on_reset_filters(self) -> None:
        """Reset the filters and show every row."""
        self._engine_combo.setCurrentIndex(0)
        self._capture_combo.setCurrentIndex(0)
        self._lane_combo.setCurrentIndex(0)
        self._verdict_combo.setCurrentIndex(0)
        self._search_input.clear()
        self._apply_filters()

    def _get_selected_npz_path(self) -> Path | None:
        """Return the selected NPZ path."""
        if not self._selected_row:
            return None
        npz_path = self._model.resolve_artifact_path(self._selected_row, "npz")
        if not npz_path or not npz_path.is_file():
            QMessageBox.warning(
                self, "No Trajectory", "No NPZ trajectory artifact found."
            )
            return None
        return npz_path

    def _on_open_tour_matching_viewer(self) -> None:
        """Open the selected run in the tour-matching viewer."""
        row = self._selected_row
        npz_path = self._get_selected_npz_path()
        if not npz_path or row is None:
            return

        try:
            from src.tools.tour_matching_viewer.gui import (
                TourMatchingViewerWindow,
            )

            verdict = self._model.extract_verdict_string(row)
            viewer_win = TourMatchingViewerWindow(self)
            # Forward the selected row's receipt provenance (candidate hash,
            # engine, drive mode) and verdict so viewer captions match the
            # selected receipt and rejected candidates show their failure
            # banner instead of filename-derived placeholders (#11102).
            viewer_win.widget.load_file(
                npz_path,
                candidate_hash=row.candidate_sha or None,
                engine_name=row.engine or None,
                drive_mode=self._model.extract_drive_mode(row),
                is_accepted=(verdict != "REJECTED"),
                rejection_reason=row.reason or "",
            )
            viewer_win.show()
        except Exception as exc:
            logger.exception("Failed to launch Tour Matching Viewer: %s", exc)
            QMessageBox.critical(
                self, "Viewer Error", f"Could not launch Tour Matching Viewer:\n{exc}"
            )

    def _on_open_native_viewer(self) -> None:
        """Open the selected run in the native viewer."""
        npz_path = self._get_selected_npz_path()
        if not npz_path:
            return

        from src.shared.python.motion_matching.native_viewers import (
            ViewerUnavailableError,
            get_supported_backends,
        )
        from src.tools.matched_swing_browser.native_handoff import (
            launch_native_viewer,
        )

        backends = get_supported_backends()
        engine_choice, ok = QtWidgets.QInputDialog.getItem(
            self, "Select Native Viewer", "Choose backend:", backends, 0, False
        )
        if not ok or not engine_choice:
            return

        try:
            res = launch_native_viewer(npz_path, engine_choice, speed=1.0)
            if res.url:
                QMessageBox.information(
                    self, "Native Viewer", f"Viewer URL:\n{res.url}"
                )
        except ViewerUnavailableError as exc:
            QMessageBox.warning(self, "Viewer Unavailable", str(exc))
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            logger.exception("Failed native viewer: %s", exc)
            QMessageBox.critical(
                self, "Native Viewer Error", f"Could not launch viewer:\n{exc}"
            )

    def _on_open_parity_report(self) -> None:
        """Open the parity report for the selected run."""
        if not self._selected_row:
            return
        parity_path = self._model.resolve_artifact_path(self._selected_row, "parity")
        if not parity_path or not parity_path.is_file():
            QMessageBox.information(
                self, "Parity Report", "No parity report found for this run."
            )
            return

        text = parity_path.read_text(encoding="utf-8")
        self._show_text_dialog("Parity Report (vs MuJoCo)", text)

    def _on_view_receipt_json(self) -> None:
        """Show the selected receipt JSON."""
        if not self._selected_row:
            return
        receipt_path = self._model.resolve_artifact_path(self._selected_row, "receipt")
        if not receipt_path or not receipt_path.is_file():
            return
        text = receipt_path.read_text(encoding="utf-8")
        self._show_text_dialog(f"Receipt JSON: {receipt_path.name}", text)

    def _on_export_video(self) -> None:
        """Export the selected playback video."""
        if not self._selected_row:
            return
        npz_path = self._model.resolve_artifact_path(self._selected_row, "npz")
        if not npz_path or not npz_path.is_file():
            QMessageBox.warning(
                self, "Export Video", "No candidate package found for this run."
            )
            return

        default_name = (
            f"{self._selected_row.engine}_{self._selected_row.capture or 'swing'}.gif"
        )
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Video",
            default_name,
            "GIF Files (*.gif);;MP4 Files (*.mp4);;All Files (*)",
        )
        if not save_path:
            return

        from src.shared.python.motion_matching.export import export_video

        try:
            out = export_video(npz_path, self._selected_row.engine, save_path)
            QMessageBox.information(
                self, "Export Video", f"Successfully exported video to:\n{out}"
            )
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.exception("Failed video export: %s", exc)
            QMessageBox.critical(
                self, "Export Error", f"Could not export video:\n{exc}"
            )

    def _on_export_report(self) -> None:
        """Export the selected swing report."""
        if not self._selected_row:
            return
        receipt_path = self._model.resolve_artifact_path(self._selected_row, "receipt")
        if not receipt_path or not receipt_path.is_file():
            QMessageBox.warning(
                self, "Export Report", "No receipt file found for this run."
            )
            return

        default_name = f"fit_report_{self._selected_row.engine}_{self._selected_row.capture or 'swing'}.md"
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Fit-Quality Report",
            default_name,
            "Markdown Files (*.md);;PDF Files (*.pdf);;All Files (*)",
        )
        if not save_path:
            return

        from src.shared.python.motion_matching.export import export_report

        try:
            npz_path = self._model.resolve_artifact_path(self._selected_row, "npz")
            out = export_report(receipt_path, save_path, candidate=npz_path)
            QMessageBox.information(
                self, "Export Report", f"Successfully exported report to:\n{out}"
            )
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.exception("Failed report export: %s", exc)
            QMessageBox.critical(
                self, "Export Error", f"Could not export report:\n{exc}"
            )

    def _show_text_dialog(self, title: str, content: str) -> None:
        """Show a modal text dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(680, 500)
        vbox = QVBoxLayout(dialog)
        edit = QTextEdit(dialog)
        edit.setReadOnly(True)
        edit.setPlainText(content)
        vbox.addWidget(edit)
        close_btn = QPushButton("Close", dialog)
        close_btn.clicked.connect(dialog.accept)
        vbox.addWidget(close_btn)
        dialog.exec()

    def cleanup(self) -> None:
        """Halt playback and clean up resources."""
        self._stop_movie()
        self._frame_export.bind(None)


class MatchedSwingBrowserWindow(QMainWindow):
    """Standalone desktop window hosting MatchedSwingBrowserWidget."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        model: MatchedSwingBrowserModel | None = None,
    ) -> None:
        """Host the browser widget."""
        super().__init__(parent)
        self.setWindowTitle("Matched Swing Results Browser")
        self.resize(1150, 750)
        self.widget = MatchedSwingBrowserWidget(self, model=model)
        self.setCentralWidget(self.widget)

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:  # noqa: N802
        """Stop playback when the window closes."""
        self.widget.cleanup()
        if event is not None:
            event.accept()
