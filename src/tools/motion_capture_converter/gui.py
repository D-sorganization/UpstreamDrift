"""Standalone Motion Capture Converter panel (#17901)."""

from typing import Any

from PyQt6 import QtWidgets as W
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QAbstractItemView

from src.shared.python.motion_pipeline import sinks
from src.tools.async_action import AsyncActionBar, WorkerContext
from src.tools.motion_capture_converter import core


def _row(*widgets: W.QWidget) -> W.QHBoxLayout:
    layout = W.QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


class MotionCaptureConverterWidget(W.QWidget):
    """Show a preview or a conversion report for the current inputs."""

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._report: dict[str, Any] | None = None
        self._revision = 0
        root = W.QVBoxLayout(self)
        self.inputs = W.QWidget()
        form = W.QVBoxLayout(self.inputs)
        root.addWidget(self.inputs)
        self.source_edit = W.QLineEdit()
        self.destination_edit = W.QLineEdit()
        self.destination_edit.setPlaceholderText(
            "File extension sets single-file format"
        )
        for label, edit in (
            ("Source", self.source_edit),
            ("Destination", self.destination_edit),
        ):
            browse = W.QPushButton("Browse…")
            browse.clicked.connect(lambda _, field=edit: self._pick(field))
            edit.textChanged.connect(self._clear)
            form.addLayout(_row(W.QLabel(label), edit, browse))
        self.target_combo = W.QComboBox()
        self.target_combo.addItems(sinks.list_sinks())
        self.target_combo.setEnabled(False)
        self.target_combo.currentTextChanged.connect(self._clear)
        self.batch_check = W.QCheckBox("Batch folder")
        self.batch_check.toggled.connect(self.target_combo.setEnabled)
        self.batch_check.toggled.connect(self._clear)
        self.allow_lossy_check = W.QCheckBox("Allow lossy")
        self.allow_lossy_check.toggled.connect(self._clear)
        form.addLayout(_row(self.batch_check, self.allow_lossy_check))
        form.addLayout(_row(W.QLabel("Folder target"), self.target_combo))
        self.preview_button = W.QPushButton("Dry-run preview")
        self.run_button = W.QPushButton("Convert")
        self.export_button = W.QPushButton("Export batch report")
        root.addLayout(_row(self.preview_button, self.run_button))
        self.badge_label = W.QLabel()
        self.dropped_label = W.QLabel()
        self.summary_label = W.QLabel()
        root.addLayout(_row(self.badge_label, self.dropped_label))
        headers = ("Source", "Destination", "Status", "Fidelity", "Details")
        self.results_table = W.QTableWidget(0, len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        root.addWidget(self.results_table)
        root.addWidget(self.summary_label)
        root.addWidget(self.export_button)
        self.action_bar = AsyncActionBar()
        root.addWidget(self.action_bar)
        self._labels = self.badge_label, self.dropped_label, self.summary_label
        for label_widget in (*self._labels, self.action_bar.status_label):
            label_widget.setTextFormat(Qt.TextFormat.PlainText)
            label_widget.setWordWrap(True)
        self.action_bar.set_trigger_buttons(self.preview_button, self.run_button)
        self.action_bar.set_cancel_tooltip("Only previews can be cancelled.")
        self.preview_button.clicked.connect(lambda: self._start(True))
        self.run_button.clicked.connect(lambda: self._start(False))
        self.export_button.clicked.connect(self._export)
        self._clear()

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Keep the worker alive until it has finished writing and stopped."""
        if event is not None:
            event.setAccepted(not self.action_bar.is_running)

    def _pick(self, field: W.QLineEdit) -> None:
        if self.batch_check.isChecked():
            path = W.QFileDialog.getExistingDirectory(self, "Folder")
        elif field is self.source_edit:
            path, _ = W.QFileDialog.getOpenFileName(self, "Source capture")
        else:
            path, _ = W.QFileDialog.getSaveFileName(self, "Destination capture")
        if path:
            field.setText(path)

    def _clear(self) -> None:
        self._revision += 1
        self._report = None
        self.export_button.setEnabled(False)
        self.results_table.setRowCount(0)
        for label in self._labels:
            label.clear()

    def _start(self, preview: bool) -> None:
        self._clear()
        revision = self._revision
        source = self.source_edit.text()
        destination = self.destination_edit.text()
        batch = self.batch_check.isChecked()
        target = self.target_combo.currentText() if batch else None
        consent = self.allow_lossy_check.isChecked()

        def work(ctx: WorkerContext) -> dict[str, Any]:
            ctx.raise_if_cancelled()
            return core.run_conversion(
                source, destination, target=target, allow_lossy=consent, dry_run=preview
            )

        def done(result: dict[str, Any] | str) -> None:
            self.inputs.setEnabled(True)
            if revision != self._revision:
                bar.status_label.setText("Inputs changed. Preview again.")
            elif isinstance(result, dict):
                self._present(result, preview)

        name = "Dry-run preview" if preview else "Convert"
        bar = self.action_bar
        if bar.start(name, work, on_finished=done, on_failed=done):
            bar.cancel_button.setEnabled(preview)
            self.inputs.setEnabled(preview)

    def _present(self, report: dict[str, Any], preview: bool) -> None:
        rows = report["files"]
        self.results_table.setRowCount(len(rows))
        dropped: set[str] = set()
        badges: set[str] = set()
        for index, row in enumerate(rows):
            fields = row.get("dropped_fields", ())
            dropped.update(fields)
            badges.add(row.get("fidelity") or row["status"])
            values = [row[key] for key in ("source", "destination", "status")]
            values.append(row.get("fidelity", ""))
            values.append(row.get("error") or ", ".join(fields))
            for column, value in enumerate(values):
                self.results_table.setItem(index, column, W.QTableWidgetItem(value))
        self.summary_label.setText(
            "  ".join(f"{k}: {v}" for k, v in report["summary"].items())
        )
        if preview:
            self.badge_label.setText(", ".join(sorted(badges)))
            if dropped:
                self.dropped_label.setText("Dropped: " + ", ".join(sorted(dropped)))
        else:
            self._report = report
            self.export_button.setEnabled(True)

    def _export(self) -> None:
        path, _ = W.QFileDialog.getSaveFileName(self, "New batch report JSON")
        if path and self._report is not None:
            try:
                core.export_report(self._report, path)
            except (OSError, ValueError, TypeError) as exc:
                self.summary_label.setText(f"Choose a new report file. {exc}")
            else:
                self.summary_label.setText(f"Batch report written to {path}")
