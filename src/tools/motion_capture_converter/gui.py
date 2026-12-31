"""Thin Motion Capture Converter panel (WP-8, #17901): pure presentation
over ``core``.  No format logic lives here."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.tools.async_action import AsyncActionBar, WorkerContext
from src.tools.motion_capture_converter import core

PreviewFn = Callable[..., core.PreviewResult]
BatchFn = Callable[..., core.BatchResult]
_HEADERS = ("Source", "Destination", "Status", "Fidelity")


def _row(*widgets: QWidget) -> QHBoxLayout:
    layout = QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


class MotionCaptureConverterWidget(QWidget):
    """Converter shell delegating preview and batch runs to ``core``."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        preview_fn: PreviewFn | None = None,
        batch_fn: BatchFn | None = None,
    ) -> None:
        super().__init__(parent)
        self._preview_fn = preview_fn or core.make_preview
        self._batch_fn = batch_fn or core.run_conversion
        self._last_report: dict[str, Any] | None = None
        self._build_ui()

    source_edit: QLineEdit
    destination_edit: QLineEdit

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addLayout(self._picker_row("Source", True))
        root.addLayout(self._picker_row("Destination", False))
        self.target_combo = QComboBox()
        self.target_combo.addItems(core.target_formats())
        self.batch_check = QCheckBox("Batch folder")
        self.allow_lossy_check = QCheckBox("Allow lossy")
        row = _row(
            QLabel("Target"),
            self.target_combo,
            self.batch_check,
            self.allow_lossy_check,
        )
        root.addLayout(row)
        self.preview_button = QPushButton("Dry-run preview")
        self.badge_label = QLabel("No preview")
        self.dropped_label = QLabel("")
        root.addLayout(_row(self.preview_button, self.badge_label, self.dropped_label))
        self.run_button = QPushButton("Convert")
        self.receipt_button = QPushButton("Export receipt")
        self.receipt_button.setEnabled(False)
        root.addLayout(_row(self.run_button, self.receipt_button))
        self.results_table = QTableWidget(0, len(_HEADERS))
        self.results_table.setHorizontalHeaderLabels(_HEADERS)
        header = self.results_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.results_table)
        self.summary_label = QLabel("")
        root.addWidget(self.summary_label)
        self.action_bar = AsyncActionBar()
        self.action_bar.set_trigger_buttons(self.preview_button, self.run_button)
        self.action_bar.set_cancel_tooltip(
            "Request cancellation; takes effect at the converter's next checkpoint."
        )
        root.addWidget(self.action_bar)
        self.preview_button.clicked.connect(self.run_preview)
        self.run_button.clicked.connect(self.convert_now)
        self.receipt_button.clicked.connect(self.export_receipt_dialog)

    def _picker_row(self, label: str, is_source: bool) -> QHBoxLayout:
        edit = QLineEdit()
        if is_source:
            self.source_edit = edit
        else:
            self.destination_edit = edit
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._pick(edit, is_source))
        return _row(QLabel(label), edit, browse)

    def _pick(self, edit: QLineEdit, is_source: bool) -> None:
        if self.batch_check.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Folder")
        elif is_source:
            path, _ = QFileDialog.getOpenFileName(self, "Source capture")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Destination capture")
        if path:
            edit.setText(path)

    def _target(self) -> str | None:
        return self.target_combo.currentText() if self.batch_check.isChecked() else None

    def run_preview(self) -> None:
        """Start a dry-run preview on the background worker."""
        source = self.source_edit.text()
        destination = self.destination_edit.text()
        allow_lossy = self.allow_lossy_check.isChecked()

        def work(ctx: WorkerContext) -> Any:
            ctx.raise_if_cancelled()
            try:
                return (
                    "ok",
                    self._preview_fn(source, destination, allow_lossy=allow_lossy),
                )
            except core.PanelValidationError as exc:
                return ("invalid", str(exc))

        self.action_bar.start(
            "Dry-run preview", work, on_finished=self._present_preview
        )

    def _present_preview(self, outcome: Any) -> None:
        kind, payload = outcome
        if kind == "invalid":
            self.badge_label.setText("invalid")
            self.summary_label.setText(str(payload))
            return
        preview: core.PreviewResult = payload
        self.badge_label.setText(
            "blocked" if preview.blocked else preview.fidelity or ""
        )
        dropped = ", ".join(preview.dropped_fields)
        self.dropped_label.setText(f"Dropped: {dropped}" if dropped else "")
        self.summary_label.setText(preview.error or "")

    def convert_now(self) -> None:
        """Start the conversion (or folder batch) on the background worker."""
        source = self.source_edit.text()
        destination = self.destination_edit.text()
        target = self._target()
        allow_lossy = self.allow_lossy_check.isChecked()

        def work(ctx: WorkerContext) -> Any:
            ctx.raise_if_cancelled()
            try:
                return (
                    "ok",
                    self._batch_fn(
                        source,
                        destination,
                        target=target,
                        allow_lossy=allow_lossy,
                        dry_run=False,
                    ),
                )
            except core.PanelValidationError as exc:
                return ("invalid", str(exc))

        self.action_bar.start("Convert", work, on_finished=self._present_batch)

    def _present_batch(self, outcome: Any) -> None:
        kind, payload = outcome
        if kind == "invalid":
            self.summary_label.setText(str(payload))
            return
        result: core.BatchResult = payload
        self._last_report = result.report
        self.receipt_button.setEnabled(True)

        self.results_table.setRowCount(len(result.rows))
        for index, row in enumerate(result.rows):
            values = (row.source, row.destination, row.status, row.fidelity or "")
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if row.error and column == 2:
                    item.setToolTip(row.error)
                self.results_table.setItem(index, column, item)
        s = result.summary
        self.summary_label.setText(
            f"ok: {s.get('ok', 0)}  blocked: {s.get('blocked', 0)}"
            f"  failed: {s.get('failed', 0)}"
        )

    def export_receipt_dialog(self) -> None:
        """Ask for a receipt path and write the last conversion report there."""
        if self._last_report is None:
            self.summary_label.setText("Nothing to export — run a conversion first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Receipt JSON")
        if not path:
            return
        try:
            core.export_receipt(self._last_report, path)
        except core.PanelValidationError as exc:
            self.summary_label.setText(str(exc))
            return
        self.summary_label.setText(f"Receipt written: {path}")
