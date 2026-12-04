"""Kinetic Match dialog for the PyQt6 Model Explorer (#15685, K6/D10).

Collects a kinematic bundle, output path, shaft-source mode, and settings file,
validates them via :mod:`kinetic_match_core`, runs the shared
``run_kinetic_match`` on a single background worker polled by a ``QTimer`` so
the GUI thread never blocks, and displays the receipt with its null-space note.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.tools.model_explorer import kinetic_match_core as core

__all__ = ["KineticMatchDialog", "KineticMatchRunner"]

_POLL_INTERVAL_MS = 100
_DIALOG_WIDTH = 560
_DIALOG_HEIGHT = 440
_RESULT_MIN_HEIGHT = 160
_COMBO_MIN_CHARS = 24


class KineticMatchRunner(Protocol):
    """Callable matching ``kinetic_match.run_kinetic_match``."""

    def __call__(
        self,
        bundle: Path,
        out: Path,
        *,
        settings_path: Path | str = ...,
        shaft_source: str | None = None,
    ) -> dict[str, Any]: ...


def _default_runner(
    bundle: Path,
    out: Path,
    *,
    settings_path: Path | str = core.SETTINGS_PATH,
    shaft_source: str | None = None,
) -> dict[str, Any]:
    """Lazily invoke the shared ``run_kinetic_match`` entry point."""
    from src.shared.python.motion_matching.kinetic_match import run_kinetic_match

    return run_kinetic_match(
        bundle,
        out,
        settings_path=settings_path,
        shaft_source=shaft_source,
    )


@dataclass(frozen=True)
class _JobSnapshot:
    """Point-in-time view of the background kinetic-match job."""

    state: str
    result: dict[str, Any] | None = None
    error: str | None = None


class _KineticMatchWorker:
    """Single-slot background executor for ``run_kinetic_match``."""

    def __init__(self, runner: KineticMatchRunner) -> None:
        self._runner = runner
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kinetic-match"
        )
        self._future: Future[dict[str, Any]] | None = None

    def _execute(self, request: core.ValidatedKineticMatchRequest) -> dict[str, Any]:
        request.out.parent.mkdir(parents=True, exist_ok=True)
        return self._runner(
            request.bundle,
            request.out,
            settings_path=request.settings_path,
            shaft_source=request.shaft_source,
        )

    def submit(self, request: core.ValidatedKineticMatchRequest) -> None:
        """Start ``request`` on the worker thread."""
        self._future = self._executor.submit(self._execute, request)

    def snapshot(self) -> _JobSnapshot:
        """Return current job state without blocking the caller."""
        future = self._future
        if future is None:
            return _JobSnapshot(state="idle")
        if not future.done():
            return _JobSnapshot(state="running")
        exc = future.exception()
        if exc is not None:
            message = str(exc) or type(exc).__name__
            return _JobSnapshot(state="failed", error=message)
        return _JobSnapshot(state="succeeded", result=future.result())

    def shutdown(self) -> None:
        """Release worker threads without blocking UI teardown."""
        self._executor.shutdown(wait=False, cancel_futures=True)


class KineticMatchDialog(QDialog):
    """Run inverse-dynamics kinetic matching on a saved kinematic bundle."""

    def __init__(
        self,
        runner: KineticMatchRunner | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = _KineticMatchWorker(runner or _default_runner)
        self.setWindowTitle("Kinetic Match")
        self.resize(_DIALOG_WIDTH, _DIALOG_HEIGHT)
        self.timer = QTimer(self)
        self.timer.setInterval(_POLL_INTERVAL_MS)
        self.timer.timeout.connect(self.poll_once)
        self._build()
        self.set_choices(core.default_choices())

    def _build(self) -> None:
        self.bundle_edit = QLineEdit()
        self.bundle_edit.setPlaceholderText("kinematic input bundle (.npz)")
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("output bundle with efforts (.npz)")
        self.settings_edit = QLineEdit()
        self.settings_edit.setPlaceholderText("kinetic_match.json")

        self.shaft_combo = QComboBox()
        self.shaft_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.shaft_combo.setMinimumContentsLength(_COMBO_MIN_CHARS)
        for value, label in core.shaft_source_options():
            self.shaft_combo.addItem(label, value)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Input bundle", self._with_browse(self.bundle_edit, mode="open"))
        form.addRow("Output bundle", self._with_browse(self.out_edit, mode="save"))
        form.addRow("Shaft source", self.shaft_combo)
        form.addRow(
            "Settings file", self._with_browse(self.settings_edit, mode="settings")
        )

        self.note_label = QLabel(core.NULL_SPACE_NOTE)
        self.note_label.setWordWrap(True)

        self.state_label = QLabel("State: idle")
        self.state_label.setWordWrap(True)

        self.result_view = QPlainTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setMinimumHeight(_RESULT_MIN_HEIGHT)
        self.result_view.setPlaceholderText(
            "Kinetic match receipt (verdict, peaks, output paths, null-space note) "
            "appears here when done."
        )

        self.run_button = QPushButton("Run Kinetic Match")
        self.run_button.clicked.connect(self.start_match)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.run_button)
        buttons.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.note_label)
        layout.addWidget(self.state_label)
        layout.addWidget(self.result_view, 1)
        layout.addLayout(buttons)

    def _with_browse(self, edit: QLineEdit, *, mode: str) -> QWidget:
        row = QWidget()
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: self._browse(edit, mode))
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return row

    def _browse(self, edit: QLineEdit, mode: str) -> None:
        if mode == "open":
            path, _ = QFileDialog.getOpenFileName(
                self, "Input Bundle", edit.text(), "Bundle (*.npz)"
            )
            if path:
                self.prefill(path)
            return
        if mode == "save":
            path, _ = QFileDialog.getSaveFileName(
                self, "Output Bundle", edit.text(), "Bundle (*.npz)"
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Kinetic Match Settings", edit.text(), "JSON (*.json)"
            )
        if path:
            edit.setText(path)

    def set_choices(self, choices: core.KineticMatchChoices) -> None:
        """Populate dialog controls from ``choices``."""
        self.bundle_edit.setText(choices.bundle)
        self.out_edit.setText(choices.out)
        self.settings_edit.setText(choices.settings_path)
        index = self.shaft_combo.findData(choices.shaft_source)
        self.shaft_combo.setCurrentIndex(max(0, index))

    def choices(self) -> core.KineticMatchChoices:
        """Read current user selections from the dialog controls."""
        return core.KineticMatchChoices(
            bundle=self.bundle_edit.text().strip(),
            out=self.out_edit.text().strip(),
            shaft_source=self.shaft_combo.currentData(),
            settings_path=self.settings_edit.text().strip(),
        )

    def prefill(self, bundle: str | None) -> None:
        """Pre-fill the input bundle and derived output path from a loaded run."""
        self.set_choices(core.prefill_choices(self.choices(), bundle))

    def start_match(self) -> None:
        """Validate choices, launch the background worker, and start polling."""
        try:
            validated = core.validate_choices(self.choices())
        except (TypeError, ValueError) as exc:
            self.state_label.setText(f"Invalid request: {exc}")
            return
        self.result_view.clear()
        self.run_button.setEnabled(False)
        self.state_label.setText("State: running")
        self._worker.submit(validated)
        self.timer.start()

    def poll_once(self) -> None:
        """Refresh job status; on completion display the receipt and stop polling."""
        snap = self._worker.snapshot()
        self.state_label.setText(f"State: {snap.state}")
        if snap.state not in ("succeeded", "failed"):
            return
        self.timer.stop()
        self.run_button.setEnabled(True)
        if snap.state == "failed":
            self.result_view.setPlainText(snap.error or "kinetic match failed")
        elif snap.result is not None:
            self.result_view.setPlainText(core.format_receipt_summary(snap.result))

    def closeEvent(self, event: QCloseEvent | None) -> None:  # noqa: N802
        """Stop polling and release the background executor when closing."""
        self.timer.stop()
        self._worker.shutdown()
        super().closeEvent(event)
