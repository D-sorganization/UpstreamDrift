"""Kinetic Match dialog for the PyQt6 Model Explorer (#15685 K6, #15150 D10).

The dialog collects a kinematic bundle, an output bundle and optional
shaft-source and method overrides. It runs
:meth:`KineticMatchExplorerController.execute` (the same capability as the
command line, REST and MCP) on a single background worker polled by a
``QTimer``, so the GUI thread never waits on a solve. It shows the receipt
summary with the always-visible HUD provenance, including the grip null-space
note: the efforts are one minimum-effort solution, never a unique answer.

Paths follow the capability's root rule: the bundle must lie below an input
root and the output below the output root
(``src/sim_run/kinetic_match_capability_settings.json``, overridable with
``UD_KINETIC_MATCH_INPUT_ROOTS`` and ``UD_KINETIC_MATCH_OUTPUT_ROOT``).

The single-slot worker polled by a timer follows the design of the
unmerged ``feat/15685-kinetic-match-model-explorer`` branch.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any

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

from src.tools.model_explorer.kinetic_match_controller import (
    KineticMatchExplorerController,
    load_dialog_settings,
)

__all__ = ["KineticMatchDialog"]

_DEFAULT_LABEL = "Settings default"
_BUNDLE_FILTER = "Bundle (*.npz)"
_ROOT_NOTE = (
    "The input bundle must lie below an input root and the output below the "
    "output root (UD_KINETIC_MATCH_INPUT_ROOTS, UD_KINETIC_MATCH_OUTPUT_ROOT)."
)


def _options_combo(values: tuple[str, ...]) -> QComboBox:
    combo = QComboBox()
    combo.addItem(_DEFAULT_LABEL, None)
    for value in values:
        combo.addItem(value, value)
    return combo


class KineticMatchDialog(QDialog):
    """Run the kinetic match on a saved kinematic bundle and show its receipt."""

    def __init__(
        self,
        controller: KineticMatchExplorerController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller or KineticMatchExplorerController()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kinetic-match"
        )
        self._future: Future[dict[str, Any]] | None = None
        settings = load_dialog_settings()
        self.setWindowTitle("Kinetic Match")
        self.resize(settings["dialog_width"], settings["dialog_height"])
        self.timer = QTimer(self)
        self.timer.setInterval(settings["poll_interval_ms"])
        self.timer.timeout.connect(self.poll_once)
        self._build(settings["result_min_height"])

    def _build(self, result_min_height: int) -> None:
        shaft_sources, methods = self._controller.option_values()
        self.bundle_edit = QLineEdit()
        self.bundle_edit.setPlaceholderText("kinematic input bundle (.npz)")
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("output bundle with efforts (.npz)")
        self.shaft_combo = _options_combo(shaft_sources)
        self.method_combo = _options_combo(methods)

        form = QFormLayout()
        form.addRow("Input bundle", self._with_browse(self.bundle_edit, save=False))
        form.addRow("Output bundle", self._with_browse(self.out_edit, save=True))
        form.addRow("Shaft source", self.shaft_combo)
        form.addRow("Method", self.method_combo)

        root_label = QLabel(_ROOT_NOTE)
        root_label.setWordWrap(True)
        self.state_label = QLabel("State: idle")
        self.state_label.setWordWrap(True)
        self.result_view = QPlainTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setMinimumHeight(result_min_height)
        self.result_view.setPlaceholderText(
            "The receipt (verdict, peaks, output paths) and the HUD provenance "
            "with the grip null-space note appear here when the solve finishes."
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
        layout.addWidget(root_label)
        layout.addWidget(self.state_label)
        layout.addWidget(self.result_view, 1)
        layout.addLayout(buttons)

    def _with_browse(self, edit: QLineEdit, *, save: bool) -> QWidget:
        row = QWidget()
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: self._browse(edit, save=save))
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return row

    def _browse(self, edit: QLineEdit, *, save: bool) -> None:
        if save:
            path, _ = QFileDialog.getSaveFileName(
                self, "Output Bundle", edit.text(), _BUNDLE_FILTER
            )
            if path:
                edit.setText(path)
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Input Bundle", edit.text(), _BUNDLE_FILTER
        )
        if path:
            self.prefill(path)

    def prefill(self, bundle: str) -> None:
        """Set the input bundle and suggest an output below the output root."""
        self.bundle_edit.setText(bundle)
        self.out_edit.setText(self._controller.default_out(bundle))

    def start_match(self) -> None:
        """Check the fields, start the solve on the worker and begin polling."""
        try:
            request = self._controller.build_request(
                self.bundle_edit.text(),
                self.out_edit.text(),
                shaft_source=self.shaft_combo.currentData(),
                method=self.method_combo.currentData(),
            )
        except (TypeError, ValueError) as exc:
            self.state_label.setText(f"Invalid request: {exc}")
            return
        self.result_view.clear()
        self.run_button.setEnabled(False)
        self.state_label.setText("State: running")
        self._future = self._executor.submit(self._controller.execute, request)
        self.timer.start()

    def wait_for_job(self) -> None:
        """Block until the current solve finishes (headless callers and tests)."""
        if self._future is not None:
            wait([self._future])

    def poll_once(self) -> None:
        """Show the job state; when it finishes, show its result and stop polling."""
        future = self._future
        if future is None or not future.done():
            return
        self.timer.stop()
        self.run_button.setEnabled(True)
        self._future = None
        error = future.exception()
        if error is not None:
            self.state_label.setText("State: failed")
            self.result_view.setPlainText(str(error) or type(error).__name__)
            return
        self.state_label.setText("State: succeeded")
        self.result_view.setPlainText(self._controller.summary_text(future.result()))

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Stop polling and release the worker without blocking the GUI."""
        self.timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
