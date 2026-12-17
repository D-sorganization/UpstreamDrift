"""Simple mode for the Capture Rig: a five-step guided shell (#16849, P0a).

:class:`ModeShell` stacks the guided :class:`SimplePanel` and the Advanced tile
in one ``QStackedWidget`` over the *same* ``CaptureRigWidget`` controller, so a
mode switch flips the visible page and never rebinds a camera. The mode is kept
in ``QSettings`` under :data:`MODE_KEY`.

P0b interface (#16850, the only coupling): ``set_step_widget(step, widget)``
installs Record / Review; ``go_to`` / ``current_step`` navigate;
``report_error(message, details)`` feeds the banner. Steps 2-3 and the
Simple-mode action labels follow in #16854.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import Enum, IntEnum
from typing import Any

from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .flow_layout import FlowLayout
from .layout_model import SourceRef
from .multiview import bgr_to_pixmap
from .preview import CameraState, PreviewPanel


class Mode(str, Enum):
    SIMPLE = "simple"
    ADVANCED = "advanced"


Step = IntEnum("Step", "CONNECT ASSIGN CALIBRATE RECORD REVIEW", start=0)


MODE_KEY = "capture_rig/mode"
DEFAULT_MODE = Mode.SIMPLE
BIND_TIMEOUT_S = 45.0  # bounded wait for a live camera before offering a rescan
NO_CAMERAS_TEXT = "No cameras found - Rescan"
DETAIL_LINES = 40  # recent command output kept for "Show details"
STEP_TITLES = ("Connect", "Assign views and exposure", "Calibrate", "Record", "Review")
_CHIP_KIND = dict(zip(CameraState, ("ok", "warning", "neutral"), strict=True))
_THUMB_WIDTH = 160


def _button_row(
    labels: Mapping[Any, str], on_click: Callable[[Any], None]
) -> tuple[QWidget, dict[Any, QPushButton]]:
    """A wrapping row of buttons (wraps, so it never widens the tile)."""
    row = QWidget()
    flow = FlowLayout(row, spacing=LayoutMetrics.SPACING_SM)
    buttons: dict[Any, QPushButton] = {}
    for key, label in labels.items():
        buttons[key] = QPushButton(label)
        buttons[key].clicked.connect(lambda _=False, k=key: on_click(k))
        flow.addWidget(buttons[key])
    return row, buttons


def _page(*widgets: QWidget) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    return page


class ErrorBanner(QFrame):
    """One persistent inline banner; failures stack, nothing auto-clears."""

    def __init__(self) -> None:
        super().__init__()
        self._count = 0
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)  # messages carry raw errors
        self.label.setStyleSheet(styling.chip_style("record"))
        self.details_button = QPushButton("Show details")
        self.details_button.setCheckable(True)
        dismiss = QPushButton("Dismiss")
        dismiss.clicked.connect(self.clear)
        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        self.detail_view.hide()
        self.details_button.toggled.connect(self.detail_view.setVisible)
        row = QHBoxLayout()
        for widget in (self.label, self.details_button, dismiss):
            row.addWidget(widget, 1 if widget is self.label else 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.detail_view)
        self.hide()

    def report(self, message: str, details: str = "") -> None:
        """Show ``message``. Precondition: it is not blank."""
        require(message.strip() != "", "an error banner needs a message")
        self._count += 1
        suffix = f" ({self._count} failures)" if self._count > 1 else ""
        self.label.setText(message + suffix)
        self.detail_view.appendPlainText(f"{message}\n{details}".rstrip())
        self.show()

    def clear(self) -> None:
        """Only the operator clears the banner (Dismiss)."""
        self._count = 0
        self.detail_view.clear()
        self.details_button.setChecked(False)
        self.hide()

    def text(self) -> str:
        """The banner's one-line message."""
        return self.label.text()

    def details(self) -> str:
        """The banner's expandable details text."""
        return self.detail_view.toPlainText()


class CameraChips(QWidget):
    """Thumbnails with Live / Stalled / Missing chips from the stall detector.

    No polling of its own: it redraws on the preview's ``state_changed`` and
    ``cameras_changed`` signals; one single-shot timer bounds the bind wait.
    """

    def __init__(self, preview: PreviewPanel) -> None:
        super().__init__()
        self._preview = preview
        self._chips: dict[str, QLabel] = {}
        self._thumbs: dict[str, QLabel] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(BIND_TIMEOUT_S * 1000))
        self._timer.timeout.connect(self._bind_timed_out)
        self._cells = QWidget()
        self._flow = FlowLayout(self._cells, spacing=LayoutMetrics.SPACING_SM)
        self.rescan = QPushButton(NO_CAMERAS_TEXT)
        self.rescan.hide()
        layout = QVBoxLayout(self)
        layout.addWidget(self._cells)
        layout.addWidget(self.rescan)
        preview.state_changed.connect(lambda _active: self.refresh())
        preview.cameras_changed.connect(self.refresh)

    def set_bind_timeout(self, seconds: float) -> None:
        """Set how long binding may take before a chip reads as failed."""
        require(seconds > 0, "bind timeout must be positive", seconds)
        self._timer.setInterval(int(seconds * 1000))

    def begin_bind(self) -> None:
        """Start the bounded wait for at least one live camera."""
        self.rescan.hide()
        self._timer.start()

    def _bind_timed_out(self) -> None:
        if CameraState.LIVE not in self.states().values():
            self.rescan.show()

    def states(self) -> dict[str, CameraState]:
        """``{view: state}`` of every camera, from the preview."""
        return self._preview.camera_states()

    def chip_text(self, view: str) -> str:
        """The text on ``view``'s chip."""
        return self._chips[view].text()

    def refresh(self) -> None:
        """Add a chip for any new view and update every chip from its state."""
        states = self.states()
        for view, state in states.items():
            if view not in self._chips:
                self._add(view)
            self._chips[view].setText(f"{view}: {state.value}")
            self._chips[view].setStyleSheet(styling.chip_style(_CHIP_KIND[state]))
            frame = self._preview.frame_for(SourceRef(kind="live", view=view))
            if frame is not None:
                thumb = bgr_to_pixmap(frame).scaledToWidth(_THUMB_WIDTH)
                self._thumbs[view].setPixmap(thumb)
        if CameraState.LIVE in states.values():
            self._timer.stop()
            self.rescan.hide()

    def _add(self, view: str) -> None:
        cell = QWidget()
        column = QVBoxLayout(cell)
        self._thumbs[view], self._chips[view] = QLabel(), QLabel()
        self._chips[view].setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self._thumbs[view])
        column.addWidget(self._chips[view])
        self._flow.addWidget(cell)


class SimplePanel(QWidget):
    """The five guided steps over the shared ``CaptureRigWidget`` controller.

    Uses only the rig's public ``preview``, ``runner``, ``journey`` and
    ``toggle_preview``.
    """

    def __init__(self, rig: Any) -> None:
        super().__init__()
        self._rig = rig
        self._output: list[str] = []
        self.banner = ErrorBanner()
        self.steps = QStackedWidget()
        stepper, self.step_buttons = _button_row(
            dict(zip(Step, STEP_TITLES, strict=True)), self.go_to
        )
        self.chips = CameraChips(rig.preview)
        self.chips.rescan.clicked.connect(self._connect_cameras)
        for page in self._pages():
            self.steps.addWidget(page)
        layout = QVBoxLayout(self)
        for widget in (stepper, self.banner, self.steps):
            layout.addWidget(widget, 1 if widget is self.steps else 0)
        rig.runner.output.connect(self._remember_output)
        rig.journey.failure_noticed.connect(self._on_failure)
        self.go_to(Step.CONNECT)

    def _pages(self) -> list[QWidget]:
        connect = QPushButton("Connect cameras")
        connect.clicked.connect(self._connect_cameras)
        later = "{}: use Advanced mode until {} lands."
        return [
            _page(connect, self.chips),
            _page(QLabel(later.format("Assign views and exposure", "#16854"))),
            _page(QLabel(later.format("Calibrate", "#16854"))),
            _page(QLabel(later.format("Record", "#16850"))),
            _page(QLabel(later.format("Review", "#16850"))),
        ]

    # -- P0b interface --------------------------------------------------------
    def set_step_widget(self, step: Step, widget: QWidget) -> None:
        """Replace the page of ``step`` (P0b installs Record and Review)."""
        old = self.steps.widget(step)
        self.steps.insertWidget(step, widget)
        if old is not None:
            self.steps.removeWidget(old)
            old.deleteLater()

    def go_to(self, step: Step) -> None:
        """Show ``step``; the error banner is deliberately left as it is."""
        self.steps.setCurrentIndex(step)
        for key, button in self.step_buttons.items():
            button.setCheckable(True)
            button.setChecked(key == step)

    def current_step(self) -> Step:
        """The Simple-mode step shown now."""
        return Step(self.steps.currentIndex())

    def report_error(self, message: str, details: str = "") -> None:
        """Show ``message`` (and ``details``) in the error banner."""
        self.banner.report(message, details)

    # -- events ---------------------------------------------------------------
    def _connect_cameras(self) -> None:
        self.chips.begin_bind()
        self._rig.toggle_preview(on=True)

    def _remember_output(self, text: str) -> None:
        self._output = (self._output + text.splitlines())[-DETAIL_LINES:]

    def _on_failure(self, message: str) -> None:
        self.report_error(message, "\n".join(self._output))


class ModeShell(QWidget):
    """Simple and Advanced pages in one stack over one shared controller."""

    def __init__(self, rig: Any, *, advanced: Sequence[QWidget]) -> None:
        """The mode is kept in the rig's own settings store (``layout_store``)."""
        super().__init__(rig)
        self._settings: QSettings = rig.layout_store.settings
        self.simple = SimplePanel(rig)
        advanced_page = QWidget()
        column = QVBoxLayout(advanced_page)
        column.setContentsMargins(0, 0, 0, 0)
        for widget in advanced:
            column.addWidget(widget, 1 if widget is advanced[-1] else 0)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.simple)
        self.stack.addWidget(advanced_page)
        self.toggle = QPushButton()
        self.toggle.clicked.connect(lambda: self.set_mode(self._other()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle)
        layout.addWidget(self.stack, 1)
        saved = str(self._settings.value(MODE_KEY, DEFAULT_MODE.value))
        self.set_mode(Mode(saved) if saved in {m.value for m in Mode} else DEFAULT_MODE)

    def mode(self) -> Mode:
        """Which mode, Simple or Advanced, is shown."""
        return Mode.SIMPLE if self.stack.currentIndex() == 0 else Mode.ADVANCED

    def _other(self) -> Mode:
        return Mode.ADVANCED if self.mode() is Mode.SIMPLE else Mode.SIMPLE

    def set_mode(self, mode: Mode) -> None:
        """Flip the visible page and remember it; never touches the cameras."""
        self.stack.setCurrentIndex(0 if mode is Mode.SIMPLE else 1)
        other = self._other().value.title()
        self.toggle.setText(f"{mode.value.title()} mode (switch to {other})")
        self._settings.setValue(MODE_KEY, mode.value)
        self._settings.sync()
