"""The way on from a Simple mode step: one button and what it waits for (#16848)."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import control_tips, styling


class NextBar(QWidget):
    """A Next button that says what is missing while it cannot be pressed.

    The stepper stays the free way to any step; this is the guided way on.
    """

    requested = pyqtSignal()

    def __init__(self, label: str, tip: str) -> None:
        """``label`` names the step this leads to; neither text may be blank."""
        super().__init__()
        require(label.strip() != "", "a Next button needs a label")
        require(tip.strip() != "", "a Next button needs a tooltip")
        self.button = QPushButton(label)
        control_tips.explain(self.button, tip)
        self.button.clicked.connect(lambda: self.requested.emit())
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)  # carries camera names
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(LayoutMetrics.SPACING_MD)
        row.addWidget(self.button)
        row.addWidget(self.note, 1)
        self.wait_for("")

    def wait_for(self, missing: str) -> None:
        """Hold the button until ``missing`` is done; blank opens it."""
        ready = not missing.strip()
        self.button.setEnabled(ready)
        self.button.setStyleSheet(styling.next_button_style(ready))
        self.note.setText(missing)
