"""PyQt6 quick-start help panel rendering the shared capability registry.

Native widgets only (resizable, word-wrapped) so the same panel works at
desktop width and on a narrow phone-width window. Qt is imported lazily
by callers/tests; this module is only imported when a GUI is wanted.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.gui_capabilities.core import (
    GuiCapabilityRegistry,
    GuiSelectionState,
    format_tracer_style_label,
)


class QuickStartPanel(QWidget):
    """Help panel: walkthrough cards plus the tracer-style selector.

    Precondition: ``registry`` is valid. Postcondition: changing
    :attr:`tracer_combo` updates :attr:`selection`.
    """

    def __init__(
        self,
        registry: GuiCapabilityRegistry,
        selection: GuiSelectionState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        registry.validate()
        self._selection = selection

        layout = QVBoxLayout(self)
        heading = QLabel("Quick Start & Help")
        heading.setWordWrap(True)
        layout.addWidget(heading)

        self.tracer_combo = QComboBox()
        self.tracer_combo.setToolTip("Ball-flight tracer render style")
        for style in registry.tracer_styles:
            self.tracer_combo.addItem(format_tracer_style_label(style), style.value)
        current_style = self._selection.tracer_style
        self.tracer_combo.setCurrentText(format_tracer_style_label(current_style))
        self.tracer_combo.currentIndexChanged.connect(self._on_tracer_changed)
        layout.addWidget(QLabel("Tracer style"))
        layout.addWidget(self.tracer_combo)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        cards = QWidget()
        card_layout = QVBoxLayout(cards)
        for card in registry.walkthroughs:
            card_layout.addWidget(self._make_card(card.title, card.steps))
        card_layout.addStretch()
        scroll.setWidget(cards)
        layout.addWidget(scroll, stretch=1)

    @property
    def selection(self) -> GuiSelectionState:
        """Return the current validated GUI selection state."""
        return self._selection

    def _on_tracer_changed(self, index: int) -> None:
        """Update selection state when the tracer combo index changes."""
        value = self.tracer_combo.itemData(index)
        if isinstance(value, str) and value:
            self._selection = self._selection.with_tracer_style(value)

    @staticmethod
    def _make_card(title: str, steps: tuple[str, ...]) -> QWidget:
        """Build a framed walkthrough card widget for ``title`` and ``steps``."""
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        card_layout = QVBoxLayout(frame)
        title_label = QLabel(title)
        title_label.setWordWrap(True)
        card_layout.addWidget(title_label)
        for step in steps:
            step_label = QLabel(step)
            step_label.setWordWrap(True)
            card_layout.addWidget(step_label)
        return frame
