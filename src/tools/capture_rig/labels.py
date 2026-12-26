"""A label that shrinks instead of widening the tile (#9846).

Qt sizes a ``QLabel`` to the whole of its text, so one long string — a
session path in the header, a step title in the rail — becomes a floor under
the entire window. :class:`ElidedLabel` reports no minimum width at all,
draws as much of its text as fits with an ellipsis, and always carries the
whole of it in the tooltip, so nothing is lost by making the tile narrow.
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtGui import QFontMetrics, QHelpEvent, QResizeEvent
from PyQt6.QtWidgets import (
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QToolTip,
    QWidget,
)

_WIDE_LABEL_PX = 1000


class ElidedLabel(QLabel):
    """A label that elides its text rather than widening its parent.

    Invariant: :attr:`full_text` is what the label means; ``text()`` is what
    fits at the current width.
    """

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text: str) -> None:
        """Replace the text; the label re-elides at its current width.

        Postcondition: :attr:`full_text` is ``text`` and the tooltip carries
        it whole.
        """
        self.full_text = text
        self.setToolTip(text)
        self.updateGeometry()
        self._elide()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """Room for the whole text, so a label that shrank can grow back."""
        width = QFontMetrics(self.font()).horizontalAdvance(self.full_text)
        margins = self.contentsMargins()
        return QSize(
            width + margins.left() + margins.right() + 1, super().sizeHint().height()
        )

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """Zero width: a floor must come from controls, never from prose."""
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, a0: QResizeEvent | None) -> None:  # noqa: N802 (Qt API)
        """Fit the text to the new width."""
        super().resizeEvent(a0)
        self._elide()

    def _elide(self) -> None:
        metrics = QFontMetrics(self.font())
        fitted = metrics.elidedText(
            self.full_text, Qt.TextElideMode.ElideRight, self.width()
        )
        if fitted != self.text():
            self.setText(fitted)


class ElidedButton(QPushButton):
    """A button that shortens its text rather than widening its parent.

    Fonts differ between machines, so a pane sized for one font would clip a
    button measured in another. Invariant: :attr:`full_text` is the button's
    whole label, and also what a screen reader says.
    """

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.full_text = text
        self.setAccessibleName(text)
        # A push button's own policy makes its preferred width a minimum.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def hover_text(self) -> str:
        """The tooltip, opening with the whole label while it is shortened."""
        tip = self.toolTip()
        if self.text() == self.full_text or self.full_text in tip:
            return tip
        return f"{self.full_text}\n{tip}" if tip else self.full_text

    def event(self, e: QEvent | None) -> bool:
        """Show :meth:`hover_text` as the tooltip."""
        if isinstance(e, QHelpEvent) and e.type() == QEvent.Type.ToolTip:
            QToolTip.showText(e.globalPos(), self.hover_text(), self)
            return True
        return super().event(e)

    def _frame(self) -> int:
        """Width the style adds around the text.

        Asked for a wide label, not the one on show: a style gives a short or
        empty button a minimum width, which is not frame.
        """
        option = QStyleOptionButton()
        self.initStyleOption(option)
        style = self.style()
        if style is None:
            return 0
        probe = QSize(_WIDE_LABEL_PX, self.fontMetrics().height())
        kind = QStyle.ContentsType.CT_PushButton
        padded = style.sizeFromContents(kind, option, probe, self)
        return padded.width() - _WIDE_LABEL_PX

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """Room for the whole label, so a shortened button can grow back."""
        whole = self.fontMetrics().horizontalAdvance(self.full_text)
        return QSize(self._frame() + whole + 1, super().sizeHint().height())  # rounding

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """Zero width: the label shortens instead."""
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, a0: QResizeEvent | None) -> None:  # noqa: N802 (Qt API)
        """Fit the label to the new width."""
        super().resizeEvent(a0)
        fitted = self.fontMetrics().elidedText(
            self.full_text,
            Qt.TextElideMode.ElideRight,
            max(0, self.width() - self._frame()),
        )
        if fitted != self.text():
            self.setText(fitted)
