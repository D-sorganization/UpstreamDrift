"""Check boxes and radio buttons whose text wraps in a narrow pane (#16848).

Qt's own never wrap, so the longest one sets how narrow its pane can be, and that
length depends on the fonts of the machine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QFontMetrics, QResizeEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QRadioButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
)

if TYPE_CHECKING:
    _Button = QCheckBox  # initStyleOption is not on their common base
else:
    _Button = object


def wrap_text(text: str, metrics: QFontMetrics, width: int) -> str:
    """``text`` with line breaks so each line fits ``width``, never inside a word."""
    lines: list[str] = []
    for word in text.split():
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and metrics.horizontalAdvance(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return "\n".join(lines)


class _WrapText(_Button):
    """Draws a button's text on as many lines as its width needs.

    ``text()`` stays the plain text, so nothing that reads the button changes.
    """

    _CONTENTS: ClassVar[QStyle.SubElement]

    def _text_size(self, text: str) -> QSize:
        return self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, text)

    def _lines(self) -> str:
        """The text as drawn at the current width."""
        option = QStyleOptionButton()
        self.initStyleOption(option)
        return option.text or ""

    def initStyleOption(self, option: QStyleOptionButton | None) -> None:
        """Hand the style the wrapped text to draw."""
        super().initStyleOption(option)
        style = self.style()
        if option is not None and style is not None:
            room = style.subElementRect(self._CONTENTS, option, self).width()
            option.text = wrap_text(self.text(), self.fontMetrics(), room)

    def minimumSizeHint(self) -> QSize:
        """As narrow as the longest word."""
        hint = super().sizeHint()
        words = "\n".join(self.text().split())
        spare = self._text_size(self.text()).width() - self._text_size(words).width()
        return QSize(hint.width() - max(spare, 0), hint.height())

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Reserve the height of every line; a tab widget passes on no other."""
        super().resizeEvent(event)
        extra = (
            self._text_size(self._lines()).height()
            - self._text_size(self.text()).height()
        )
        needed = super().sizeHint().height() + max(extra, 0)
        if needed != self.minimumHeight():
            self.setMinimumHeight(needed)


class WrapCheckBox(_WrapText, QCheckBox):
    """A check box whose text wraps."""

    _CONTENTS = QStyle.SubElement.SE_CheckBoxContents

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)


class WrapRadioButton(_WrapText, QRadioButton):
    """A radio button whose text wraps."""

    _CONTENTS = QStyle.SubElement.SE_RadioButtonContents

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
