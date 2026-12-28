"""Responsive run details and proportional playback for the desktop browser."""

from __future__ import annotations
from html import escape

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QMovie, QResizeEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QWidget,
)


class AuditField(QLineEdit):
    """Keep long paths and hashes selectable without widening the pane."""

    def __init__(self, title: str, initial: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAccessibleName(title)
        self.setReadOnly(True)
        self.setFrame(False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.textChanged.connect(self._show_start)
        self.setText(initial)

    def _show_start(self, value: str) -> None:
        self.setCursorPosition(0)
        self.setToolTip(f"<qt>{escape(value)}</qt>")


class DetailScroll(QScrollArea):
    """Reflow pairs as a group when the enclosing splitter narrows."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._grids: list[tuple[QGridLayout, tuple[QWidget, ...], int]] = []
        self._compact: bool | None = None

    def adaptive(self, card: QGroupBox, group_size: int) -> QGroupBox:
        """Register a row-major grid of buttons or label/value pairs."""
        grid = card.layout()
        if not isinstance(grid, QGridLayout) or group_size not in (1, 2):
            raise ValueError("Expected a grid of actions or metric pairs.")
        cells = tuple(
            widget
            for i in range(grid.count())
            if (item := grid.itemAt(i)) is not None
            and (widget := item.widget()) is not None
        )
        if not cells or len(cells) % group_size or len(cells) != grid.count():
            raise ValueError("Grid must contain complete groups of widgets.")
        self._grids.append((grid, cells, group_size))
        return card

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Keep label/value pairs together and preserve the original tab order."""
        compact = self.width() < self.fontMetrics().horizontalAdvance("0") * 62
        if self._compact != compact:
            self._compact = compact
            for grid, cells, group_size in self._grids:
                columns = group_size if compact else 2 * group_size
                for widget in cells:
                    grid.removeWidget(widget)
                for index, widget in enumerate(cells):
                    grid.addWidget(widget, *divmod(index, columns))
        super().resizeEvent(event)


class PlaybackView(QLabel):
    """Fit only the displayed pixmap, leaving QMovie's frame and clock intact."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__("No visual playback artifact available", parent)
        self.setObjectName("playbackView")
        self.setAccessibleName("Swing playback")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setWordWrap(True)
        self.setMinimumHeight(180)
        self.setStyleSheet("background: #172321; color: #f3f7f4; border-radius: 5px;")
        self._source: QMovie | None = None

    def height_control(self) -> QHBoxLayout:
        """Let a coach change the viewport independently of the playback clock."""
        layout = QHBoxLayout()
        label = QLabel("&Player height")
        choice = QComboBox()
        choice.setObjectName("playbackHeight")
        label.setBuddy(choice)
        for size in (240, 320, 480, 800):
            choice.addItem(f"{size} px", size)
        choice.currentIndexChanged.connect(
            lambda: self.setFixedHeight(choice.currentData())
        )
        choice.setCurrentIndex(choice.findData(320))
        layout.addWidget(label)
        layout.addWidget(choice)
        layout.addStretch()
        return layout

    def sizeHint(self) -> QSize:
        """Use a stable viewport regardless of the incoming image resolution."""
        return QSize(420, 320)

    def minimumSizeHint(self) -> QSize:
        """Allow the detail pane to shrink below the source dimensions."""
        return QSize(0, 180)

    def watch(self, movie: QMovie) -> None:
        """Follow the host's live movie, including finite-loop restarts."""
        self.release()
        self._source = movie
        movie.frameChanged.connect(self._render)
        self._render()

    def release(self) -> None:
        """Detach the old source before another row can draw a frame."""
        if self._source is not None:
            self._source.frameChanged.disconnect(self._render)
            self._source = None
        self.clear()
        self.setAccessibleDescription("")

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """A paused resize uses the same decoded frame as live playback."""
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        source = self._source
        if source is None:
            return
        frame = source.currentPixmap()
        if frame.isNull():
            self._message("No decoded frame available")
            return
        if frame.width() == 1 and frame.height() == 1:
            self._message("One-pixel placeholder\nNo visible swing in this file")
            return
        size = self.contentsRect().size()
        if size.isEmpty():
            return
        ratio = self.devicePixelRatioF()
        fitted = frame.scaled(
            size * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        fitted.setDevicePixelRatio(ratio)
        self.setPixmap(fitted)
        self.setAccessibleDescription(
            "Still image" if source.frameCount() == 1 else "Swing animation"
        )

    def _message(self, text: str) -> None:
        self.setText(text)
        self.setAccessibleDescription(text)
