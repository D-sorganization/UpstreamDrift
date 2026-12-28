"""Frame stepping and local coaching cues on the native GIF clock."""

from __future__ import annotations

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)


class FrameInspector(QWidget):
    """Show decoded animation positions without assigning measurement times."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._movie: QMovie | None = None
        self._pin: int | None = None
        self._count = 0
        self._position = QLabel(self)
        self._position.setObjectName("gifPosition")
        self._position.setToolTip(
            "One-based GIF image number. Labels inside the image may follow a different clock."
        )
        self._rate = QComboBox(self)
        self._rate.setAccessibleName("GIF playback speed")
        for speed in (25, 50, 75, 100):
            self._rate.addItem(f"{speed / 100:g}×", speed)
        self._rate.setCurrentIndex(self._rate.findData(100))
        self._rate.currentIndexChanged.connect(self._change_rate)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setAccessibleName("GIF image")
        self._slider.setTracking(False)
        self._slider.sliderPressed.connect(self._pause)
        self._slider.valueChanged.connect(self._seek)

        self._previous = self._button("Previous", "previousImage")
        self._previous.clicked.connect(lambda: self._step(-1))
        self._next = self._button("Next", "nextImage")
        self._next.clicked.connect(lambda: self._step(1))
        self._mark = self._button("Pin image", "pinImage")
        self._mark.clicked.connect(self._remember)
        self._back = self._button("Return", "returnImage")
        self._back.clicked.connect(self._return)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._position, 0, 0)
        layout.addWidget(self._rate, 0, 1)
        layout.addWidget(self._slider, 1, 0, 1, 2)
        layout.addWidget(self._previous, 2, 0)
        layout.addWidget(self._next, 2, 1)
        layout.addWidget(self._mark, 3, 0)
        layout.addWidget(self._back, 3, 1)
        self.bind(None)

    def _button(self, text: str, name: str) -> QPushButton:
        button = QPushButton(text, self)
        button.setObjectName(name)
        return button

    def bind(self, movie: QMovie | None) -> None:
        """Forget the prior cue and listen only to the selected movie."""
        if self._movie is not None:
            self._movie.frameChanged.disconnect(self._sync)
        self._movie = None
        self._pin = None
        self._back.setText("Return")
        self._back.setEnabled(False)
        self._position.clear()
        self._count = movie.frameCount() if movie is not None else 0
        if movie is None or self._count < 2:
            self.hide()
            return
        self._movie = movie
        self._change_rate()
        with QSignalBlocker(self._slider):
            self._slider.setRange(1, self._count)
        movie.frameChanged.connect(self._sync)
        self._sync()
        self.show()

    def _sync(self) -> None:
        if self._movie is None:
            return
        index = self._movie.currentFrameNumber()
        available = 0 <= index < self._count
        self._previous.setEnabled(available and index > 0)
        self._next.setEnabled(available and index < self._count - 1)
        self._mark.setEnabled(available)
        if not available:
            self._position.setText("Image unavailable")
            return
        self._position.setText(f"GIF image {index + 1} of {self._count}")
        with QSignalBlocker(self._slider):
            self._slider.setValue(index + 1)

    def _change_rate(self) -> None:
        if self._movie is not None:
            self._movie.setSpeed(self._rate.currentData())

    def _pause(self) -> None:
        if self._movie is not None:
            self._movie.setPaused(True)

    def _seek(self, number: int) -> None:
        movie = self._movie
        if movie is None or not 1 <= number <= self._count:
            return
        self._pause()
        reached = movie.jumpToFrame(number - 1)
        self._sync()
        if not reached or movie.currentFrameNumber() != number - 1:
            self._position.setText("Seek unavailable")

    def _step(self, direction: int) -> None:
        if self._movie is not None:
            self._seek(self._movie.currentFrameNumber() + 1 + direction)

    def _remember(self) -> None:
        if self._movie is None:
            return
        self._pause()
        number = self._movie.currentFrameNumber() + 1
        if 1 <= number <= self._count:
            self._pin = number
            self._back.setText(f"Return to {number}")
            self._back.setEnabled(True)

    def _return(self) -> None:
        if self._pin is not None:
            self._seek(self._pin)
