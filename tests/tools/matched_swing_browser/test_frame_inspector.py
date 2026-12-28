"""Check the native animation clock and row-scoped cue using real GIF decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
pytest.importorskip("PIL")

from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import QComboBox, QLabel, QPushButton, QSlider

from src.tools.matched_swing_browser.frame_inspector import FrameInspector
from src.tools.matched_swing_browser.gui import MatchedSwingBrowserWidget
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def recording(
    root: Path, colors: tuple[str, ...] = ("red", "green", "blue", "yellow")
) -> QMovie:
    frames = [Image.new("RGB", (30, 15), color) for color in colors]
    path = root / f"{len(colors)}.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[500, 750, 300, 600][: len(colors)],
        loop=0,
    )
    result = QMovie(str(path))
    result.setCacheMode(QMovie.CacheMode.CacheAll)
    result.start()
    result.setPaused(True)
    return result


@pytest.fixture
def panel(qtbot: Any) -> FrameInspector:
    view = FrameInspector()
    qtbot.addWidget(view)
    view.show()
    return view


def button(panel: FrameInspector, name: str) -> QPushButton:
    item = panel.findChild(QPushButton, name)
    assert item is not None
    return item


def test_seek_and_arrow_pause_on_the_requested_image(
    panel: FrameInspector, tmp_path: Path, qtbot: Any
) -> None:
    movie = recording(tmp_path)
    panel.bind(movie)
    slider = panel.findChild(QSlider)
    text = panel.findChild(QLabel, "gifPosition")
    assert slider and text
    assert text.text() == "GIF image 1 of 4"
    assert not button(panel, "previousImage").isEnabled()
    movie.setPaused(False)
    qtbot.keyClick(slider, Qt.Key.Key_End)
    assert movie.currentFrameNumber() == 3 and movie.state() == QMovie.MovieState.Paused
    assert text.text() == "GIF image 4 of 4"
    assert not button(panel, "nextImage").isEnabled()
    button(panel, "previousImage").click()
    assert movie.currentPixmap().toImage().pixelColor(3, 3).blue() == 255
    assert text.text() == "GIF image 3 of 4"
    qtbot.keyClick(slider, Qt.Key.Key_Home)
    assert movie.currentFrameNumber() == 0


def test_rate_does_not_move_paused_frame_or_change_count(
    panel: FrameInspector, tmp_path: Path
) -> None:
    movie = recording(tmp_path)
    panel.bind(movie)
    rate = panel.findChild(QComboBox)
    assert rate is not None and rate.currentData() == 100
    for percent in [25, 50, 75, 100]:
        rate.setCurrentIndex(rate.findData(percent))
        assert movie.speed() == percent
        assert (
            movie.currentFrameNumber() == 0
            and movie.state() == QMovie.MovieState.Paused
        )


def test_pin_and_return_cannot_cross_recordings(
    panel: FrameInspector, tmp_path: Path
) -> None:
    first = recording(tmp_path)
    panel.bind(first)
    back = button(panel, "returnImage")
    assert not back.isEnabled()
    button(panel, "nextImage").click()
    button(panel, "pinImage").click()
    assert "2" in back.text()
    first.jumpToFrame(3)
    first.setPaused(False)
    back.click()
    assert first.currentFrameNumber() == 1 and first.state() == QMovie.MovieState.Paused
    second = recording(tmp_path, ("blue", "red"))
    panel.bind(second)
    first.jumpToFrame(3)
    assert not back.isEnabled() and "2" not in back.text()
    text = panel.findChild(QLabel, "gifPosition")
    assert text and text.text() == "GIF image 1 of 2"
    panel.bind(None)
    assert panel.isHidden()
    assert text.text() == ""


def test_static_files_do_not_offer_motion(
    panel: FrameInspector, tmp_path: Path
) -> None:
    still = recording(tmp_path, ("green",))
    panel.bind(still)
    assert panel.isHidden()


def test_widget_integrates_and_clears_on_filter(qtbot: Any, tmp_path: Path) -> None:
    model = MatchedSwingBrowserModel(tmp_path)
    row = MatchedSwingBrowserModel().load_ledger()[0]
    rows = []
    for counter, source in enumerate(
        [recording(tmp_path), recording(tmp_path, ("green", "blue"))]
    ):
        source.stop()
        artifact = row.artefacts.model_copy(
            update={"gif": Path(source.fileName()).name}
        )
        rows.append(
            row.model_copy(
                update={
                    "receipt_path": f"example-{counter}.json",
                    "artefacts": artifact,
                }
            )
        )
    with patch.object(model, "load_ledger", return_value=rows):
        widget = MatchedSwingBrowserWidget(model=model)
    qtbot.addWidget(widget)
    inspector = widget.findChild(FrameInspector)
    assert inspector is not None
    assert widget.movie and widget.movie.frameCount() == 4
    assert not inspector.isHidden()
    button(inspector, "nextImage").click()
    assert widget.movie.state() == QMovie.MovieState.Paused
    button(inspector, "pinImage").click()
    widget.search_input.setText("example-1")
    assert widget.movie and widget.movie.frameCount() == 2
    assert not button(inspector, "returnImage").isEnabled()
    widget.search_input.setText("no-matching-run-in-the-ledger")
    assert inspector.isHidden() and widget.movie is None
    widget.cleanup()
