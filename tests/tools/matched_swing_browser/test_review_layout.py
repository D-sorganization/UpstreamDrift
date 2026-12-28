"""Exercise the desktop inspector at actual splitter widths with decoded frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
pytest.importorskip("PIL")

from PIL import Image
from PyQt6.QtGui import QImage, QMovie
from PyQt6.QtWidgets import QLineEdit, QLabel, QScrollArea, QSplitter

from src.tools.matched_swing_browser.gui import MatchedSwingBrowserWidget

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def viewer(qtbot: Any) -> MatchedSwingBrowserWidget:
    widget = MatchedSwingBrowserWidget()
    qtbot.addWidget(widget)
    widget.show()
    return widget


@pytest.mark.parametrize("large_text", [False, True])
def test_resize_and_audit_text(
    viewer: MatchedSwingBrowserWidget, qtbot: Any, large_text: bool
) -> None:
    if large_text:
        font = viewer.font()
        font.setPixelSize(16)
        viewer.setFont(font)
    scroll = viewer.findChild(QScrollArea)
    splitter = viewer.findChild(QSplitter)
    assert scroll is not None and splitter is not None
    bar = scroll.horizontalScrollBar()
    assert bar is not None
    player = viewer.findChild(QLabel, "playbackView")
    assert player is not None
    for width in (1400, 768, 680, 960, 1440):
        viewer.resize(width, 720)
        splitter.setSizes([int(width * 0.4), int(width * 0.6)])
        qtbot.waitUntil(lambda: bar.maximum() == 0, timeout=900)
        assert viewer.width() == width
        assert player.height() >= 300 and player.width() >= 280
        assert viewer.badge_label.isVisible()
        assert viewer.badge_label.width() >= viewer.badge_label.sizeHint().width()
    path = viewer.findChild(QLineEdit, "receiptPath")
    assert path is not None and path.isReadOnly()
    path.selectAll()
    cell = viewer.table.item(0, 6)
    assert cell is not None and path.selectedText() == cell.text()


def _red(frame: QImage, x: int, y: int) -> bool:
    color = frame.pixelColor(x, y)
    return color.red() > 235 and color.blue() < 20


def test_paused_landscape_frame_is_neither_cropped_nor_stretched(
    viewer: MatchedSwingBrowserWidget, tmp_path: Path, qtbot: Any
) -> None:
    from src.tools.matched_swing_browser.review_layout import PlaybackView

    images = [Image.new("RGB", (800, 400), color) for color in ["red", "blue"]]
    path = tmp_path / "landscape.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=600, loop=0)
    movie = QMovie(str(path))
    view = PlaybackView(viewer)
    view.resize(310, 240)
    view.show()
    view.watch(movie)
    movie.start()
    movie.setPaused(True)
    for width in [310, 440, 300]:
        view.resize(width, 240)
        frame = view.grab().toImage()
        assert (
            movie.currentFrameNumber() == 0
            and movie.state() == QMovie.MovieState.Paused
        )

        middle = frame.height() // 2
        occupied = sum(
            _red(frame, frame.width() // 2, i) for i in range(frame.height())
        )
        assert abs(occupied - frame.width() / 2) <= 2
        assert _red(frame, 2, middle) and _red(frame, frame.width() - 3, middle)
    assert movie.jumpToFrame(1)
    image = view.grab().toImage()
    assert image.pixelColor(image.width() // 2, image.height() // 2).blue() > 235
    view.release()
    image = view.grab().toImage()
    assert image.pixelColor(image.width() // 2, image.height() // 2).blue() < 235


@pytest.mark.parametrize(
    ("size", "message"), [((1, 1), "placeholder"), ((20, 20), "still")]
)
def test_describes_a_single_image(
    viewer: MatchedSwingBrowserWidget,
    tmp_path: Path,
    size: tuple[int, int],
    message: str,
) -> None:
    from src.tools.matched_swing_browser.review_layout import PlaybackView

    path = tmp_path / "image.gif"
    Image.new("RGB", size, "green").save(path)
    view = PlaybackView(viewer)
    movie = QMovie(str(path))
    view.watch(movie)
    movie.start()
    assert message in view.accessibleDescription().lower()
    if size == (1, 1):
        assert message in view.text().lower()
    view.release()
    assert not view.accessibleDescription()


def test_no_artifact_removes_prior_frame(viewer: MatchedSwingBrowserWidget) -> None:
    viewer.search_input.setText("unmatched-input-for-playback-layout")
    label = viewer.findChild(QLabel, "playbackView")
    assert label is not None
    assert viewer.movie is None
    assert "No visual playback" in label.text()


def test_coach_can_change_height_without_replacing_the_player(
    viewer: MatchedSwingBrowserWidget, qtbot: Any
) -> None:
    from PyQt6.QtWidgets import QComboBox

    height = viewer.findChild(QComboBox, "playbackHeight")
    view = viewer.findChild(QLabel, "playbackView")
    assert height is not None and view is not None
    source = viewer.movie
    assert height.currentData() == 320
    for target in (480, 800, 240, 320):
        height.setCurrentIndex(height.findData(target))
        assert view.height() == target
        assert viewer.movie is source
