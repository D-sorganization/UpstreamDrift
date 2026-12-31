"""Synthetic decoder checks for the matched animation transport (#17815)."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("PyQt6.QtGui")
pytest.importorskip("pytestqt")

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import QLabel

from src.tools.matched_swing_browser.gui import MatchedSwingBrowserWidget
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel
from src.tools.matched_swing_browser.playback import AnimationPlayback

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def browser(qtbot):
    model = Mock(wraps=MatchedSwingBrowserModel())
    model.load_ledger.return_value = []
    widget = MatchedSwingBrowserWidget(model=model)
    qtbot.addWidget(widget)
    return widget


def load(browser, tmp_path: Path, name="test", count=3):
    path = tmp_path / f"{name}.gif"
    images = [Image.new("RGB", (96, 48), c) for c in ("red", "blue", "green")]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:count],
        duration=[120, 420, 180][:count],
        loop=0,
    )
    browser._model.resolve_artifact_path.return_value = path
    browser._load_gif_artifact(Mock())
    return browser.playback


def test_reverse_step_and_rate_keep_one_movie(browser, tmp_path):
    control = load(browser, tmp_path)
    movie = browser.movie
    assert isinstance(control, AnimationPlayback)
    assert movie.state() == QMovie.MovieState.Running
    assert control.seek_key("End")
    assert movie.currentFrameNumber() == 2
    assert movie.state() == QMovie.MovieState.Paused
    assert control.set_rate(50)
    assert movie.currentFrameNumber() == 2
    assert movie.state() == QMovie.MovieState.Paused
    assert control.seek_key("Left")
    assert movie.currentFrameNumber() == 1
    assert movie.currentImage().pixelColor(0, 0).blue() == 255
    assert 700 < movie.nextFrameDelay() <= 840
    assert control.seek_key("Home")
    assert 100 < movie.nextFrameDelay() <= 240
    assert control.seek_key("Right")
    assert control.seek(2)
    browser._on_play_gif()
    assert movie.state() == QMovie.MovieState.Running
    assert control.set_rate(25)
    assert browser.movie is movie and movie.currentFrameNumber() == 2
    assert movie.state() == QMovie.MovieState.Running
    assert control.next_image() is False
    assert movie.state() == QMovie.MovieState.Paused
    assert control.previous_image()
    browser._on_restart_gif()
    assert movie.currentFrameNumber() == 0 and movie.speed() == 25


def test_compact_description_and_stale_selection(browser, tmp_path):
    old = load(browser, tmp_path)
    movie = browser.movie
    view = browser.findChild(QLabel, "playbackView")
    for width in (280, 420):
        view.resize(width, 320)
        assert old.seek(1)
        assert old.set_rate(50)
        assert view.accessibleDescription() == "Animation image 2 of 3 · Rate 50%"
        assert view.toolTip() == view.accessibleDescription()
    movie.stop()
    movie.finished.emit()
    current = load(browser, tmp_path, "new")
    assert current.seek(0)
    movie.frameChanged.emit(2)
    assert not old.seek(1) and not old.set_rate(25)
    QCoreApplication.processEvents()
    assert browser.movie.currentFrameNumber() == 0
    assert view.accessibleDescription() == "Animation image 1 of 3 · Rate 100%"
    browser._clear_details()
    assert not current.next_image() and not view.toolTip()


def test_empty_single_and_bad_commands(browser, tmp_path):
    assert not browser.playback.seek(0)
    assert not browser.playback.set_rate(25)
    still = load(browser, tmp_path, count=1)
    assert not still.next_image() and not still.previous_image()
    assert not still.set_rate(50)
    assert "Still image" in still.description
    assert not still.seek_key("Tab")
    for invalid in (-1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            still.seek(invalid)
    for bad in (True, 0, -1, 101, 0.5):
        with pytest.raises((TypeError, ValueError)):
            still.set_rate(bad)


def test_queued_finish_cannot_resume_a_seek(browser, tmp_path):
    control = load(browser, tmp_path)
    movie = browser.movie
    movie.stop()
    movie.finished.emit()
    assert control.seek(1)
    QCoreApplication.processEvents()
    assert movie.state() == QMovie.MovieState.Paused
    assert movie.currentFrameNumber() == 1
    assert not control.seek(3)
    assert movie.currentFrameNumber() == 1
    browser._model.resolve_artifact_path.return_value = tmp_path / "absent.gif"
    browser._load_gif_artifact(Mock())
    assert browser.movie is None
    assert not control.seek_key("Home")
