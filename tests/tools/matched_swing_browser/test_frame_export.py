"""Check source identity, index and output safety at the desktop boundary."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
pytest.importorskip("PIL")

from PIL import Image
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from src.tools.matched_swing_browser.frame_export import FrameExport
from src.tools.matched_swing_browser.gui import MatchedSwingBrowserWidget


pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def animate(
    path: Path, first: str = "red", size: tuple[int, int] = (151, 75)
) -> QMovie:
    picture = Image.new("RGB", size, first)
    picture.save(
        path,
        save_all=True,
        append_images=[Image.new("RGB", size, "blue")],
        duration=[300, 400],
        loop=0,
        comment=b"omit this",
    )
    movie = QMovie(str(path))
    movie.setCacheMode(QMovie.CacheMode.CacheAll)
    movie.start()
    return movie


@pytest.fixture
def action(qtbot: Any) -> FrameExport:
    button = FrameExport()
    qtbot.addWidget(button)
    return button


def test_save_specific_source_image(action: FrameExport, tmp_path: Path) -> None:
    original = tmp_path / "lesson.gif"
    movie = animate(original)
    action.bind(movie)
    assert action.isEnabled()
    assert movie.jumpToFrame(1)

    def choose(*args: Any, **kwargs: Any) -> tuple[str, str]:
        assert movie.state() == QMovie.MovieState.Paused
        assert args[2] == "swing-image-2.png"
        return str(tmp_path / "example"), ""

    with patch.object(QFileDialog, "getSaveFileName", side_effect=choose):
        action.click()
    assert movie.currentFrameNumber() == 1
    with Image.open(tmp_path / "example.png") as img:
        assert img.mode == "RGBA" and img.size == (151, 75)
        assert img.getpixel((1, 1)) == (0, 0, 255, 255)
        assert img.info == {}


@pytest.mark.parametrize(
    "reason", ["deleted", "same-size", "switch", "exists", "wrong-suffix"]
)
def test_refuse_untrustworthy_image_or_output(
    action: FrameExport, tmp_path: Path, reason: str
) -> None:
    path = tmp_path / "sample.gif"
    movie = animate(path)
    original = path.stat()
    action.bind(movie)
    dest = tmp_path / ("report.jpg" if reason == "wrong-suffix" else "report.png")

    def choose(*args: Any, **kwargs: Any) -> tuple[str, str]:
        if reason == "deleted":
            # Release the Windows file lock without resetting the paused frame.
            device = movie.device()
            if device is not None:
                device.close()
            path.unlink()
        if reason == "same-size":
            animate(tmp_path / "other.gif", "green").stop()
            path.write_bytes((tmp_path / "other.gif").read_bytes())
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            assert path.stat().st_size == original.st_size
        if reason == "switch":
            action.bind(None)
        if reason == "exists":
            dest.write_bytes(b"keep")
        return str(dest), ""

    with (
        patch.object(QFileDialog, "getSaveFileName", side_effect=choose),
        patch.object(QMessageBox, "warning") as show,
    ):
        action.click()
        assert show.called
        if reason == "deleted":
            assert not path.exists()
            assert show.call_args.args[1] == "Image not saved"
    if reason == "exists":
        assert dest.read_bytes() == b"keep"
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_cancel_and_placeholders(action: FrameExport, tmp_path: Path) -> None:
    assert not action.isEnabled()
    movie = animate(tmp_path / "small.gif", size=(1, 1))
    action.bind(movie)
    assert not action.isEnabled()
    source = animate(tmp_path / "play.gif")
    action.bind(source)
    with (
        patch.object(QFileDialog, "getSaveFileName", return_value=("", "")),
        patch.object(QMessageBox, "warning") as show,
    ):
        action.click()
        assert not show.called
    assert not list(tmp_path.glob("*.png"))


def test_widget_clears_export_on_empty_result(qtbot: Any) -> None:
    widget = MatchedSwingBrowserWidget()
    qtbot.addWidget(widget)
    action = widget.findChild(FrameExport)
    assert action is not None
    widget.search_input.setText("no-candidate-to-save")
    assert not action.isEnabled()
    widget.cleanup()
