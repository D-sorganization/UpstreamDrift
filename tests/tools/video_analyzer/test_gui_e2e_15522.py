"""Offscreen QTest end-to-end flows for the Video Analyzer window (#15522).

The real ``VideoAnalyzerWindow`` and ``MainWidget`` are launched and driven
with QTest mouse clicks and key input.  MediaPipe pose estimation is the only
stand-in: it is an optional runtime dependency, so ``SwingAnalyzer``'s
``analyze_video`` boundary is patched to return deterministic metrics (or a
real failure) while every widget, signal, worker thread and state transition
in between is real.

Scope: window launch, file selection, the asynchronous analysis lifecycle,
failure surfacing and invalid input.  This does not certify pose-estimation
numerics or native rendering.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYTEST_QT_API", "pyqt6")
pytest.importorskip("pytestqt")
try:
    import PyQt6.QtCore as qtcore
    import PyQt6.QtTest  # noqa: F401
    import PyQt6.QtWidgets  # noqa: F401
except (ImportError, OSError) as exc:
    pytest.skip(f"PyQt6 not loadable: {exc}", allow_module_level=True)
if not isinstance(qtcore.PYQT_VERSION_STR, str):
    pytest.skip("Real PyQt6 required", allow_module_level=True)

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QFileDialog, QWidget  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.video_analyzer.analyzer import SwingAnalyzer  # noqa: E402
from src.tools.video_analyzer.gui import (  # noqa: E402
    MainWidget,
    VideoAnalyzerWindow,
    get_dockable_ui,
)
from src.tools.video_analyzer.types import PostureMetrics  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.ui, pytest.mark.headless_safe]


@pytest.fixture
def window(qtbot: QtBot) -> Iterator[VideoAnalyzerWindow]:
    """Launch the production Video Analyzer window and close cleanly."""
    launched = get_dockable_ui()
    qtbot.addWidget(launched)
    try:
        launched.resize(1024, 720)
        launched.show()
        qtbot.waitUntil(launched.isVisible)
        yield launched
    finally:
        launched.main_widget.cleanup()
        launched.close()


def _click(widget: QWidget) -> None:
    """Static Qt call, cast around incomplete PyQt6 stub signatures."""
    click = cast(Callable[..., None], QTest.mouseClick)
    click(widget, Qt.MouseButton.LeftButton)


def _fake_video(folder: Path) -> Path:
    """A file that exists on disk; the GUI layer never decodes it directly."""
    video = folder / "swing.mp4"
    video.write_bytes(b"not a real container, just a path for the GUI layer")
    return video


def _choose_video(
    window: VideoAnalyzerWindow, monkeypatch: pytest.MonkeyPatch, path: Path | None
) -> None:
    """Replace only the OS picker, then click the real Choose Video button."""
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(
            lambda *args, **kwargs: (
                str(path) if path is not None else "",
                "Video files (*.mp4 *.mov *.avi *.mkv);;All files (*)",
            )
        ),
    )
    _click(window.main_widget.choose_button)


def test_launch_shows_real_controls_with_analyze_disabled(
    window: VideoAnalyzerWindow, qtbot: QtBot
) -> None:
    """The tile opens a working window, not a placeholder, and gates Analyze."""
    widget = window.main_widget
    assert isinstance(widget, MainWidget)
    assert window.windowTitle() == "Video Analyzer"
    assert window.menuBar() is not None
    assert widget.choose_button.isEnabled()
    assert not widget.analyze_button.isEnabled()
    assert widget.status_label.text() == "Choose a video to analyze."
    assert widget.report_text.isReadOnly()
    assert widget.report_text.toPlainText() == ""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            SwingAnalyzer,
            "analyze_video",
            lambda self, path: pytest.fail("disabled Analyze must not run"),
        )
        _click(widget.analyze_button)  # Qt delivers no click to a disabled button
    qtbot.wait(50)
    assert widget.status_label.text() == "Choose a video to analyze."


def test_choose_video_then_analyze_presents_metrics(
    window: VideoAnalyzerWindow,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Choose via the real button, Analyze, and observe the completed result."""
    widget = window.main_widget
    video = _fake_video(tmp_path)
    analyzed: list[Path] = []

    def _fake_analyze(self: SwingAnalyzer, path: str | Path) -> PostureMetrics:
        analyzed.append(Path(path))
        return PostureMetrics(head_stability=64.0)

    monkeypatch.setattr(SwingAnalyzer, "analyze_video", _fake_analyze)

    _choose_video(window, monkeypatch, video)
    assert widget.path_label.text() == str(video)
    assert widget.analyze_button.isEnabled()
    assert widget.status_label.text() == "Ready to analyze."

    _click(widget.analyze_button)
    qtbot.waitUntil(
        lambda: widget.status_label.text() == "Analysis complete.", timeout=5000
    )

    assert analyzed == [video]
    assert "64.0" in widget.report_text.toPlainText()
    assert widget.action_bar.status_label.text() == "Analyze: complete."
    assert widget.analyze_button.isEnabled()  # trigger re-enabled on completion
    assert not widget.action_bar.cancel_button.isEnabled()
    assert not widget.action_bar.progress_bar.isVisible()


def test_choose_dialog_cancel_leaves_state_untouched(
    window: VideoAnalyzerWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dismissing the picker must not enable Analyze or claim a selection."""
    widget = window.main_widget
    _choose_video(window, monkeypatch, None)
    assert widget.path_label.text() == "No video selected."
    assert not widget.analyze_button.isEnabled()
    assert widget.status_label.text() == "Choose a video to analyze."


def test_directory_selection_is_rejected_and_keeps_previous_video(
    window: VideoAnalyzerWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory exists on disk but is not a video: reject it at the boundary."""
    widget = window.main_widget
    video = _fake_video(tmp_path)
    _choose_video(window, monkeypatch, video)
    assert widget.analyze_button.isEnabled()

    _choose_video(window, monkeypatch, tmp_path)
    assert widget.path_label.text() == str(video)
    assert "not a video file" in widget.status_label.text()
    assert widget.analyze_button.isEnabled()

    with pytest.raises(ValueError, match="not a video file"):
        widget.set_video_path(tmp_path)


def test_analysis_failure_is_surfaced_and_controls_recover(
    window: VideoAnalyzerWindow,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing MediaPipe stack reports honestly and re-enables retry."""
    widget = window.main_widget
    _choose_video(window, monkeypatch, _fake_video(tmp_path))

    def _boom(self: SwingAnalyzer, path: str | Path) -> PostureMetrics:
        raise RuntimeError("MediaPipe (>=0.10, Tasks API) is not installed")

    monkeypatch.setattr(SwingAnalyzer, "analyze_video", _boom)

    _click(widget.analyze_button)
    qtbot.waitUntil(
        lambda: "Analysis failed" in widget.status_label.text(), timeout=5000
    )
    assert "MediaPipe" in widget.status_label.text()
    assert "MediaPipe" in widget.report_text.toPlainText()
    assert widget.analyze_button.isEnabled()
    assert not widget.action_bar.cancel_button.isEnabled()


def test_cancel_while_running_reports_cancelled_and_recovers(
    window: VideoAnalyzerWindow,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real Cancel click on a running worker ends in a cancelled, usable UI."""
    widget = window.main_widget
    _choose_video(window, monkeypatch, _fake_video(tmp_path))
    release = threading.Event()

    def _slow_analyze(self: SwingAnalyzer, path: str | Path) -> PostureMetrics:
        release.wait(5)
        return PostureMetrics(head_stability=1.0)

    monkeypatch.setattr(SwingAnalyzer, "analyze_video", _slow_analyze)

    try:
        _click(widget.analyze_button)
        qtbot.waitUntil(
            lambda: widget.action_bar.cancel_button.isEnabled(), timeout=5000
        )
        assert not widget.analyze_button.isEnabled()

        _click(widget.action_bar.cancel_button)
        assert widget.action_bar.status_label.text() == "Analyze: cancelling..."
        assert not widget.action_bar.cancel_button.isEnabled()
    finally:
        release.set()

    qtbot.waitUntil(
        lambda: "cancelled" in widget.action_bar.status_label.text().lower(),
        timeout=5000,
    )
    assert widget.analyze_button.isEnabled()
