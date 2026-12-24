"""Simple mode shows each camera's live picture where it is needed (#16848)."""

from __future__ import annotations

import os
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.layout_model import SourceRef  # noqa: E402
from src.tools.capture_rig.live_pictures import (  # noqa: E402
    NO_PICTURE,
    LiveGrid,
    LivePicture,
)
from src.tools.capture_rig.preview import CameraState, PreviewPanel  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode, Step  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

BLACK, WHITE = 0, 255


class FakePreview:
    """The three reads a picture needs, under the test's control."""

    def __init__(self, *views: str) -> None:
        self.states = dict.fromkeys(views, CameraState.LIVE)
        self.watching = False
        self.shade = BLACK

    def camera_states(self) -> dict[str, CameraState]:
        return dict(self.states)

    def frame_for(self, _source: SourceRef) -> np.ndarray:
        return np.full((90, 160, 3), self.shade, dtype=np.uint8)


def _worker() -> Any:
    """A camera thread that has already finished."""
    worker = MagicMock()
    worker.wait.return_value = True
    return worker


def _shade(picture: LivePicture) -> int:
    pixmap = picture.pixmap()
    return pixmap.toImage().pixelColor(pixmap.width() // 2, 5).red()


def _shown(qtbot: QtBot, preview: FakePreview) -> LivePicture:
    picture = LivePicture(preview, "cam_a")
    qtbot.addWidget(picture)
    picture.resize(320, 200)
    picture.show()
    return picture


def test_the_picture_keeps_moving(qtbot: QtBot) -> None:
    """The thumbnails used to freeze on the first frame while saying Live."""
    preview = FakePreview("cam_a")
    picture = _shown(qtbot, preview)
    qtbot.waitUntil(lambda: _shade(picture) == BLACK, timeout=2000)
    preview.shade = WHITE
    qtbot.waitUntil(lambda: _shade(picture) == WHITE, timeout=2000)


@pytest.mark.parametrize("state", [CameraState.STALLED, CameraState.MISSING])
def test_a_camera_that_is_not_live_shows_no_old_picture(
    qtbot: QtBot, state: CameraState
) -> None:
    preview = FakePreview("cam_a")
    picture = _shown(qtbot, preview)
    qtbot.waitUntil(lambda: not picture.pixmap().isNull(), timeout=2000)
    preview.states["cam_a"] = state
    picture.refresh()
    assert picture.pixmap().isNull()
    assert picture.text() == NO_PICTURE


def test_the_recorders_snapshots_are_shown_during_a_take(qtbot: QtBot) -> None:
    """The recorder owns the cameras then, so no camera counts as live."""
    preview = FakePreview("cam_a")
    preview.states["cam_a"] = CameraState.MISSING
    preview.watching = True
    picture = _shown(qtbot, preview)
    qtbot.waitUntil(lambda: not picture.pixmap().isNull(), timeout=2000)


def test_a_picture_fits_its_box_without_stretching(qtbot: QtBot) -> None:
    picture = _shown(qtbot, FakePreview("cam_a"))
    picture.refresh()
    size = picture.pixmap().size()
    assert size.width() <= 320 and size.height() <= 200
    assert size.width() / size.height() == pytest.approx(16 / 9, rel=0.02)


def test_a_hidden_picture_does_no_work(qtbot: QtBot) -> None:
    picture = _shown(qtbot, FakePreview("cam_a"))
    assert picture.running
    picture.hide()
    assert not picture.running


def test_the_grid_follows_the_cameras_of_the_plan(qtbot: QtBot) -> None:
    preview = FakePreview("cam_a", "cam_b")
    grid = LiveGrid(preview)
    qtbot.addWidget(grid)
    grid.sync()
    assert grid.views() == ("cam_a", "cam_b")
    preview.states = {"cam_c": CameraState.LIVE}
    grid.sync()
    assert grid.views() == ("cam_c",)


@pytest.fixture
def rig(qtbot: QtBot, tmp_path: Path) -> Iterator[CaptureRigWidget]:
    settings = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    settings.setValue(simple_panel.MODE_KEY, Mode.SIMPLE.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    widget.resize(1280, 800)
    widget.show()
    fake = FakePreview("cam_a", "cam_b", "cam_c")
    widget.preview.camera_states = fake.camera_states  # type: ignore[method-assign]
    widget.preview.frame_for = fake.frame_for  # type: ignore[method-assign,assignment]
    widget.preview.cameras_changed.emit()
    yield widget
    widget.shutdown()


@pytest.mark.parametrize("step", [Step.CONNECT, Step.ASSIGN, Step.RECORD])
def test_the_steps_that_need_a_picture_show_every_camera(
    rig: CaptureRigWidget, qtbot: QtBot, step: Step
) -> None:
    simple = rig.mode_shell.simple
    simple.go_to(step)
    page = simple.steps.currentWidget()
    assert page is not None

    def live() -> set[str]:
        return {
            p.view
            for p in page.findChildren(LivePicture)
            if p.isVisible() and not p.pixmap().isNull()
        }

    qtbot.waitUntil(lambda: live() == {"cam_a", "cam_b", "cam_c"}, timeout=3000)


@pytest.mark.parametrize("step", [Step.CONNECT, Step.RECORD])
def test_the_pictures_use_the_room_there_is(rig: CaptureRigWidget, step: Step) -> None:
    simple = rig.mode_shell.simple
    simple.go_to(step)
    rig.resize(1300, 820)
    page = simple.steps.currentWidget()
    assert page is not None
    shown = [p for p in page.findChildren(LivePicture) if p.isVisible()]
    assert len(shown) == 3
    assert min(p.width() for p in shown) > 300
    assert min(p.height() for p in shown) > 250


def test_nothing_in_an_assign_row_covers_the_picture(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    simple = rig.mode_shell.simple
    simple.go_to(Step.ASSIGN)
    qtbot.wait(50)
    pictures = simple.assign_step.findChildren(LivePicture)
    assert len(pictures) == 3
    for picture in pictures:
        row = picture.parentWidget()
        assert row is not None
        others = [w for w in row.findChildren(QWidget) if w.parent() is row]
        for other in others:
            if other is not picture:
                assert not other.geometry().intersects(picture.geometry())


def test_many_cameras_do_not_make_the_window_taller_than_a_laptop(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    step = rig.mode_shell.simple.assign_step
    before = rig.minimumSizeHint().height()
    step.set_cameras([f"cam_{n}" for n in range(8)])
    rig.mode_shell.simple.steps.setCurrentIndex(Step.ASSIGN)
    qtbot.wait(50)
    assert rig.minimumSizeHint().height() <= max(before, 720)


def test_a_failed_camera_is_not_live_by_the_time_the_screens_hear_of_it(
    qtbot: QtBot,
) -> None:
    """The count and chips redraw on this signal, so it must come last."""
    panel = PreviewPanel()
    qtbot.addWidget(panel)
    panel._set_views(("cam_a", "cam_b"))
    for view in ("cam_a", "cam_b"):
        panel._workers[view] = _worker()
        panel._frames[view] = 5
    heard: list[dict[str, CameraState]] = []
    panel.cameras_changed.connect(lambda: heard.append(panel.camera_states()))
    panel._on_failed("cam_a", "unplugged")
    panel._workers.clear()
    assert heard[-1] == {"cam_a": CameraState.MISSING, "cam_b": CameraState.LIVE}


def test_a_drawn_frame_stays_held_so_no_new_frame_can_pass_for_it(
    qtbot: QtBot,
) -> None:
    """Memory of a freed frame is reused, and would look already drawn."""
    preview = FakePreview("cam_a")
    picture = _shown(qtbot, preview)
    frame = preview.frame_for(SourceRef(kind="live", view="cam_a"))
    held = weakref.ref(frame)
    frames = [frame]
    preview.frame_for = lambda _source: frames[0]  # type: ignore[method-assign]
    picture.refresh()
    picture._timer.stop()
    del frame
    frames.clear()
    assert held() is not None
