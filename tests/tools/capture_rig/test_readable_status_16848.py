"""What the capture rig says about itself is true and can be read (#16848)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.motion_capture.rig.plan import CaptureMode, RigPlan  # noqa: E402
from src.motion_capture.rig.sources import SyntheticFrameSource  # noqa: E402
from src.shared.python.theme.colors import BUILTIN_THEMES  # noqa: E402
from src.tools.capture_rig import simple_panel, styling  # noqa: E402
from src.tools.capture_rig.camera_health import CameraReading, Verdict  # noqa: E402
from src.tools.capture_rig.camera_hud import camera_text  # noqa: E402
from src.tools.capture_rig.flow_layout import FlowLayout  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.labels import ElidedLabel  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402
from tests.tools.capture_rig.test_preview_stall import _plan_file  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


def _paced(plan: RigPlan) -> dict[str, SyntheticFrameSource]:
    """Synthetic cameras at a real pace, so they cannot flood the event loop."""
    return {
        c.view: SyntheticFrameSource(c.identity, fps=30, realtime=True)
        for c in plan.cameras
    }


@pytest.fixture
def rig(qtbot: QtBot, tmp_path: Path) -> Iterator[CaptureRigWidget]:
    settings = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    settings.setValue(simple_panel.MODE_KEY, Mode.SIMPLE.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    widget.resize(1280, 900)
    widget.show()
    yield widget
    widget.shutdown()


# -- true ----------------------------------------------------------------------


def test_the_header_counts_the_cameras_that_are_live(
    rig: CaptureRigWidget, qtbot: QtBot, tmp_path: Path
) -> None:
    """It counted before any camera had connected, so it always said none."""
    rig.preview._factory = _paced
    rig.capture.plan_edit.setText(str(_plan_file(tmp_path)))
    count = len(RigPlan.load(_plan_file(tmp_path)).cameras)
    rig.toggle_preview(on=True)
    qtbot.waitUntil(
        lambda: rig.status_strip.cameras.text() == f"cameras: {count} live",
        timeout=10_000,
    )
    assert "binding" not in rig.journey.message.text()
    rig.toggle_preview(on=False)
    assert rig.status_strip.cameras.text() == "cameras: none live"


def test_the_header_shows_the_session_name(rig: CaptureRigWidget) -> None:
    rig.header.set_session("C:/swings/2026-12-23-driver")
    rig.resize(1300, 900)  # a layout pass, as when the operator resizes
    assert rig.session_label.text() == "C:/swings/2026-12-23-driver"


def test_an_elided_label_grows_back_when_there_is_room(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    label = ElidedLabel("a session name")
    QHBoxLayout(host).addWidget(label)
    host.show()
    host.resize(30, 40)
    assert label.text() != "a session name"
    assert label.sizeHint().width() >= label.fontMetrics().horizontalAdvance(
        "a session name"
    )
    host.resize(600, 40)
    assert label.text() == "a session name"
    assert label.minimumSizeHint().width() == 0


def test_a_slow_camera_says_what_rate_it_should_reach() -> None:
    slow = CameraReading(fps=29.5, target_fps=120.0, verdict=Verdict.NOT_READY)
    good = CameraReading(fps=119.0, target_fps=120.0, verdict=Verdict.READY)
    unknown = CameraReading(fps=29.5, target_fps=None, verdict=Verdict.WARNING)
    assert camera_text("cam_a", slow).endswith("29.5 of 120 fps")
    assert camera_text("cam_a", good).endswith("119.0 fps")
    assert camera_text("cam_a", unknown).endswith("29.5 fps")


# -- readable --------------------------------------------------------------------


@pytest.mark.parametrize("theme", sorted(BUILTIN_THEMES))
@pytest.mark.parametrize("kind", ["ok", "warning", "record"])
def test_signal_text_is_readable_on_its_chip(theme: str, kind: str) -> None:
    colors = BUILTIN_THEMES[theme]
    drawn = styling.color_of(styling.chip_style(kind, colors))
    assert (
        styling.contrast_ratio(drawn, colors["group_bg"]) >= styling.MIN_TEXT_CONTRAST
    )


def test_readable_keeps_a_colour_that_already_reads() -> None:
    dark = BUILTIN_THEMES["Dark"]
    assert styling.contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert styling.readable("#ffffff", "#000000", dark) == "#ffffff"


def test_the_three_signals_stay_distinct_on_a_light_theme() -> None:
    light = BUILTIN_THEMES["Light"]
    drawn = {styling.color_of(styling.chip_style(k, light)) for k in styling.CHIP_KINDS}
    assert len(drawn) == len(styling.CHIP_KINDS)


# -- tidy ------------------------------------------------------------------------


def test_steps_are_numbered_as_the_messages_name_them(rig: CaptureRigWidget) -> None:
    captions = [b.text() for b in rig.simple.step_buttons.values()]
    assert [c.split(".")[0] for c in captions] == ["1", "2", "3", "4", "5"]


def test_pane_layout_controls_show_only_in_advanced_mode(
    rig: CaptureRigWidget,
) -> None:
    assert rig.layout_bar.isHidden()
    rig.mode_shell.set_mode(Mode.ADVANCED)
    assert not rig.layout_bar.isHidden()
    rig.mode_shell.set_mode(Mode.SIMPLE)
    assert rig.layout_bar.isHidden()


def test_simple_mode_buttons_are_not_stretched_across_the_window(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.simple
    assert simple.calibrate_step is not None
    simple._show_step(simple_panel.Step.CALIBRATE)
    for button in (
        rig.mode_shell.toggle,
        simple.connect_button,
        simple.calibrate_step.continue_button,
    ):
        assert button.width() < rig.width() / 2, button.text()


def test_a_wrapped_row_centres_its_items(qtbot: QtBot) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    flow = FlowLayout(host, spacing=4)
    tall, short = QLabel("tall"), QLabel("short")
    tall.setFixedHeight(40)
    short.setFixedHeight(10)
    flow.addWidget(short)
    flow.addWidget(tall)
    host.resize(400, 60)
    host.show()
    assert abs(short.geometry().center().y() - tall.geometry().center().y()) <= 1
