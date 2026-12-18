"""Simple mode shell, error banner and camera chips (#16849, P0a)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from PyQt6.QtCore import QSettings  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.motion_capture.rig.plan import RigPlan  # noqa: E402
from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig.commands import PlanSelection  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.preview import CameraState, PreviewPanel  # noqa: E402
from src.tools.capture_rig.simple_panel import CameraChips, Mode, Step  # noqa: E402
from tests.tools.capture_rig.test_preview_stall import (  # noqa: E402
    StallingSource,
    _plan_file,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def rig(qtbot: QtBot, tmp_path: Path) -> Iterator[CaptureRigWidget]:
    settings = _settings(tmp_path)
    settings.setValue(simple_panel.MODE_KEY, Mode.SIMPLE.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    widget.resize(1280, 900)
    widget.show()
    yield widget
    widget.shutdown()


def test_opens_in_simple_mode_with_five_step_stepper(rig: CaptureRigWidget) -> None:
    simple = rig.mode_shell.simple
    assert rig.mode_shell.mode() is Mode.SIMPLE
    titles = tuple(b.text() for b in simple.step_buttons.values())
    assert titles == simple_panel.STEP_TITLES and len(titles) == 5
    assert simple.current_step() is Step.CONNECT


def test_failed_command_shows_banner_text_in_simple_mode(
    rig: CaptureRigWidget,
) -> None:
    banner = rig.mode_shell.simple.banner
    assert banner.isHidden()
    rig.runner.output.emit("ffmpeg: device busy\n")
    rig.journey_actions.active_action = "plan_check"
    rig.journey_actions.complete(1)
    assert not banner.isHidden()
    assert "failed (exit 1)" in banner.text()
    assert "device busy" in banner.details()
    rig.journey_actions.active_action = "proxy"
    rig.journey_actions.complete(2)
    assert "(2 failures)" in banner.text()
    rig.mode_shell.simple.go_to(Step.CALIBRATE)
    assert not banner.isHidden(), "the banner must never auto-clear on step change"


def test_mode_toggle_causes_zero_rebinds(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(rig.preview, "start", lambda *_a: calls.append("start"))
    monkeypatch.setattr(rig.preview, "stop", lambda *_a: calls.append("stop"))
    shell, preview = rig.mode_shell, rig.preview
    for _ in range(5):
        shell.toggle.click()
    assert calls == [] and rig.preview is preview
    assert shell.mode() is Mode.ADVANCED and rig.panes.isVisibleTo(rig)
    assert _settings(tmp_path).value(simple_panel.MODE_KEY) == Mode.ADVANCED.value


def test_bind_timeout_offers_rescan(rig: CaptureRigWidget, qtbot: QtBot) -> None:
    simple = rig.mode_shell.simple
    simple.chips.set_bind_timeout(0.05)
    simple.chips.begin_bind()
    qtbot.waitUntil(lambda: not simple.chips.rescan.isHidden(), timeout=2000)
    assert simple.chips.rescan.text() == "No cameras found - Rescan"


def test_stalled_camera_chip(qtbot: QtBot, tmp_path: Path) -> None:
    def factory(plan: RigPlan) -> dict[str, StallingSource]:
        return {c.view: StallingSource(c.identity, frames=2) for c in plan.cameras}

    preview = PreviewPanel(source_factory=factory)
    qtbot.addWidget(preview)
    chips = CameraChips(preview)
    qtbot.addWidget(chips)
    preview.set_stall_timeout(0.4)
    preview.start(PlanSelection(plan=_plan_file(tmp_path)))
    qtbot.waitUntil(
        lambda: chips.states().get("cam_a") is CameraState.LIVE, timeout=5000
    )
    qtbot.waitUntil(
        lambda: chips.states()["cam_a"] is CameraState.STALLED, timeout=8000
    )
    assert chips.states()["cam_a"] is CameraState.STALLED
    assert "Stalled" in chips.chip_text("cam_a")
    preview.stop()
