"""Connect and Assign lead on to the next step (#16848)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QSettings  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.shared.python.core.contracts import PreconditionError  # noqa: E402
from src.tools.capture_rig import control_tips, simple_panel  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.next_bar import NextBar  # noqa: E402
from src.tools.capture_rig.preview import CameraState  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode, SimplePanel, Step  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    load_simple_steps_settings,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

LIVE, STALLED, MISSING = CameraState.LIVE, CameraState.STALLED, CameraState.MISSING


@pytest.fixture
def simple(qtbot: QtBot, tmp_path: Path) -> Iterator[SimplePanel]:
    settings = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    settings.setValue(simple_panel.MODE_KEY, Mode.SIMPLE.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    widget.resize(1280, 800)
    widget.show()
    yield widget.mode_shell.simple
    widget.shutdown()


def _report(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch, *states: CameraState
) -> None:
    """Have the preview report ``states`` for cam_a, cam_b, ..."""
    named = {f"cam_{c}": s for c, s in zip("abc", states, strict=False)}
    preview = simple._rig.preview
    monkeypatch.setattr(preview, "camera_states", lambda: named)
    preview._set_views(tuple(named))
    preview.cameras_changed.emit()


@pytest.mark.parametrize(
    ("states", "ready"),
    [
        ((), False),
        ((MISSING, MISSING), False),
        ((STALLED, MISSING), False),
        ((LIVE, MISSING), True),
        ((LIVE, LIVE), True),
    ],
)
def test_connect_opens_the_way_on_with_a_live_camera(
    simple: SimplePanel,
    monkeypatch: pytest.MonkeyPatch,
    states: tuple[CameraState, ...],
    ready: bool,
) -> None:
    _report(simple, monkeypatch, *states)
    bar = simple.connect_next
    assert bar.button.isEnabled() is ready
    assert bar.note.text() == ("" if ready else simple_panel.CONNECT_WAITS_TEXT)


def test_connect_closes_again_when_the_last_live_camera_stops(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    _report(simple, monkeypatch, LIVE)
    assert simple.connect_next.button.isEnabled()
    _report(simple, monkeypatch, STALLED)
    assert not simple.connect_next.button.isEnabled()


def test_the_buttons_walk_from_connect_to_calibrate(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    _report(simple, monkeypatch, LIVE, LIVE)
    simple.connect_next.button.click()
    assert simple.current_step() is Step.ASSIGN
    step = simple.assign_step
    assert step is not None
    assert step.next_bar.note.text() == "Choose an angle for cam_a, cam_b"
    step.set_role("cam_a", "FO")
    assert step.next_bar.note.text() == "Choose an angle for cam_b"
    assert not step.next_bar.button.isEnabled()
    step.set_role("cam_b", "DTL")
    assert step.next_bar.note.text() == ""
    step.next_bar.button.click()
    assert simple.current_step() is Step.CALIBRATE


def test_assign_without_cameras_says_so(simple: SimplePanel) -> None:
    step = simple.assign_step
    assert step is not None
    step.set_cameras([])
    assert not step.next_bar.button.isEnabled()
    assert step.next_bar.note.text() == "There are no cameras in the plan"


def test_each_button_is_named_after_the_step_it_opens(simple: SimplePanel) -> None:
    assert simple.assign_step is not None
    for bar, step, tip in (
        (simple.connect_next, Step.ASSIGN, control_tips.NEXT_ASSIGN_TIP),
        (simple.assign_step.next_bar, Step.CALIBRATE, control_tips.NEXT_CALIBRATE_TIP),
    ):
        title = simple_panel.STEP_TITLES[step]
        assert title.endswith(bar.button.text().removeprefix("Next: "))
        assert bar.button.toolTip() == tip


def test_the_stepper_still_goes_anywhere(simple: SimplePanel) -> None:
    assert not simple.connect_next.button.isEnabled()
    simple.step_buttons[Step.CALIBRATE].click()
    assert simple.current_step() is Step.CALIBRATE


@pytest.mark.parametrize(("label", "tip"), [("", "tip"), ("Next", " ")])
def test_a_next_button_needs_a_name_and_a_tip(
    qtbot: QtBot, label: str, tip: str
) -> None:
    with pytest.raises(PreconditionError):
        NextBar(label, tip)


def test_connect_closes_when_the_preview_is_switched_off(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching the preview off reports only ``state_changed``."""
    _report(simple, monkeypatch, LIVE)
    preview = simple._rig.preview
    monkeypatch.setattr(preview, "camera_states", lambda: {"cam_a": MISSING})
    preview.state_changed.emit(False)
    assert not simple.connect_next.button.isEnabled()


def test_a_shared_angle_warns_but_does_not_hold_assign(simple: SimplePanel) -> None:
    step = simple.assign_step
    assert step is not None
    step.set_cameras(["cam_a", "cam_b"])
    for camera in ("cam_a", "cam_b"):
        step.set_role(camera, "FO")
    assert step.warning_text() != ""
    assert step.next_bar.button.isEnabled()


def test_assign_starts_closed(qtbot: QtBot) -> None:
    step = simple_panel.AssignStep(load_simple_steps_settings())
    qtbot.addWidget(step)
    assert not step.next_bar.button.isEnabled()


def test_only_an_open_button_stands_out(qtbot: QtBot) -> None:
    bar = NextBar("Next: Calibrate", "Go on.")
    qtbot.addWidget(bar)
    bold = bar.button.styleSheet()
    assert bold != ""
    bar.wait_for("an angle")
    assert bar.button.styleSheet() == ""
    bar.wait_for(" ")
    assert bar.button.styleSheet() == bold


def _replan(simple: SimplePanel, monkeypatch: pytest.MonkeyPatch, *views: str) -> None:
    """Start the preview on a plan of ``views``, as Advanced mode can."""
    preview = simple._rig.preview
    monkeypatch.setattr(preview, "camera_states", lambda: dict.fromkeys(views, LIVE))
    preview._set_views(views)
    preview.state_changed.emit(True)


def test_a_camera_added_in_advanced_mode_holds_assign(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    step, shell = simple.assign_step, simple._rig.mode_shell
    assert step is not None
    _replan(simple, monkeypatch, "cam_a")
    simple.go_to(Step.ASSIGN)
    step.set_role("cam_a", "FO")
    step.set_auto_exposure("cam_a", True)
    assert step.next_bar.button.isEnabled()

    shell.set_mode(Mode.ADVANCED)
    _replan(simple, monkeypatch, "cam_a", "cam_b")
    shell.set_mode(Mode.SIMPLE)

    kept = step.assignments()
    assert [(a.camera_id, a.role) for a in kept] == [("cam_a", "FO"), ("cam_b", None)]
    assert kept[0].auto_exposure
    assert "cam_b" in step.next_bar.note.text()
    step.next_bar.button.click()
    assert simple.current_step() is Step.ASSIGN
    simple.go_to(Step.CALIBRATE)  # the stepper still goes anywhere
    assert simple.current_step() is Step.CALIBRATE
    simple.go_to(Step.ASSIGN)
    step.set_role("cam_b", "DTL")
    step.next_bar.button.click()
    assert simple.current_step() is Step.CALIBRATE


def test_a_camera_removed_from_the_plan_leaves_assign(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = simple.assign_step
    assert step is not None
    _replan(simple, monkeypatch, "cam_a", "cam_b")
    simple.go_to(Step.ASSIGN)
    step.set_role("cam_a", "FO")
    _replan(simple, monkeypatch, "cam_a")
    assert [a.camera_id for a in step.assignments()] == ["cam_a"]
    assert step.next_bar.button.isEnabled()


def test_assign_keeps_its_rows_while_the_plan_stays_the_same(
    simple: SimplePanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalling camera must not close a drop-down the operator has open."""
    step = simple.assign_step
    assert step is not None
    _replan(simple, monkeypatch, "cam_a")
    simple.go_to(Step.ASSIGN)
    before = step._roles["cam_a"]
    simple._rig.preview.cameras_changed.emit()
    simple._rig.preview.state_changed.emit(False)
    assert step._roles["cam_a"] is before
