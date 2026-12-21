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
from src.tools.capture_rig.plan_resolver import (  # noqa: E402
    PLAN_ID_KEY,
    BuiltinPlan,
    CameraAssignment,
    PlanCatalog,
    SavedSession,
)
from src.tools.capture_rig.preview import CameraState, PreviewPanel  # noqa: E402
from src.tools.capture_rig.simple_panel import CameraChips, Mode, Step  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    ASSIGNMENT_SUMMARY,
    RecordStep,
    ReviewStep,
)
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


# -- P0b wiring: Record, Review and resume-at-Record (#16850) ---------------------
THREE = (
    CameraAssignment("cam_a", "FO"),
    CameraAssignment("cam_b", "DTL"),
    CameraAssignment("cam_c", "OH"),
)


def _live_states(
    **health: CameraState,
) -> dict[str, CameraState]:
    states = {item.device_id: CameraState.LIVE for item in THREE}
    states.update(health)
    return states


def _twin_catalog() -> PlanCatalog:
    return PlanCatalog(
        (
            BuiltinPlan("fo_dtl_full", "Full swing", frozenset({"FO", "DTL"})),
            BuiltinPlan("fo_dtl_impact", "Impact zone", frozenset({"FO", "DTL"})),
        )
    )


def _assign(simple: simple_panel.SimplePanel, **roles: str) -> None:
    simple.assign_step.set_cameras(list(roles))
    for camera, role in roles.items():
        simple.assign_step.set_role(camera, role)


def test_record_and_review_steps_are_installed(rig: CaptureRigWidget) -> None:
    simple = rig.mode_shell.simple
    assert isinstance(simple.record_step, RecordStep)
    assert isinstance(simple.review_step, ReviewStep)
    assert simple.steps.widget(Step.RECORD) is simple.record_step
    assert simple.steps.widget(Step.REVIEW) is simple.review_step
    assert simple.review_step.next_button.text() == "Record next swing"


def test_unique_assignment_auto_selects_and_writes_plan_id(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL", cam_c="OH")
    record = simple.record_step
    assert record.record_button.isEnabled()
    assert "three_view" in record.plan_label.text()
    assert simple.take_metadata({"swing": "s1"}) == {
        "swing": "s1",
        PLAN_ID_KEY: "three_view",
    }


def test_missing_angle_blocks_record_with_a_named_reason(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO")
    simple.assign_step.set_cameras(["cam_a", "cam_b"])
    record = simple.record_step
    assert not record.record_button.isEnabled()
    assert not record.reason_label.isHidden()
    assert "cam_b" in record.reason_label.text()


def test_ambiguous_view_set_offers_a_picker_and_blocks_record(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    panel = simple_panel.SimplePanel(rig, catalog=_twin_catalog())
    qtbot.addWidget(panel)
    _assign(panel, cam_a="FO", cam_b="DTL")
    record = panel.record_step
    assert not record.record_button.isEnabled()
    assert not record.plan_picker.isHidden()
    picks = [record.plan_picker.itemData(i) for i in range(record.plan_picker.count())]
    assert [pick for pick in picks if pick] == ["fo_dtl_full", "fo_dtl_impact"]
    record.plan_picker.setCurrentIndex(record.plan_picker.findData("fo_dtl_impact"))
    assert record.record_button.isEnabled()
    assert panel.take_metadata({}) == {PLAN_ID_KEY: "fo_dtl_impact"}


def test_resume_at_record_when_every_camera_reverifies(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    monkeypatch.setattr(simple.chips, "states", _live_states)
    landed = simple.resume_capture(SavedSession("three_view", THREE))
    assert landed is Step.RECORD
    assert simple.current_step() is Step.RECORD
    assert simple.banner.isHidden()
    assert simple.record_step.record_button.isEnabled()
    assert simple.take_metadata({}) == {PLAN_ID_KEY: "three_view"}
    restored = {row.camera_id: row.role for row in simple.assign_step.assignments()}
    assert restored == {item.device_id: item.angle for item in THREE}


def test_stalled_camera_at_resume_routes_to_step_two(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    monkeypatch.setattr(
        simple.chips, "states", lambda: _live_states(cam_b=CameraState.STALLED)
    )
    landed = simple.resume_capture(SavedSession("three_view", THREE))
    assert landed is Step.ASSIGN
    assert simple.current_step() is Step.ASSIGN
    assert not simple.banner.isHidden()
    assert simple.banner.text() == ASSIGNMENT_SUMMARY
    assert "cam_b" in simple.banner.details()
    assert not simple.record_step.record_button.isEnabled()


def test_resume_refuses_a_remapped_camera(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="OH", cam_c="OH")
    monkeypatch.setattr(simple.chips, "states", _live_states)
    landed = simple.resume_capture(SavedSession("three_view", THREE))
    assert landed is Step.ASSIGN
    assert "cam_b" in simple.banner.details()
    roles = {row.camera_id: row.role for row in simple.assign_step.assignments()}
    assert roles["cam_b"] == "OH"


def test_resume_refuses_a_step2_camera_absent_from_the_saved_session(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL", cam_c="OH", cam_d="OH")
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {**_live_states(), "cam_d": CameraState.LIVE},
    )
    landed = simple.resume_capture(SavedSession("three_view", THREE))
    assert landed is Step.ASSIGN
    assert "cam_d" in simple.banner.details()
    assert not simple.record_step.record_button.isEnabled()
    roles = {row.camera_id: row.role for row in simple.assign_step.assignments()}
    assert roles.get("cam_d") == "OH", "an assigned extra camera must keep its angle"


def test_resume_back_to_step_two_keeps_an_extra_camera_angle(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL", cam_c="OH", cam_d="OH")
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {**_live_states(cam_b=CameraState.STALLED), "cam_d": CameraState.LIVE},
    )
    landed = simple.resume_capture(SavedSession("three_view", THREE))
    assert landed is Step.ASSIGN
    assert "cam_b" in simple.banner.details()
    roles = {row.camera_id: row.role for row in simple.assign_step.assignments()}
    assert roles.get("cam_d") == "OH", "Step 2 must not clear a chosen angle"


def test_resume_keeps_the_saved_plan_of_an_ambiguous_catalog(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot
) -> None:
    panel = simple_panel.SimplePanel(rig, catalog=_twin_catalog())
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel.chips, "states", _live_states)
    landed = panel.resume_capture(SavedSession("fo_dtl_impact", THREE[:2]))
    assert landed is Step.RECORD
    assert panel.take_metadata({}) == {PLAN_ID_KEY: "fo_dtl_impact"}


def test_stopping_a_take_opens_review_with_its_verdict(
    rig: CaptureRigWidget, qtbot: QtBot
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL", cam_c="OH")
    simple.preview_only = True
    with qtbot.waitSignal(simple.record_requested) as started:
        simple.record_step.record_button.click()
    assert started.args == ["three_view"]
    simple.record_step.stop_button.click()
    assert simple.current_step() is Step.REVIEW
    assert not simple.review_step.verdict_banner.isHidden()
    assert "preview only" in simple.review_step.verdict_banner.text().lower()
    assert simple.review_step.next_button.isEnabled()
    simple.review_step.next_button.click()
    assert simple.current_step() is Step.RECORD
