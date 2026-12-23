"""Simple mode shell, error banner and camera chips (#16849, P0a)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from PyQt6.QtCore import QSettings  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.motion_capture.rig import __main__ as rig_cli  # noqa: E402
from src.motion_capture.rig.bundle import build_index, write_bundle  # noqa: E402
from src.motion_capture.rig.plan import (  # noqa: E402
    CameraBinding,
    CaptureMode,
    RigPlan,
)
from src.motion_capture.rig.probe import RecordingProbe  # noqa: E402
from src.motion_capture.rig.recorder import RecordingResult  # noqa: E402
from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig import simple_take as simple_take_module  # noqa: E402
from src.tools.capture_rig.commands import PlanSelection  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.plan_resolver import (  # noqa: E402
    PLAN_ID_KEY,
    BuiltinPlan,
    CameraAssignment,
    PlanCatalog,
    SavedSession,
)
from src.tools.capture_rig.plan_resolver import (  # noqa: E402
    CameraAssignment as PlanCameraAssignment,
)
from src.tools.capture_rig.preview import CameraState, PreviewPanel  # noqa: E402
from src.tools.capture_rig.simple_panel import CameraChips, Mode, Step  # noqa: E402
from src.tools.capture_rig.session import SessionMedia, ViewMedia  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    ASSIGNMENT_SUMMARY,
    CAPTURE_RECORD_FILE,
    CalibrationEvidence,
    CalibrationIdentity,
    CalibrationVerdict,
    CaptureRecord,
    RecordStep,
    ReviewStep,
    load_capture_record,
    save_capture_record,
)
from tests.motion_capture.rig.test_ingest import (  # noqa: E402
    H,
    N,
    W,
    _write_video,
)
from tests.tools.capture_rig.test_calibration_followup_16854 import (  # noqa: E402
    _record as _intrinsics_record,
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


# -- the real shell: recorder acknowledgement, finalization and resume ----------
def _take_bundle(root: Path, views: tuple[str, ...] = ("cam_a", "cam_b")) -> Path:
    """The bundle the stub recorder leaves in the take's session folder."""
    root.mkdir(parents=True, exist_ok=True)
    plan = RigPlan(
        name="simple-take",
        cameras=tuple(
            CameraBinding(
                view=view,
                serial=str(index + 1),
                mode=CaptureMode(width=W, height=H, fps=30),
            )
            for index, view in enumerate(views)
        ),
    )
    results = []
    for binding in plan.cameras:
        path = root / f"{binding.view}_{binding.identity}.avi"
        _write_video(path)
        results.append(RecordingResult(binding.identity, path, 0, path.stat().st_size))

    def probe(_path: Path) -> RecordingProbe:
        return RecordingProbe(
            frames=N, duration_s=N / 30, width=W, height=H, nominal_fps=30.0
        )

    index = build_index(plan, results, N / 30, root, prober=probe)
    write_bundle(root, plan, index, started_utc="2026-12-21T10:00:00+00:00")
    return root


def _arm_simple_take(
    rig: CaptureRigWidget,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    **roles: str,
) -> Path:
    """Prepare a Simple take whose recorder is only the process boundary."""
    simple = rig.mode_shell.simple
    _assign(simple, **roles)
    rig.capture.plan_edit.setText(str(_plan_file(tmp_path)))
    root = tmp_path / "session"
    rig.capture.set_session_path(root)
    monkeypatch.setattr(rig.runner, "run", lambda _argv: None)
    monkeypatch.setattr(rig, "toggle_preview", lambda *_a, **_k: None)
    simple.go_to(Step.RECORD)
    return root


def test_recorder_failure_never_shows_rec_or_review(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    _arm_simple_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    assert simple.current_step() is Step.RECORD
    assert not simple.record_step.rec_indicator.isVisible()

    rig.runner.output.emit("ffmpeg: device busy\n")
    rig.runner.finished.emit(1)

    assert not simple.record_step.rec_indicator.isVisible()
    assert not simple.record_step.recording
    assert simple.current_step() is Step.RECORD, "Review needs a finalized take"
    assert not simple.banner.isHidden()
    assert "failed" in simple.banner.text().lower()
    assert "Recording failed" in simple.banner.details()
    assert "device busy" in simple.banner.details()


def test_a_take_that_never_acknowledges_is_not_reviewed(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _arm_simple_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()

    _take_bundle(root)
    rig.runner.finished.emit(0)

    assert not simple.record_step.rec_indicator.isVisible()
    assert simple.current_step() is Step.RECORD
    assert "never reported" in simple.banner.details()
    assert not (root / CAPTURE_RECORD_FILE).exists()


def test_stop_waits_for_the_recorder_then_review_plays_the_saved_session(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _arm_simple_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.set_calibration_evidence(CalibrationEvidence(is_preview=False, passed=True))
    simple.record_step.record_button.click()
    assert not simple.record_step.rec_indicator.isVisible()

    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")
    assert simple.record_step.rec_indicator.isVisible(), "the recorder acknowledged"
    assert simple.record_step.recording

    simple.record_step.stop_button.click()
    assert simple.current_step() is Step.RECORD, (
        "Stop is a request, not a screen change"
    )
    assert simple.record_step.rec_indicator.isVisible(), (
        "still recording while it stops"
    )

    _take_bundle(root)
    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.REVIEW
    assert not simple.record_step.rec_indicator.isVisible()
    assert simple.review_step.playback.view_combo.count() == 2
    assert rig.playback.view_combo.count() == 2, "the same session path fed playback"
    assert rig.media is not None and rig.media.root == root
    assert not simple.review_step.verdict_banner.isHidden()
    assert "calibrated" in simple.review_step.verdict_banner.text().lower()

    record = load_capture_record(root)
    assert record.plan_id == "face_on_dtl"
    assert record.verdict is CalibrationVerdict.PASS
    assert {a.device_id: a.angle for a in record.assignments} == {
        "cam_a": "FO",
        "cam_b": "DTL",
    }

    simple.review_step.next_button.click()
    assert simple.current_step() is Step.RECORD


def test_failed_calibration_refuses_direct_record_navigation(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL")
    simple.set_calibration_evidence(CalibrationEvidence(is_preview=False, passed=False))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL
    simple.go_to(Step.CALIBRATE)

    simple.step_buttons[Step.RECORD].click()

    assert simple.current_step() is Step.CALIBRATE
    assert "Calibration failed" in simple.banner.text()
    assert "Calibration failed" in simple.banner.details()
    simple.go_to(Step.REVIEW)
    assert simple.current_step() is Step.CALIBRATE
    assert "No finalized take" in simple.banner.text()


def test_resume_refuses_a_session_without_a_capture_record(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _take_bundle(tmp_path / "saved")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None, "the session itself still loads"

    assert "Cannot resume" in simple.banner.text()
    assert CAPTURE_RECORD_FILE in simple.banner.details()
    assert simple.current_step() is Step.CONNECT


def test_resume_refuses_a_corrupt_capture_record(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _take_bundle(tmp_path / "saved")
    (root / CAPTURE_RECORD_FILE).write_text("{ not json", encoding="utf-8")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert "Cannot resume" in simple.banner.text()
    assert "not valid JSON" in simple.banner.details()
    assert simple.current_step() is Step.CONNECT


def test_resume_opens_the_saved_session_at_record_with_its_plan_not_its_pass(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _take_bundle(tmp_path / "saved")
    save_capture_record(
        root,
        CaptureRecord(
            "face_on_dtl",
            CalibrationVerdict.PASS,
            tuple(PlanCameraAssignment(a.device_id, a.angle) for a in THREE[:2]),
        ),
    )
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {"cam_a": CameraState.LIVE, "cam_b": CameraState.LIVE},
    )
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.current_step() is Step.RECORD
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY, (
        "#17000: the stored PASS describes the take, it never admits the next one"
    )
    assert simple.preview_only is True
    assert rig.playback.view_combo.count() == 2, "one session path feeds playback"
    roles = {row.camera_id: row.role for row in simple.assign_step.assignments()}
    assert roles == {"cam_a": "FO", "cam_b": "DTL"}


# -- one take, one session, one plan (#17000 production honesty) -----------------


def _captured_take(
    rig: CaptureRigWidget,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    **roles: str,
) -> tuple[Path, list[list[str]]]:
    """Arm a Simple take whose recorder argv is captured instead of run."""
    root = _arm_simple_take(rig, monkeypatch, tmp_path, **roles)
    argvs: list[list[str]] = []
    monkeypatch.setattr(rig.runner, "run", lambda argv: argvs.append(list(argv)))
    return root, argvs


def test_launch_records_the_admitted_plan_cameras(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The launch is bound to the plan and cameras Record actually admitted."""
    simple = rig.mode_shell.simple
    root, argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")

    simple.record_step.record_button.click()

    assert argvs, "the take launched through the rig's one path"
    argv = argvs[-1]
    assert argv[argv.index("--views") + 1] == "cam_a,cam_b", (
        "the recorder takes the admitted cameras, not the Capture field"
    )
    assert rig.simple_take.take_session == root


def test_selection_mismatch_refuses_the_launch_with_a_stable_code(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    _root, argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    rig.capture.views_edit.setText("cam_a")

    simple.record_step.record_button.click()

    assert argvs == [], "a contradicting Capture selection is refused, not recorded"
    assert not simple.record_step.rec_indicator.isVisible()
    assert simple.current_step() is Step.RECORD
    assert "UDCAP-SELECTION-MISMATCH" in simple.banner.text()
    log = rig.log.toPlainText()
    assert "UDCAP-SELECTION-MISMATCH" in log
    assert str(tmp_path) not in log, "the log export carries no filesystem path"


def test_stop_and_completion_follow_the_take_after_a_session_change(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Stop and completion read the take's session, not the panel's mutable one."""
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")

    other = _take_bundle(tmp_path / "other")
    rig.capture.set_session_path(other)
    simple.record_step.stop_button.click()

    assert (root / ".stop").exists(), "the stop file lands in the take's session"
    assert not (other / ".stop").exists()

    _take_bundle(root)
    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.REVIEW
    assert rig.media is not None and rig.media.root == root
    assert (root / CAPTURE_RECORD_FILE).exists()
    assert not (other / CAPTURE_RECORD_FILE).exists()


def test_completion_refuses_media_that_is_not_the_take_session(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")

    other = _take_bundle(tmp_path / "other")
    rig.capture.set_session_path(other)
    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.RECORD, (
        "another session's playable media never becomes this take's Review"
    )
    assert "UDCAP-TAKE-SESSION" in simple.banner.text()
    assert not (other / CAPTURE_RECORD_FILE).exists()
    assert not (root / CAPTURE_RECORD_FILE).exists()


def test_completion_requires_a_view_of_the_take_itself(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`finish` checks the take's own views, not merely any playable view."""
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")
    _take_bundle(root, views=("cam_x", "cam_y"))

    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.RECORD
    assert "UDCAP-NO-RECORDING" in simple.banner.text()


def test_failed_launch_restores_the_previous_preview(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL")
    rig.capture.plan_edit.setText(str(_plan_file(tmp_path)))
    rig.capture.set_session_path(tmp_path / "session")
    monkeypatch.setattr(type(rig.preview), "active", property(lambda _self: True))

    def boom(_argv: object) -> None:
        raise OSError("ffmpeg at /secret/bin/ffmpeg could not start")

    monkeypatch.setattr(rig.runner, "run", boom)
    resumed: list[bool] = []
    monkeypatch.setattr(
        rig, "toggle_preview", lambda *_a, **k: resumed.append(bool(k.get("on")))
    )
    simple.go_to(Step.RECORD)

    simple.record_step.record_button.click()

    assert resumed == [True], "the dead preview of a broken launch is restored"
    assert not simple.record_step.rec_indicator.isVisible()
    assert simple.current_step() is Step.RECORD
    assert "UDCAP-LAUNCH" in simple.banner.text()
    log = rig.log.toPlainText()
    assert "/secret/bin" not in log and str(tmp_path) not in log
    assert "/secret/bin" not in simple.banner.details()


def test_a_later_marker_cannot_light_rec_of_a_finished_take(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.finished.emit(1)  # refused; the take slot is free again
    rig.capture.set_session_path(root)

    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")

    assert not simple.record_step.rec_indicator.isVisible()
    assert not simple.record_step.recording


def test_publish_failure_is_a_bounded_refusal(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")
    _take_bundle(root)

    def boom(_root: object, _record: object) -> Path:
        raise OSError("/mnt/videos/simple_capture.json: disk full")

    monkeypatch.setattr(simple_take_module, "save_capture_record", boom)
    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.RECORD
    assert "UDCAP-RECORD-PUBLISH" in simple.banner.text()
    log = rig.log.toPlainText()
    assert "disk full" not in log and "/mnt/videos" not in log
    assert "disk full" not in simple.banner.details()


# -- a reopened PASS never admits the next take (#17000) -------------------------


def _saved_pass_session(tmp_path: Path) -> Path:
    """A bundle whose stored capture record claims a calibration PASS."""
    root = _take_bundle(tmp_path / "saved")
    save_capture_record(
        root,
        CaptureRecord(
            "face_on_dtl",
            CalibrationVerdict.PASS,
            tuple(PlanCameraAssignment(a.device_id, a.angle) for a in THREE[:2]),
        ),
    )
    return root


def test_reopened_historical_pass_does_not_admit_the_next_take(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _saved_pass_session(tmp_path)
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {"cam_a": CameraState.LIVE, "cam_b": CameraState.LIVE},
    )
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.current_step() is Step.RECORD
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY, (
        "the reopened PASS admits nothing without current proof"
    )
    assert simple.preview_only is True
    assert simple.capture_record().verdict is CalibrationVerdict.PREVIEW_ONLY
    assert "UDCAP-STALE-PASS" in simple.banner.text()


def test_resume_refuses_record_when_current_evidence_failed(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _saved_pass_session(tmp_path)
    (root / "intrinsics.json").write_text(
        json.dumps([_intrinsics_record("cam_a", rms_px=3.0)]), encoding="utf-8"
    )
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {"cam_a": CameraState.LIVE, "cam_b": CameraState.LIVE},
    )
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.current_step() is not Step.RECORD, (
        "changed (failing) current evidence refuses a stored PASS"
    )
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL


def test_failed_resume_leaves_no_historical_pass(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _saved_pass_session(tmp_path)
    monkeypatch.setattr(
        simple.chips,
        "states",
        lambda: {"cam_a": CameraState.LIVE, "cam_b": CameraState.STALLED},
    )
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.current_step() is Step.ASSIGN
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True


# -- reconciliation: current evidence is the capture, never the record (#17000) --

LAB = "simple-take"


def _identity(
    *,
    plan: str = LAB,
    cameras: tuple[str, ...] = ("cam_a", "cam_b"),
    serials: tuple[str, ...] = ("1", "2"),
) -> CalibrationIdentity:
    return CalibrationIdentity.of(plan, cameras, serials)


def _identified_session(
    tmp_path: Path,
    *,
    verdict: CalibrationVerdict = CalibrationVerdict.PASS,
    calibrated: tuple[str, ...] = ("cam_a", "cam_b"),
    identity: CalibrationIdentity | None = None,
    views: tuple[str, ...] = ("cam_a", "cam_b"),
) -> Path:
    """A saved take that names its capture identity, with its doc beside it."""
    root = _take_bundle(tmp_path / "saved", views=views)
    save_capture_record(
        root,
        CaptureRecord(
            "face_on_dtl",
            verdict,
            tuple(PlanCameraAssignment(a.device_id, a.angle) for a in THREE[:2]),
            identity or _identity(),
        ),
    )
    (root / "intrinsics.json").write_text(
        json.dumps([_intrinsics_record(cam) for cam in calibrated]), encoding="utf-8"
    )
    return root


def _view(name: str, identity: str) -> ViewMedia:
    return ViewMedia(
        view=name,
        identity=identity,
        recording=None,
        proxy=None,
        observations=None,
        fps=None,
    )


def _bundle_media(
    tmp_path: Path,
    calibrated: tuple[str, ...],
    views: tuple[tuple[str, str], ...] = (("cam_a", "1"), ("cam_b", "2")),
) -> SessionMedia:
    """A loaded session: these view units, doc calibrated for the named cameras."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    doc = tmp_path / "intrinsics.json"
    doc.write_text(
        json.dumps([_intrinsics_record(cam) for cam in calibrated]), encoding="utf-8"
    )
    return SessionMedia(
        root=tmp_path,
        plan_name=LAB,
        views=tuple(_view(name, identity) for name, identity in views),
        swing_summary=None,
        reconstruction=None,
        problems=(),
        intrinsics=doc,
    )


def _live(rig: CaptureRigWidget, *cameras: str) -> None:
    states = {
        name: CameraState.LIVE if name in cameras else CameraState.MISSING
        for name in ("cam_a", "cam_b", "cam_c")
    }
    rig.mode_shell.simple.chips.states = lambda: states  # type: ignore[method-assign]


def test_resume_confirms_a_stored_pass_only_on_matching_identity(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path)
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.current_step() is Step.RECORD
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS, (
        "current proof of this very capture admits; history never does"
    )
    assert simple.preview_only is False
    assert "UDCAP-STALE-PASS" not in simple.banner.text()
    record = simple.capture_record()
    assert record.verdict is CalibrationVerdict.PASS
    assert record.identity == _identity(), "the identity travels with the admitted take"


def test_resume_refuses_a_live_pass_for_another_capture_identity(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """Re-jacked units: the same view names are not the same capture."""
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, identity=_identity(serials=("1", "9")))
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True
    assert "UDCAP-STALE-PASS" in simple.banner.text()


def test_resume_refuses_a_pass_proved_only_for_part_of_the_take(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """Rows being present is not agreement: cam_a alone says nothing about cam_b."""
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, calibrated=("cam_a",))
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.capture_record().identity is None


def test_step_three_follows_the_admitted_cameras_not_the_rows_present(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL")
    partial = _bundle_media(tmp_path / "partial", ("cam_a",))
    simple.refresh_calibration(partial)
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.capture_record().identity is None

    whole = _bundle_media(tmp_path / "whole", ("cam_a", "cam_b"))
    simple.refresh_calibration(whole)
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert simple.capture_record().identity == _identity(plan=whole.plan_name)

    # The pass was read from a two-camera capture: a third camera admits nothing.
    _assign(simple, cam_a="FO", cam_b="DTL", cam_c="OH")
    widened = simple.capture_record()
    assert widened.verdict is CalibrationVerdict.PREVIEW_ONLY
    assert widened.identity is None


def test_resume_refuses_a_pass_when_two_units_are_swapped(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """Two units swapped between two ports are another capture, not a re-run."""
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, views=("cam_b", "cam_a"))
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True
    assert "UDCAP-STALE-PASS" in simple.banner.text()


def test_step_three_withholds_a_pass_for_a_camera_the_session_does_not_bind(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """An unidentifiable capture admits no document, however good the rows are."""
    simple = rig.mode_shell.simple
    _assign(simple, cam_a="FO", cam_b="DTL")
    unbound = _bundle_media(
        tmp_path / "unbound", ("cam_a", "cam_b"), views=(("cam_a", "1"),)
    )
    simple.refresh_calibration(unbound)
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.capture_record().identity is None


def test_stored_fail_is_history_and_never_current_evidence(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, verdict=CalibrationVerdict.FAIL, calibrated=())
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY, (
        "a stored FAIL is reported as history; it never overwrites the capture"
    )
    assert simple.current_step() is Step.RECORD
    assert simple.preview_only is True
    assert "UDCAP-STALE-FAIL" in simple.banner.text()


def test_a_failed_resume_installs_no_admitting_identity(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed resume with no evidence in the session admits nothing.

    Scope: the session here carries no intrinsics, so this pins that the
    failed-resume path leaves no admitting identity behind, not the
    record-versus-live-evidence precedence — ``test_stored_fail_is_history_and
    _never_current_evidence`` pins that.
    """
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, calibrated=())
    _assign(simple, cam_a="FO", cam_b="DTL")

    def refuse(_saved: object) -> Step:
        raise OSError("/mnt/videos/saved: camera refused to bind")

    monkeypatch.setattr(simple, "resume_capture", refuse)
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.capture_record().verdict is CalibrationVerdict.PREVIEW_ONLY
    assert simple.capture_record().identity is None
    assert "Cannot resume" in simple.banner.text()
    assert "/mnt/videos" not in simple.banner.details()


def test_a_resumed_take_and_the_take_in_flight_meet_without_laundering(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both paths at once: an armed take, then a reopened calibrated session."""
    simple = rig.mode_shell.simple
    root, _argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")

    saved = _identified_session(tmp_path)
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(saved)
    assert rig.open_session() is not None
    assert simple.capture_verdict is CalibrationVerdict.PASS, (
        "the resumed session's own current evidence does stand on its own"
    )

    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.RECORD
    assert "UDCAP-TAKE-SESSION" in simple.banner.text()
    assert not (root / CAPTURE_RECORD_FILE).exists()
    assert load_capture_record(saved).identity == _identity(), (
        "resuming never rewrites the stored take"
    )


def test_a_reconciled_take_publishes_preview_only_beside_its_passing_predecessor(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stored PASS the capture no longer proves cannot stamp the next take."""
    simple = rig.mode_shell.simple
    saved = _identified_session(tmp_path, calibrated=("cam_a",))
    _live(rig, "cam_a", "cam_b")
    rig.capture.set_session_path(saved)
    assert rig.open_session() is not None
    assert simple.current_step() is Step.RECORD

    next_take = tmp_path / "next"
    rig.capture.plan_edit.setText(str(_plan_file(tmp_path)))
    rig.capture.set_session_path(next_take)
    monkeypatch.setattr(rig.runner, "run", lambda _argv: None)
    monkeypatch.setattr(rig, "toggle_preview", lambda *_a, **_k: None)
    simple.record_step.record_button.click()
    rig.runner.output.emit("INFO all 2 recorders streaming after 0.20 s\n")
    _take_bundle(next_take)
    rig.runner.finished.emit(0)

    assert simple.current_step() is Step.REVIEW
    published = load_capture_record(next_take)
    assert published.verdict is CalibrationVerdict.PREVIEW_ONLY
    assert published.identity is None
    assert load_capture_record(saved).verdict is CalibrationVerdict.PASS


def test_a_failed_resume_never_installs_the_stored_fail_over_live_evidence(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With live evidence present, a failed resume still shows the live reading."""
    simple = rig.mode_shell.simple
    root = _identified_session(tmp_path, verdict=CalibrationVerdict.FAIL)
    _assign(simple, cam_a="FO", cam_b="DTL")

    def refuse(_saved: object) -> Step:
        raise OSError("camera refused to bind")

    monkeypatch.setattr(simple, "resume_capture", refuse)
    rig.capture.set_session_path(root)

    assert rig.open_session() is not None

    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert "Cannot resume" in simple.banner.text()


def test_an_unknown_angle_role_blocks_record(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    simple = rig.mode_shell.simple
    row = PlanCameraAssignment("cam_a", "FO")
    monkeypatch.setattr(
        simple.assign_step,
        "assignments",
        lambda: [SimpleNamespace(camera_id=row.device_id, role="SIDE")],
    )

    simple._refresh_record_plan()

    assert not simple.record_step.record_button.isEnabled()
    assert simple.record_step.resolution is not None
    assert "SIDE" in simple.record_step.resolution.reason


def test_stop_pressed_before_the_recorder_process_is_up_still_ends_the_take(
    rig: CaptureRigWidget, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The recorder CLI must not delete a Stop written while it was loading.

    Stop is offered as soon as the process is spawned, so the request can land
    before ``cmd_record`` runs at all.
    """
    simple = rig.mode_shell.simple
    root, argvs = _captured_take(rig, monkeypatch, tmp_path, cam_a="FO", cam_b="DTL")
    simple.record_step.record_button.click()
    simple.record_step.stop_button.click()
    assert (root / ".stop").exists()

    slept: list[float] = []
    real_record_all = rig_cli.record_all
    monkeypatch.setattr(
        rig_cli,
        "record_all",
        lambda *args, **kwargs: real_record_all(*args, sleep=slept.append, **kwargs),
    )
    argv = argvs[-1]
    argv = [*argv[argv.index("record") :], "--dry-run", "--warmup", "0"]

    rig_cli.main(argv)

    assert slept == [], "the requested Stop was discarded and the take ran"
    assert not (root / ".stop").exists(), "consumed, so the next take runs"
