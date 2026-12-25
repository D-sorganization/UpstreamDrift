"""Simple mode Step 4 Record, Step 5 Review and resume-at-Record (#16850).

Offscreen pytest-qt. The host is a fake that implements the documented
:class:`SimpleStepHost` protocol, which is all P0a's ``simple_panel.py`` has
to provide.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from pytestqt.qtbot import QtBot

from src.tools.capture_rig import simple_steps, styling
from src.tools.capture_rig.layout_presets import LayoutStore
from src.tools.capture_rig.plan_resolver import (
    ANGLES,
    PLAN_ID_KEY,
    BuiltinPlan,
    CameraAssignment,
    CameraHealth,
    CameraStatus,
    PlanCatalog,
    SavedSession,
    SimpleStep,
    TakeVerdict,
)
from src.tools.capture_rig.plan_resolver import CameraAssignment as PlanCameraAssignment
from src.tools.capture_rig.playback import PlaybackPanel
from src.tools.capture_rig.session import SessionMedia, ViewMedia
from src.tools.capture_rig.simple_steps import (
    CAPTURE_RECORD_FILE,
    CalibrationIdentity,
    CalibrationVerdict,
    CaptureRecord,
    RecordStep,
    ReviewStep,
    SimpleStepHost,
    SimpleStepSettings,
    SimpleStepsError,
    calibration_evidence,
    capture_identity,
    evidence_for_verdict,
    load_capture_record,
    resolve_calibration_verdict,
    resume_session,
    save_capture_record,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui]

FO, DTL, OH = ANGLES
THREE = (
    CameraAssignment("cam_a", FO),
    CameraAssignment("cam_b", DTL),
    CameraAssignment("cam_c", OH),
)
TWO = THREE[:2]


class FakeHost:
    """Records what the steps ask of the P0a panel."""

    def __init__(self) -> None:
        self.steps: list[SimpleStep] = []
        self.errors: list[tuple[str, str]] = []

    def go_to_step(self, step: SimpleStep) -> None:
        self.steps.append(step)

    def show_error(self, summary: str, details: str) -> None:
        self.errors.append((summary, details))


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _twin_catalog() -> PlanCatalog:
    return PlanCatalog(
        (
            BuiltinPlan("fo_dtl_full", "Full swing", frozenset({FO, DTL})),
            BuiltinPlan("fo_dtl_impact", "Impact zone", frozenset({FO, DTL})),
        )
    )


def _record(qtbot: QtBot, **kwargs: Any) -> RecordStep:
    step = RecordStep(**kwargs)
    qtbot.addWidget(step)
    step.show()
    return step


def _active_record_style() -> str:
    return styling.record_button_style(False)


def test_fake_host_satisfies_the_protocol() -> None:
    assert isinstance(FakeHost(), SimpleStepHost)


# -- Step 4 Record --------------------------------------------------------------
def test_record_is_disabled_with_a_reason_before_any_assignment(
    qtbot: QtBot,
) -> None:
    step = _record(qtbot)
    assert not step.record_button.isEnabled()
    assert step.reason_label.isVisible()
    assert step.reason_label.text()


def test_ambiguous_plan_disables_record_with_a_visible_reason(qtbot: QtBot) -> None:
    step = _record(qtbot, catalog=_twin_catalog())
    step.set_assignments(TWO)
    assert not step.record_button.isEnabled()
    assert step.record_button.styleSheet() != _active_record_style()
    assert step.reason_label.isVisible()
    assert "pick" in step.reason_label.text().lower()
    assert step.plan_picker.isVisible()
    picks = [step.plan_picker.itemData(i) for i in range(step.plan_picker.count())]
    assert [p for p in picks if p] == ["fo_dtl_full", "fo_dtl_impact"]


def test_picking_a_candidate_enables_record(qtbot: QtBot) -> None:
    step = _record(qtbot, catalog=_twin_catalog())
    step.set_assignments(TWO)
    step.plan_picker.setCurrentIndex(step.plan_picker.findData("fo_dtl_impact"))
    assert step.record_button.isEnabled()
    assert not step.reason_label.isVisible()
    assert step.take_metadata({}) == {PLAN_ID_KEY: "fo_dtl_impact"}


def test_unmatched_view_set_names_the_assignment(qtbot: QtBot) -> None:
    step = _record(qtbot)
    step.set_assignments(
        (CameraAssignment("cam_a", DTL), CameraAssignment("cam_b", OH))
    )
    assert not step.record_button.isEnabled()
    assert "cam_a" in step.reason_label.text()
    assert not step.plan_picker.isVisible()


def test_unique_plan_auto_selects_and_writes_plan_id(qtbot: QtBot) -> None:
    step = _record(qtbot)
    step.set_assignments(THREE)
    assert step.record_button.isEnabled()
    assert step.record_button.styleSheet() == _active_record_style()
    assert not step.plan_picker.isVisible()
    assert "three_view" in step.plan_label.text()
    with qtbot.waitSignal(step.record_requested) as blocker:
        step.record_button.click()
    assert blocker.args == ["three_view"]
    assert step.take_metadata({"swing": "s1"}) == {
        "swing": "s1",
        PLAN_ID_KEY: "three_view",
    }


def test_take_metadata_refuses_without_a_selected_plan(qtbot: QtBot) -> None:
    step = _record(qtbot, catalog=_twin_catalog())
    step.set_assignments(TWO)
    with pytest.raises(ValueError, match="selected"):
        step.take_metadata({})


def test_recording_shows_rec_with_elapsed_time_and_stop_is_reachable(
    qtbot: QtBot,
) -> None:
    clock = FakeClock()
    step = _record(qtbot, now=clock)
    step.resize(*SimpleStepSettings().screenshot_size)
    step.set_assignments(THREE)
    assert step.stop_button.isVisible()
    step.record_button.click()
    assert step.starting and not step.recording
    assert not step.rec_indicator.isVisible(), "REC must wait for the recorder"
    step.acknowledge_started()
    clock.t = 75.0
    step.tick()
    assert step.recording
    assert step.rec_indicator.isVisible()
    assert "REC" in step.rec_indicator.text()
    assert step.elapsed_label.text() == "01:15"
    assert not step.record_button.isEnabled()
    assert step.stop_button.isVisible() and step.stop_button.isEnabled()
    assert step.rect().contains(step.stop_button.geometry())
    with qtbot.waitSignal(step.stop_requested):
        step.stop_button.click()
    assert step.stopping, "Stop is a request: the take stays on screen"
    assert step.recording and step.rec_indicator.isVisible()
    assert not step.stop_button.isEnabled()
    step.finish_recording()
    assert not step.recording
    assert not step.rec_indicator.isVisible()
    assert step.record_button.isEnabled()


def test_rec_is_hidden_until_the_recorder_acknowledges(qtbot: QtBot) -> None:
    step = _record(qtbot)
    step.set_assignments(THREE)
    step.record_button.click()
    assert step.starting
    assert not step.rec_indicator.isVisible()
    assert not step.recording
    assert not step.record_button.isEnabled(), "a start cannot race its own request"
    step.abort_take()
    assert not step.starting and not step.recording
    assert not step.rec_indicator.isVisible()
    assert step.record_button.isEnabled()


def test_acknowledgement_without_a_requested_take_raises(qtbot: QtBot) -> None:
    step = _record(qtbot)
    step.set_assignments(THREE)
    with pytest.raises(ValueError, match="waiting"):
        step.acknowledge_started()
    assert not step.recording


def test_reassignment_during_a_take_keeps_stop_enabled(qtbot: QtBot) -> None:
    step = _record(qtbot)
    step.set_assignments(THREE)
    step.record_button.click()
    step.acknowledge_started()
    step.set_assignments(TWO[:1] + (CameraAssignment("cam_b", None),))
    assert step.stop_button.isEnabled()
    assert not step.record_button.isEnabled()


@pytest.mark.parametrize("bad", [None, "cam_a", [THREE[0]]])
def test_set_assignments_rejects_non_tuple_input(qtbot: QtBot, bad: Any) -> None:
    step = _record(qtbot)
    with pytest.raises(TypeError):
        step.set_assignments(bad)


# -- resume ---------------------------------------------------------------------
def _cameras(stalled: str | None = None) -> tuple[CameraStatus, ...]:
    return tuple(
        CameraStatus(
            a.device_id,
            CameraHealth.STALLED if a.device_id == stalled else CameraHealth.LIVE,
            a.angle,
        )
        for a in THREE
    )


def test_resume_lands_on_record_when_every_camera_is_live(qtbot: QtBot) -> None:
    host, step = FakeHost(), _record(qtbot)
    resume_session(host, step, SavedSession("three_view", THREE), _cameras())
    assert host.steps == [SimpleStep.RECORD]
    assert host.errors == []
    assert step.record_button.isEnabled()
    assert step.take_metadata({}) == {PLAN_ID_KEY: "three_view"}


def test_stalled_camera_at_resume_routes_to_step_two(qtbot: QtBot) -> None:
    host, step = FakeHost(), _record(qtbot)
    resume_session(host, step, SavedSession("three_view", THREE), _cameras("cam_b"))
    assert host.steps == [SimpleStep.ASSIGN]
    assert len(host.errors) == 1
    assert "cam_b" in host.errors[0][1]
    assert not step.record_button.isEnabled()


def test_resume_rejects_a_host_without_the_protocol(qtbot: QtBot) -> None:
    step = _record(qtbot)
    with pytest.raises(TypeError, match="SimpleStepHost"):
        not_a_host: Any = object()
        resume_session(not_a_host, step, SavedSession("three_view", THREE), _cameras())


# -- Step 5 Review --------------------------------------------------------------
def _review(qtbot: QtBot, tmp_path: Path, host: FakeHost | None = None) -> ReviewStep:
    review = ReviewStep(layout_store=LayoutStore(user_root=tmp_path / "layouts"))
    qtbot.addWidget(review)
    if host is not None:
        review.bind_host(host)
    review.show()
    return review


def test_review_reuses_the_playback_panel(qtbot: QtBot, tmp_path: Path) -> None:
    review = _review(qtbot, tmp_path)
    assert isinstance(review.playback, PlaybackPanel)
    assert review.playback.isVisible()


def test_preview_only_take_warns_and_allows_continuing(
    qtbot: QtBot, tmp_path: Path
) -> None:
    host = FakeHost()
    review = _review(qtbot, tmp_path, host)
    review.set_verdict(TakeVerdict.PREVIEW_ONLY)
    assert review.verdict_banner.isVisible()
    assert "preview only" in review.verdict_banner.text().lower()
    assert review.next_button.isEnabled()
    with qtbot.waitSignal(review.record_next_requested):
        review.next_button.click()
    assert host.steps == [SimpleStep.RECORD]


def test_calibrated_take_banner_differs(qtbot: QtBot, tmp_path: Path) -> None:
    review = _review(qtbot, tmp_path)
    review.set_verdict(TakeVerdict.PREVIEW_ONLY)
    warning = (review.verdict_banner.text(), review.verdict_banner.styleSheet())
    review.set_verdict(TakeVerdict.CALIBRATED)
    assert review.verdict_banner.isVisible()
    assert (review.verdict_banner.text(), review.verdict_banner.styleSheet()) != warning
    assert review.next_button.text() == "Record next swing"


def test_review_without_a_host_still_emits(qtbot: QtBot, tmp_path: Path) -> None:
    review = _review(qtbot, tmp_path)
    with qtbot.waitSignal(review.record_next_requested):
        review.next_button.click()


@pytest.mark.parametrize("bad", [None, "preview_only", True])
def test_set_verdict_rejects_non_verdicts(
    qtbot: QtBot, tmp_path: Path, bad: Any
) -> None:
    review = _review(qtbot, tmp_path)
    with pytest.raises(TypeError):
        review.set_verdict(bad)


# -- persisted capture record ---------------------------------------------------
@pytest.mark.parametrize("verdict", list(CalibrationVerdict))
def test_calibration_evidence_round_trips_its_verdict(
    verdict: CalibrationVerdict,
) -> None:
    assert resolve_calibration_verdict(evidence_for_verdict(verdict)) is verdict


def _record_for(verdict: CalibrationVerdict) -> CaptureRecord:
    return CaptureRecord(
        "three_view",
        verdict,
        tuple(PlanCameraAssignment(a.device_id, a.angle) for a in THREE),
    )


def test_capture_record_round_trips_through_the_session_folder(tmp_path: Path) -> None:
    record = _record_for(CalibrationVerdict.PASS)
    path = save_capture_record(tmp_path, record)
    assert path.name == CAPTURE_RECORD_FILE
    assert load_capture_record(tmp_path) == record
    assert load_capture_record(tmp_path).saved() == SavedSession(
        "three_view", record.assignments
    )


def test_capture_record_needs_a_plan_and_at_least_one_camera(tmp_path: Path) -> None:
    rows = tuple(PlanCameraAssignment(a.device_id, a.angle) for a in THREE)
    with pytest.raises(ValueError):
        CaptureRecord("  ", CalibrationVerdict.PASS, rows)
    with pytest.raises(ValueError):
        CaptureRecord("three_view", CalibrationVerdict.PASS, ())


@pytest.mark.parametrize("text, match", [("{not json", "not valid JSON")])
def test_a_corrupt_record_is_refused_with_the_file_named(
    tmp_path: Path, text: str, match: str
) -> None:
    (tmp_path / CAPTURE_RECORD_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(SimpleStepsError, match=match):
        load_capture_record(tmp_path)


def test_a_missing_record_is_refused_not_ignored(tmp_path: Path) -> None:
    with pytest.raises(SimpleStepsError, match="no capture record"):
        load_capture_record(tmp_path)


def test_a_record_with_an_unknown_verdict_is_refused(tmp_path: Path) -> None:
    payload = _record_for(CalibrationVerdict.PASS).to_json()
    payload["calibration_verdict"] = "PROBABLY"
    (tmp_path / CAPTURE_RECORD_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SimpleStepsError, match="calibration_verdict"):
        load_capture_record(tmp_path)


def test_capture_record_publish_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#17000: a save that cannot move its validated payload publishes nothing."""
    folder = tmp_path / "session"
    folder.mkdir()
    first = _record_for(CalibrationVerdict.PASS)
    save_capture_record(folder, first)

    def no_move(_src: object, _dst: object, *_args: object) -> None:
        raise OSError("replace refused")

    monkeypatch.setattr(simple_steps.os, "replace", no_move)
    with pytest.raises(OSError, match="replace refused"):
        save_capture_record(folder, _record_for(CalibrationVerdict.FAIL))
    monkeypatch.undo()

    assert load_capture_record(folder) == first
    assert [path.name for path in folder.iterdir()] == [CAPTURE_RECORD_FILE], (
        "no staging artefact survives a refused publication"
    )


def test_record_validation_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#17000: the payload is validated before publication, never after."""
    folder = tmp_path / "session"
    folder.mkdir()
    good = _record_for(CalibrationVerdict.PASS)
    save_capture_record(folder, good)

    def lying(_path: object) -> CaptureRecord:
        return _record_for(CalibrationVerdict.FAIL)

    monkeypatch.setattr(simple_steps, "_read_record_payload", lying)
    with pytest.raises(SimpleStepsError, match="did not read back"):
        save_capture_record(folder, _record_for(CalibrationVerdict.PREVIEW_ONLY))
    monkeypatch.undo()

    assert load_capture_record(folder) == good
    assert [path.name for path in folder.iterdir()] == [CAPTURE_RECORD_FILE]


# -- the calibration identity is (plan, devices, view), not "rows present" -------

MATRIX = [[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]]
LAB_PLAN = "lab_three_view"


def _lens(camera_id: str, *, rms_px: float = 0.4) -> dict[str, object]:
    return {
        "camera_id": camera_id,
        "matrix": MATRIX,
        "distortion": [0.1, -0.01, 0.0, 0.0, 0.001],
        "image_size_px": [1280, 720],
        "rms_px": rms_px,
        "frames_used": 30,
        "frames_without_board": 0,
        "board": {"rows": 6, "columns": 9, "square_m": 0.028},
    }


def _captured(
    tmp_path: Path,
    views: tuple[tuple[str, str], ...] = (("cam_a", "1"), ("cam_b", "2")),
    calibrated: tuple[str, ...] = ("cam_a", "cam_b"),
    *,
    plan: str = LAB_PLAN,
    rms_px: float = 0.4,
) -> SessionMedia:
    """A session bundle: these view identities, calibrated for those cameras."""
    root = tmp_path / "session"
    root.mkdir(parents=True, exist_ok=True)
    doc = root / "intrinsics.json"
    doc.write_text(
        json.dumps([_lens(cam, rms_px=rms_px) for cam in calibrated]), encoding="utf-8"
    )
    return SessionMedia(
        root=root,
        plan_name=plan,
        views=tuple(
            ViewMedia(
                view=name,
                identity=identity,
                recording=None,
                proxy=None,
                observations=None,
                fps=None,
            )
            for name, identity in views
        ),
        swing_summary=None,
        reconstruction=None,
        problems=(),
        intrinsics=doc,
    )


def _admitted(**over: object) -> CalibrationIdentity:
    """The identity of the take that recorded cam_a and cam_b on serials 1 and 2."""
    return CalibrationIdentity.of(
        LAB_PLAN,
        ("cam_a", "cam_b"),
        ("1", "2"),
        **over,  # type: ignore[arg-type]
    )


def test_calibration_identity_is_one_immutable_canonical_triple() -> None:
    identity = CalibrationIdentity.of("lab", ["cam_b", "cam_a"], ["2", "1"])
    assert (identity.plan, identity.devices, identity.view) == (
        "lab",
        ("cam_a", "cam_b"),
        ("1", "2"),
    )
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity("  ", ("cam_a",), ("1",))
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity.of("lab", ("cam_a", ""), ("1",))
    with pytest.raises(AttributeError):
        identity.devices = ("cam_a",)  # type: ignore[misc]


def test_capture_identity_names_the_capture_the_session_shows(tmp_path: Path) -> None:
    media = _captured(tmp_path, calibrated=("cam_a",))
    assert capture_identity(media, ("cam_b", "cam_a")) == CalibrationIdentity.of(
        LAB_PLAN, ("cam_a", "cam_b"), ("1", "2")
    )
    assert capture_identity(media, ("cam_a",)) == CalibrationIdentity.of(
        LAB_PLAN, ("cam_a",), ("1",)
    )


def test_matching_identity_reads_the_pass_it_proves(tmp_path: Path) -> None:
    evidence = calibration_evidence(_captured(tmp_path), _admitted())
    assert evidence is not None
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.PASS


def test_identity_plan_mismatch_refuses_the_pass(tmp_path: Path) -> None:
    """The same cameras on another active plan calibrate this take nothing."""
    media = _captured(tmp_path, plan="lab_face_on_only")
    assert calibration_evidence(media, _admitted()) is None


def test_identity_device_mismatch_refuses_the_pass(tmp_path: Path) -> None:
    """A document that covers part of the admitted cameras is not agreement."""
    media = _captured(tmp_path, calibrated=("cam_a",))
    assert calibration_evidence(media, _admitted()) is None
    extra = _captured(tmp_path / "extra", calibrated=("cam_a", "cam_b", "cam_z"))
    assert calibration_evidence(extra, _admitted()) is None


def test_identity_view_mismatch_refuses_the_pass(tmp_path: Path) -> None:
    """The same view names on re-jacked camera units are another capture."""
    moved = _captured(tmp_path, views=(("cam_a", "1"), ("cam_b", "9")))
    assert calibration_evidence(moved, _admitted()) is None


def test_identity_unit_swap_refuses_the_pass(tmp_path: Path) -> None:
    """Two units swapped between the admitted cameras are another capture.

    The view axis binds each unit to its own camera: the same two serials on
    the same two ports in the other order is an ordinary re-jack, not the
    capture the document calibrated.
    """
    swapped = _captured(tmp_path, views=(("cam_a", "2"), ("cam_b", "1")))
    assert capture_identity(swapped, ("cam_a", "cam_b")) != _admitted()
    assert calibration_evidence(swapped, _admitted()) is None


def test_the_view_axis_binds_each_unit_to_its_camera() -> None:
    """The triple carries the camera-to-unit pairing, one entry per camera."""
    identity = CalibrationIdentity.of("lab", ["cam_b", "cam_a"], ["2", "1"])
    assert identity.view == ("1", "2")
    assert CalibrationIdentity.of("lab", ["cam_a", "cam_b"], ["1", "2"]) == identity
    assert CalibrationIdentity.of("lab", ["cam_a", "cam_b"], ["2", "1"]) != identity
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity.of("lab", ["cam_a", "cam_b"], ["1"])
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity.of("lab", ["cam_a", "cam_a"], ["1", "2"])


def test_a_calibrated_camera_with_no_session_binding_is_refused(
    tmp_path: Path,
) -> None:
    """A calibrated camera the session shows no unit for proves nothing."""
    media = _captured(tmp_path, views=(("cam_a", "1"),))
    with pytest.raises(SimpleStepsError):
        capture_identity(media, ("cam_a", "cam_b"))
    assert calibration_evidence(media, _admitted()) is None


def test_the_identity_refuses_a_plan_it_cannot_name() -> None:
    """``of`` will not coerce a lost plan into the name ``"None"``."""
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity.of(None, ["cam_a"], ["1"])
    with pytest.raises(SimpleStepsError):
        CalibrationIdentity.of(" lab", ["cam_a"], ["1"])


def test_a_failing_row_refuses_whatever_the_identity_claims(tmp_path: Path) -> None:
    """Identity gates the pass direction only; a below-standard row still fails."""
    media = _captured(tmp_path, calibrated=("cam_a",), rms_px=3.0)
    evidence = calibration_evidence(media, _admitted())
    assert evidence is not None
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.FAIL


def test_evidence_without_an_admission_keeps_the_session_reading(
    tmp_path: Path,
) -> None:
    """Step 3 with nothing admitted still follows the session's calibration."""
    evidence = calibration_evidence(_captured(tmp_path))
    assert evidence is not None and evidence.passed is True
    with pytest.raises(SimpleStepsError):
        calibration_evidence(_captured(tmp_path), "lab cam_a cam_b")  # type: ignore[arg-type]


def test_capture_record_identity_must_name_the_admitted_cameras(
    tmp_path: Path,
) -> None:
    rows = tuple(PlanCameraAssignment(a.device_id, a.angle) for a in TWO)
    wrong = CalibrationIdentity.of(LAB_PLAN, ("cam_a", "cam_c"), ("1", "2"))
    with pytest.raises(SimpleStepsError, match="identity"):
        CaptureRecord("face_on_dtl", CalibrationVerdict.PASS, rows, wrong)
    (tmp_path / "session").mkdir()
    record = CaptureRecord("face_on_dtl", CalibrationVerdict.PASS, rows, _admitted())
    save_capture_record(tmp_path / "session", record)
    assert load_capture_record(tmp_path / "session") == record
    payload = json.loads(
        (tmp_path / "session" / CAPTURE_RECORD_FILE).read_text(encoding="utf-8")
    )
    assert payload["calibration_identity"] == {
        "plan": LAB_PLAN,
        "devices": ["cam_a", "cam_b"],
        "view": ["1", "2"],
    }
    stale = dict(payload, calibration_identity={"plan": LAB_PLAN, "devices": ["cam_a"]})
    (tmp_path / "session" / CAPTURE_RECORD_FILE).write_text(
        json.dumps(stale), encoding="utf-8"
    )
    with pytest.raises(SimpleStepsError, match="calibration_identity"):
        load_capture_record(tmp_path / "session")


# -- settings -------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"rec_font_scale": 0.0},
        {"rec_font_scale": float("nan")},
        {"rec_font_scale": True},
        {"tick_ms": 0},
        {"tick_ms": 1.5},
        {"screenshot_size": (0, 900)},
        {"screenshot_size": (1600,)},
    ],
)
def test_bad_settings_raise(overrides: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        SimpleStepSettings(**overrides)


def test_a_record_with_unsorted_identity_devices_is_refused_not_re_paired(
    tmp_path: Path,
) -> None:
    """Sorting ``devices`` alone would move every unit to another camera."""
    rows = tuple(PlanCameraAssignment(a.device_id, a.angle) for a in TWO)
    record = CaptureRecord("face_on_dtl", CalibrationVerdict.PASS, rows, _admitted())
    payload = record.to_json()
    payload["calibration_identity"] = {
        "plan": LAB_PLAN,
        "devices": ["cam_b", "cam_a"],
        "view": ["1", "2"],
    }
    (tmp_path / CAPTURE_RECORD_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SimpleStepsError, match="devices"):
        load_capture_record(tmp_path)


def test_a_v1_record_is_refused_because_view_changed_meaning(tmp_path: Path) -> None:
    payload = _record_for(CalibrationVerdict.PASS).to_json()
    assert payload["schema_version"] == "capture_rig_simple_capture.v2"
    payload["schema_version"] = "capture_rig_simple_capture.v1"
    (tmp_path / CAPTURE_RECORD_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SimpleStepsError, match="schema_version"):
        load_capture_record(tmp_path)
