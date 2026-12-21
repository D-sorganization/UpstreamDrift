"""Step 3 follows the calibration the operator actually applied (#16854).

The Step 2/3 rules landed in #16947, but nothing fed the panel: a session with
a good applied intrinsics document still read "Preview only" forever and
``SimplePanel.preview_only`` could never clear. These tests pin the live
follow-up: evidence derived from the session's intrinsics file (never a
crash, never a pass, on missing or malformed evidence), the panel verdict and
preview-only stamp tracking it, and the tile's session refresh driving it.

A calibration is only evidence for *this* session: the records have to name
this session's active cameras exactly once each, and each record has to be
usable (finite matrix, a distortion vector that fits a declared model, the
captured resolution). A pre-existing row that merely looks fine never
carries a session on its own.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from PyQt6.QtCore import QSettings  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.motion_capture.reconstruct.intrinsics import IntrinsicsRecord  # noqa: E402
from src.shared.python.core.contracts import PreconditionError  # noqa: E402
from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.session import SessionMedia, ViewMedia  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    CalibrationEvidence,
    CalibrationRefusal,
    CalibrationVerdict,
    SimpleStepsError,
    calibration_evidence,
    resolve_calibration_verdict,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

SIZE = (1280, 720)
MATRIX = [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]
DISTORTION = [0.1, -0.01, 0.0, 0.0, 0.001]


def _record(
    camera_id: str,
    *,
    matrix: object = MATRIX,
    distortion: object = DISTORTION,
    image_size: tuple[int, int] = SIZE,
    rms_px: float = 0.4,
    frames_used: int = 30,
    frames_without_board: int = 0,
) -> dict[str, object]:
    return {
        "camera_id": camera_id,
        "matrix": matrix,
        "distortion": distortion,
        "image_size_px": list(image_size),
        "rms_px": rms_px,
        "frames_used": frames_used,
        "frames_without_board": frames_without_board,
        "board": {"rows": 6, "columns": 9, "square_m": 0.028},
    }


def _view(name: str, *, size: tuple[int, int] | None = SIZE) -> ViewMedia:
    """An active session camera: it has a recording and its probed frame size."""
    return ViewMedia(
        view=name,
        identity=f"serial-{name}",
        recording=Path(f"{name}.mp4"),
        proxy=None,
        observations=None,
        fps=60.0,
        frame_size=size,
    )


def _media(
    tmp_path: Path,
    intrinsics: Path | None,
    views: tuple[ViewMedia, ...] | None = None,
) -> SessionMedia:
    return SessionMedia(
        root=tmp_path,
        plan_name="plan",
        views=(_view("cam_a"), _view("cam_b")) if views is None else views,
        swing_summary=None,
        reconstruction=None,
        problems=(),
        intrinsics=intrinsics,
    )


def _write_intrinsics(path: Path, records: object) -> Path:
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def _refused(evidence: CalibrationEvidence | None, camera_id: str) -> str:
    """Assert ``camera_id`` is refused (a named FAIL, not a bare False)."""
    assert evidence is not None
    assert evidence.passed is False
    matches = [r for r in evidence.refusals if r.camera_id == camera_id]
    assert len(matches) == 1, evidence.refusals
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.FAIL
    return matches[0].reason


# -- pure evidence derivation -------------------------------------------------


def test_no_media_or_no_intrinsics_is_unknown_not_a_pass(tmp_path: Path) -> None:
    assert calibration_evidence(None) is None
    assert calibration_evidence(_media(tmp_path, None)) is None


def test_two_intact_cameras_with_valid_intrinsics_pass(tmp_path: Path) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a"), _record("cam_b", rms_px=0.7)],
    )
    evidence = calibration_evidence(_media(tmp_path, path))
    assert evidence is not None
    assert evidence.is_preview is False
    assert evidence.passed is True
    assert evidence.refusals == ()
    assert evidence.reprojection_error_px == pytest.approx(0.7)
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.PASS


def test_a_record_for_another_session_never_carries_this_one(tmp_path: Path) -> None:
    """The old defect: one fine pre-existing row made the whole session pass."""
    path = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_b")
    assert "no intrinsics record" in reason


def test_two_records_for_one_camera_are_refused(tmp_path: Path) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a"), _record("cam_a", rms_px=0.9), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "2 intrinsics records" in reason


def test_a_record_for_an_inactive_camera_is_stale_and_refused(
    tmp_path: Path,
) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a"), _record("cam_b"), _record("cam_old")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_old")
    assert "not active in this session" in reason


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_matrix_is_refused(tmp_path: Path, bad: float) -> None:
    matrix = [[1000.0, 0.0, 640.0], [0.0, bad, 360.0], [0.0, 0.0, 1.0]]
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", matrix=matrix), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "matrix" in reason
    assert "non-finite" in reason


def test_a_ragged_matrix_is_refused_not_a_crash(tmp_path: Path) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", matrix=[[1.0, 2.0], [3.0]]), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "matrix" in reason


@pytest.mark.parametrize("distortion", [[0.1, 0.2, 0.0, 0.0, 0.0, 0.5], [], [1.0]])
def test_a_distortion_that_fits_no_declared_model_is_refused(
    tmp_path: Path, distortion: list[float]
) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", distortion=distortion), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "distortion" in reason


@pytest.mark.parametrize("count", [4, 5, 8, 12, 14])
def test_every_opencv_distortion_layout_is_admitted(count: int) -> None:
    record = IntrinsicsRecord.model_validate(
        _record("cam_a", distortion=[0.01] * count)
    )
    assert record.distortion_model is not None
    assert record.refusal(SIZE) is None


def test_a_non_finite_distortion_coefficient_is_refused(tmp_path: Path) -> None:
    distortion = [0.1, float("nan"), 0.0, 0.0, 0.0]
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", distortion=distortion), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "distortion" in reason
    assert "non-finite" in reason


def test_a_resolution_that_differs_from_the_captured_frames_is_refused(
    tmp_path: Path,
) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", image_size=(1920, 1080)), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "1920x1080" in reason
    assert "1280x720" in reason


def test_an_unknown_captured_frame_size_is_refused(tmp_path: Path) -> None:
    views = (_view("cam_a", size=None), _view("cam_b"))
    path = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a"), _record("cam_b")]
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path, views)), "cam_a")
    assert "is unknown" in reason


def test_a_session_with_no_active_cameras_is_unknown_not_a_pass(
    tmp_path: Path,
) -> None:
    inactive = ViewMedia(
        view="cam_a",
        identity="1",
        recording=None,
        proxy=None,
        observations=None,
        fps=None,
    )
    path = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    assert calibration_evidence(_media(tmp_path, path, (inactive,))) is None


@pytest.mark.parametrize(
    "record",
    [
        _record("cam_a", rms_px=2.5),  # above the 1 px standard
        _record("cam_a", frames_used=3),  # below the frame minimum
    ],
)
def test_a_record_short_of_the_standard_is_refused_with_the_standard(
    tmp_path: Path, record: dict
) -> None:
    path = _write_intrinsics(tmp_path / "intrinsics.json", [record, _record("cam_b")])
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "RMS" in reason or "frames" in reason


@pytest.mark.parametrize("rms_px", [float("nan"), float("inf")])
def test_a_non_finite_rms_is_refused(tmp_path: Path, rms_px: float) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", rms_px=rms_px), _record("cam_b")],
    )
    reason = _refused(calibration_evidence(_media(tmp_path, path)), "cam_a")
    assert "RMS" in reason


def test_refusals_cannot_carry_a_pass() -> None:
    with pytest.raises(SimpleStepsError):
        CalibrationEvidence(
            is_preview=False,
            passed=True,
            refusals=(CalibrationRefusal("cam_a", "no record"),),
        )


def test_the_record_predicate_asserts_its_frame_size_precondition() -> None:
    record = IntrinsicsRecord.model_validate(_record("cam_a"))
    with pytest.raises(PreconditionError):
        record.refusal((0, 720))


@pytest.mark.parametrize("payload", ["not json", [], {"cameras": "nope"}, [{}]])
def test_missing_or_malformed_evidence_is_unknown_never_a_crash(
    tmp_path: Path, payload: object
) -> None:
    path = tmp_path / "intrinsics.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        _write_intrinsics(path, payload)
    assert calibration_evidence(_media(tmp_path, path)) is None
    gone = tmp_path / "deleted.json"
    assert calibration_evidence(_media(tmp_path, gone)) is None


def test_dict_shaped_document_is_accepted(tmp_path: Path) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        {"cameras": [_record("cam_a"), _record("cam_b")]},
    )
    evidence = calibration_evidence(_media(tmp_path, path))
    assert evidence is not None and evidence.passed is True


# -- panel follow-up -----------------------------------------------------------


@pytest.fixture
def rig(qtbot: QtBot, tmp_path: Path) -> Iterator[CaptureRigWidget]:
    """Yield the rig in isolated Simple mode."""
    settings = QSettings(str(tmp_path / "rig.ini"), QSettings.Format.IniFormat)
    settings.setValue(simple_panel.MODE_KEY, Mode.SIMPLE.value)
    widget = CaptureRigWidget(settings=settings)
    qtbot.addWidget(widget)
    widget.show()
    yield widget
    widget.shutdown()


def test_refresh_clears_preview_only_only_on_a_pass(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    assert simple.preview_only is True  # uncalibrated default

    good = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a"), _record("cam_b")]
    )
    simple.refresh_calibration(_media(tmp_path, good))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert simple.preview_only is False

    simple.refresh_calibration(_media(tmp_path, None))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True  # losing the calibration re-stamps


def test_a_partial_calibration_blocks_continue(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    partial = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    simple.refresh_calibration(_media(tmp_path, partial))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL
    assert not simple.calibrate_step.continue_button.isEnabled()
    assert simple.preview_only is True
    # The refusal is visible to the operator, not a bare FAIL chip.
    assert "cam_b" in simple.calibrate_step.status.toolTip()


def test_mode_shell_forwards_the_calibration_refresh(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """The tile reaches Step 3 through the shell, not a three-deep chain."""
    shell = rig.mode_shell
    assert shell.simple.preview_only is True

    good = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a"), _record("cam_b")]
    )
    shell.refresh_calibration(_media(tmp_path, good))
    assert shell.simple.calibrate_step is not None
    assert shell.simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert shell.simple.preview_only is False

    shell.refresh_calibration(None)
    assert shell.simple.preview_only is True


def test_refresh_bad_calibration_blocks_continue(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    simple = rig.mode_shell.simple
    bad = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a", rms_px=3.0), _record("cam_b")]
    )
    simple.refresh_calibration(_media(tmp_path, bad))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL
    assert not simple.calibrate_step.continue_button.isEnabled()
    assert simple.preview_only is True


def test_session_refresh_feeds_step3_end_to_end(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    good = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a"), _record("cam_b")]
    )
    rig._apply_workflow(_media(tmp_path, good))
    assert rig.mode_shell.simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    rig._apply_workflow(None)
    assert rig.mode_shell.simple.preview_only is True


def test_refresh_is_inert_when_the_steps_page_is_unavailable(
    rig: CaptureRigWidget,
    tmp_path: Path,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_a: object, **_k: object) -> object:
        raise simple_panel.SimpleStepsError("settings file missing")

    monkeypatch.setattr(simple_panel, "load_simple_steps_settings", broken)
    panel = simple_panel.SimplePanel(rig)
    qtbot.addWidget(panel)
    assert panel.calibrate_step is None  # the labelled unavailable page

    good = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a"), _record("cam_b")]
    )
    panel.refresh_calibration(_media(tmp_path, good))  # must not raise
    assert panel.preview_only is True  # an unverifiable pass never clears it


def test_garbage_media_is_a_contract_error() -> None:
    with pytest.raises(SimpleStepsError):
        calibration_evidence("not-a-session")
