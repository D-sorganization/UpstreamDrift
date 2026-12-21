"""Step 3 follows the calibration the operator actually applied (#16854).

The Step 2/3 rules landed in #16947, but nothing fed the panel: a session with
a good applied intrinsics document still read "Preview only" forever and
``SimplePanel.preview_only`` could never clear. These tests pin the live
follow-up: evidence derived from the session's intrinsics file (never a
crash, never a pass, on missing or malformed evidence), the panel verdict and
preview-only stamp tracking it, and the tile's session refresh driving it.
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

from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.session import SessionMedia, ViewMedia  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    CalibrationVerdict,
    SimpleStepsError,
    calibration_evidence,
    resolve_calibration_verdict,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]

MATRIX = [[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]]


def _record(
    camera_id: str,
    *,
    rms_px: float = 0.4,
    frames_used: int = 30,
    frames_without_board: int = 0,
) -> dict[str, object]:
    return {
        "camera_id": camera_id,
        "matrix": MATRIX,
        "distortion": [0.1, -0.01, 0.0, 0.0, 0.001],
        "image_size_px": [1280, 720],
        "rms_px": rms_px,
        "frames_used": frames_used,
        "frames_without_board": frames_without_board,
        "board": {"rows": 6, "columns": 9, "square_m": 0.028},
    }


def _media(tmp_path: Path, intrinsics: Path | None) -> SessionMedia:
    views = (
        ViewMedia(
            view="cam_a",
            identity="1",
            recording=None,
            proxy=None,
            observations=None,
            fps=None,
        ),
    )
    return SessionMedia(
        root=tmp_path,
        plan_name="plan",
        views=views,
        swing_summary=None,
        reconstruction=None,
        problems=(),
        intrinsics=intrinsics,
    )


def _write_intrinsics(path: Path, records: object) -> Path:
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


# -- pure evidence derivation -------------------------------------------------


def test_no_media_or_no_intrinsics_is_unknown_not_a_pass(tmp_path: Path) -> None:
    assert calibration_evidence(None) is None
    assert calibration_evidence(_media(tmp_path, None)) is None


def test_good_intrinsics_read_as_a_pass(tmp_path: Path) -> None:
    path = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    evidence = calibration_evidence(_media(tmp_path, path))
    assert evidence is not None
    assert evidence.is_preview is False
    assert evidence.passed is True
    assert evidence.reprojection_error_px == pytest.approx(0.4)
    assert resolve_calibration_verdict(evidence) is CalibrationVerdict.PASS


def test_worst_camera_drives_the_reading(tmp_path: Path) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json",
        [_record("cam_a", rms_px=0.3), _record("cam_b", rms_px=0.9)],
    )
    evidence = calibration_evidence(_media(tmp_path, path))
    assert evidence is not None
    assert evidence.reprojection_error_px == pytest.approx(0.9)
    assert evidence.passed is True


@pytest.mark.parametrize(
    "record",
    [
        _record("cam_a", rms_px=2.5),  # above the 1 px standard
        _record("cam_a", frames_used=3),  # below the frame minimum
    ],
)
def test_a_record_short_of_the_standard_fails(tmp_path: Path, record: dict) -> None:
    path = _write_intrinsics(tmp_path / "intrinsics.json", [record])
    evidence = calibration_evidence(_media(tmp_path, path))
    assert evidence is not None
    assert evidence.passed is False


@pytest.mark.parametrize("rms_px", [float("nan"), float("inf")])
def test_non_finite_rms_is_unknown(tmp_path: Path, rms_px: float) -> None:
    path = _write_intrinsics(
        tmp_path / "intrinsics.json", [_record("cam_a", rms_px=rms_px)]
    )
    assert calibration_evidence(_media(tmp_path, path)) is None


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
        tmp_path / "intrinsics.json", {"cameras": [_record("cam_a")]}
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

    good = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    simple.refresh_calibration(_media(tmp_path, good))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert simple.preview_only is False

    simple.refresh_calibration(_media(tmp_path, None))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True  # losing the calibration re-stamps


def test_mode_shell_forwards_the_calibration_refresh(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    """The tile reaches Step 3 through the shell, not a three-deep chain."""
    shell = rig.mode_shell
    assert shell.simple.preview_only is True

    good = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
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
        tmp_path / "intrinsics.json", [_record("cam_a", rms_px=3.0)]
    )
    simple.refresh_calibration(_media(tmp_path, bad))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL
    assert not simple.calibrate_step.continue_button.isEnabled()
    assert simple.preview_only is True


def test_session_refresh_feeds_step3_end_to_end(
    rig: CaptureRigWidget, tmp_path: Path
) -> None:
    good = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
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

    good = _write_intrinsics(tmp_path / "intrinsics.json", [_record("cam_a")])
    panel.refresh_calibration(_media(tmp_path, good))  # must not raise
    assert panel.preview_only is True  # an unverifiable pass never clears it


def test_garbage_media_is_a_contract_error() -> None:
    with pytest.raises(SimpleStepsError):
        calibration_evidence("not-a-session")
