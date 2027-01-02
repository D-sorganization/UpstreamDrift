"""Simple mode Steps 2 and 3 wired into the panel (#16854, P0a wiring).

Step 2 assigns each camera an angle (FO/DTL/OH) and an auto-exposure toggle;
Step 3 shows the calibration verdict and offers "Continue for preview", which
lands on Record carrying a preview-only verdict, never a pass.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("cv2")

from PyQt6.QtCore import QCoreApplication, QEvent, QSettings  # noqa: E402
from PyQt6.QtWidgets import QApplication, QComboBox, QLabel  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from src.tools.capture_rig import simple_panel  # noqa: E402
from src.tools.capture_rig.gui import CaptureRigWidget  # noqa: E402
from src.tools.capture_rig.simple_panel import Mode, Step  # noqa: E402
from src.tools.capture_rig.simple_steps import (  # noqa: E402
    CalibrationEvidence,
    CalibrationVerdict,
)

pytestmark = [pytest.mark.unit, pytest.mark.ui, pytest.mark.headless_safe]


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


def test_step2_assigns_angle_and_auto_exposure_per_camera(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    step2 = simple.assign_step
    step2.set_cameras(["cam_a", "cam_b"])
    # cam_a: Down-the-line with auto exposure; cam_b: Face-on, manual unknown.
    step2.set_role("cam_a", "DTL")
    step2.set_role("cam_b", "FO")
    step2.set_auto_exposure("cam_a", True)

    by_id = {a.camera_id: a for a in step2.assignments()}
    assert by_id["cam_a"].role == "DTL"
    assert by_id["cam_a"].auto_exposure is True
    assert by_id["cam_b"].role == "FO"
    assert by_id["cam_b"].auto_exposure is False
    rows = {r.camera_id: r for r in step2.rows()}
    assert rows["cam_a"].role_label == "Down-the-line"
    assert rows["cam_a"].exposure_text == "Auto (may blur fast motion)"


def test_step2_asks_for_an_angle_instead_of_calling_it_unavailable(
    rig: CaptureRigWidget,
) -> None:
    step2 = rig.mode_shell.simple.assign_step
    step2.set_cameras(["cam_a"])
    combo = step2.findChild(QComboBox)
    assert combo is not None
    assert combo.currentText() == "Choose an angle"
    assert combo.findText("Unavailable") == -1
    assert step2.assignments()[0].role is None


def test_step2_warns_on_duplicate_role(rig: CaptureRigWidget) -> None:
    step2 = rig.mode_shell.simple.assign_step
    step2.set_cameras(["cam_a", "cam_b"])
    step2.set_role("cam_a", "FO")
    step2.set_role("cam_b", "FO")
    assert "cam_a" in step2.warning_text()
    assert "cam_b" in step2.warning_text()
    step2.set_role("cam_b", "OH")
    assert step2.warning_text() == ""


def test_step3_defaults_to_preview_only_and_continue_goes_to_record(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    step3 = simple.calibrate_step
    assert step3.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert "Preview only" in step3.status_text()
    assert step3.continue_button.text() == "Continue for preview"
    assert step3.continue_button.isEnabled()

    step3.continue_button.click()
    assert simple.current_step() is Step.RECORD
    assert simple.preview_only is True


def test_step3_failed_calibration_blocks_continue(rig: CaptureRigWidget) -> None:
    step3 = rig.mode_shell.simple.calibrate_step
    step3.set_evidence(CalibrationEvidence(is_preview=False, passed=False))
    assert step3.verdict() is CalibrationVerdict.FAIL
    assert not step3.continue_button.isEnabled()
    assert step3.continue_button.text() == "Continue to Record"
    step3.set_evidence(None)  # recalibrating again restores the preview wording
    assert step3.continue_button.text() == "Continue for preview"


def test_step3_unknown_pass_state_is_never_a_pass(rig: CaptureRigWidget) -> None:
    simple = rig.mode_shell.simple
    simple.set_calibration_evidence(CalibrationEvidence(is_preview=False, passed=None))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    simple.calibrate_step.continue_button.click()
    assert simple.preview_only is True


def test_step3_pass_continues_without_preview_only(rig: CaptureRigWidget) -> None:
    simple = rig.mode_shell.simple
    simple.set_calibration_evidence(
        CalibrationEvidence(is_preview=False, passed=True, reprojection_error_px=0.4)
    )
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PASS
    assert "Calibrated" in simple.calibrate_step.status_text()
    assert simple.calibrate_step.continue_button.text() == "Continue to Record"
    simple.calibrate_step.continue_button.click()
    assert simple.current_step() is Step.RECORD
    assert simple.preview_only is False


def _process_pending_deletes() -> None:
    for _ in range(5):
        QApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _label_count(widget: object) -> int:
    return len(widget.findChildren(QLabel))


def test_step2_repeated_visits_do_not_leak_or_overlap_labels(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    step2 = simple.assign_step
    step2.set_cameras(["cam_a", "cam_b"])
    step2.set_role("cam_a", "DTL")
    step2.set_auto_exposure("cam_a", True)
    _process_pending_deletes()
    expected = _label_count(step2)
    # One name and one live picture per camera, +1 for the duplicate-angle warning,
    # +1 for the note beside the Next button.
    assert expected == 6

    # go_to(Step.ASSIGN) rebuilds via set_cameras(chips.states()) on
    # every visit; the rig here has no live cameras, so rebuild directly.
    step2.set_cameras(["cam_a", "cam_b"])
    step2.set_cameras(["cam_a", "cam_b"])
    _process_pending_deletes()

    assert _label_count(step2) == expected
    by_id = {a.camera_id: a for a in step2.assignments()}
    assert by_id["cam_a"].role == "DTL"
    assert by_id["cam_a"].auto_exposure is True


def test_step3_fail_verdict_never_advances_or_clears_preview_only(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    assert simple.preview_only is True
    with pytest.raises((ValueError, AssertionError)):
        simple._on_continue_preview(CalibrationVerdict.FAIL)
    assert simple.preview_only is True  # unchanged: handler rejected FAIL
    assert simple.current_step() is not Step.RECORD


def test_step3_evidence_degrading_after_pass_restores_preview_only(
    rig: CaptureRigWidget,
) -> None:
    simple = rig.mode_shell.simple
    simple.set_calibration_evidence(
        CalibrationEvidence(is_preview=False, passed=True, reprojection_error_px=0.4)
    )
    simple.calibrate_step.continue_button.click()
    assert simple.preview_only is False

    simple.set_calibration_evidence(CalibrationEvidence(is_preview=True, passed=True))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.PREVIEW_ONLY
    assert simple.preview_only is True

    simple.set_calibration_evidence(
        CalibrationEvidence(is_preview=False, passed=True, reprojection_error_px=0.4)
    )
    assert simple.preview_only is False
    simple.set_calibration_evidence(CalibrationEvidence(is_preview=False, passed=False))
    assert simple.calibrate_step.verdict() is CalibrationVerdict.FAIL
    assert simple.preview_only is True
