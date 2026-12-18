"""Failing-first headless TDD suite for UpstreamDrift#16854 Step 2/3 gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.tools.capture_rig import simple_steps23_gate as g

pytestmark = pytest.mark.unit

A, R = g.CameraExposureAssignment, g.CameraExposureReadback
V2, V3 = g.verify_step2_assignment_readback, g.evaluate_step3_calibration_lock
SEAL, P = g.seal_steps23_setup_receipt, g.CalibrationProbeInput
A2 = (A("cam_fo", "face_on", 5e-4, 120.0), A("cam_dtl", "down_the_line", 5e-4, 120.0))
R2 = (R("cam_fo", 0.00051, 119.5, False), R("cam_dtl", 0.00049, 120.0, False))


def _ok(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_ac1_ac2_step2_bijection_and_readback_gate() -> None:
    rep = V2(A2, R2)
    _ok(rep.step2_ready and not rep.blocking_reasons, "step2_ready")
    _ok(rep.max_exposure_rel_err == pytest.approx(0.02, abs=1e-12), "2% err")
    with pytest.raises(g.DuplicateAngleAssignmentError):
        V2((A2[0], A("cam_dtl", "face_on", 0.0005, 120.0)), R2)
    with pytest.raises(g.CameraReadbackMismatchError):
        V2(A2, (R2[0], R("cam_other", 0.0005, 120.0, False)))
    bad_rep, p = V2(A2, (R("cam_fo", 0.0020, 60.0, True), R2[1])), "cam_fo:"
    _ok(not bad_rep.step2_ready, "Drifted readback must block Step 2")
    exp = (f"{p}auto_exposure_active", f"{p}exposure_drift", f"{p}fps_shortfall")
    _ok(bad_rep.blocking_reasons == exp, "reasons")


def test_ac3_ac4_step3_preview_only_and_calibrated_tier_lock() -> None:
    vm = V3(V2(A2[:1], R2[:1]))
    _ok(vm.verdict == "preview_only" and vm.can_advance_to_record, "m1")
    _ok(vm.preview_only and not vm.metric_3d_eligible, "m2")
    _ok(vm.reason_code == "single_camera_monocular", "m3")
    rep, c2, h = V2(A2, R2), ("cam_fo", "cam_dtl"), "a" * 64
    for probe, rsn in (
        (None, "calibration_missing"),
        (P(("cam_fo",), 0.4, 100.0, h), "calibration_camera_mismatch"),
        (P(c2, 1.35, 100.0, h), "reproj_rms_exceeded"),
        (P(c2, 0.4, 90000.0, h), "calibration_stale"),
    ):
        v = V3(rep, calibration_probe=probe)
        y = v.verdict == v.claim_tier == "preview_only"
        _ok(y and v.can_advance_to_record and not v.metric_3d_eligible, rsn)
        _ok(v.reason_code == rsn, rsn)
    v3d = V3(rep, P(("cam_dtl", "cam_fo"), 0.42, 600.0, "b" * 64))
    _ok(v3d.verdict == "calibrated_ready" and not v3d.preview_only, "ready")
    _ok(v3d.metric_3d_eligible and v3d.claim_tier == "calibrated_multiview", "3d")


def test_ac5_receipt_sealing_and_blocked_refusal(tmp_path: Path) -> None:
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    rep_ab, rep_ba = V2(A2, R2), V2(A2[::-1], R2[::-1])
    r1, r2 = SEAL(s1, "s1", rep_ab, V3(rep_ab)), SEAL(s2, "s1", rep_ba, V3(rep_ba))
    _ok(r1.receipt_sha256 == r2.receipt_sha256 != g.EMPTY_SHA256, "sha")
    _ok(g.verify_steps23_receipt_digest(r1) and not list(s1.glob("*.tmp")), "tmp")
    d = json.loads((s1 / "simple_steps23_receipt.json").read_text("utf-8"))
    _ok(d["claim_tier"] == "preview_only" and not d["metric_3d_eligible"], "ok")
    blocked = V2(A2, (R("cam_fo", 0.002, 120.0, True), R2[1]))
    with pytest.raises(g.StepAdvanceBlockedError):
        SEAL(tmp_path / "s3", "s3", blocked, V3(blocked))


def test_ac6_pre_coercion_and_qt_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setitem(sys.modules, "PyQt6", None)
    for bad in (True, np.bool_(False), float("nan"), float("inf"), -0.001, 0.0):
        with pytest.raises(g.Steps23ContractError):
            A("cam_fo", "face_on", bad, 120.0)  # type: ignore[arg-type]
    with pytest.raises(g.Steps23ContractError):
        P(("cam_fo", "cam_dtl"), 0.4, 10.0, g.EMPTY_SHA256)
    with pytest.raises(g.Steps23ContractError):
        A("aa:bb:cc:dd:ee:ff", "face_on", 0.0005, 120.0)
