"""Failing-first headless TDD suite for UpstreamDrift#16854 Step 2/3 gate."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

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


def test_ac7_forged_step2_report_is_refused_before_tiering() -> None:
    good = V2(A2, R2)
    probe = P(("cam_dtl", "cam_fo"), 0.42, 600.0, "b" * 64)
    forged = (
        g.Step2ReadbackReport(True, good.verified_bindings, 9.9, ()),
        g.Step2ReadbackReport(
            True, good.verified_bindings, 0.02, ("cam_fo:exposure_drift",)
        ),
        g.Step2ReadbackReport(True, (), 0.0, ()),
        g.Step2ReadbackReport(False, good.verified_bindings, 0.02, ()),
    )
    for rep in forged:
        with pytest.raises(g.Steps23ContractError):
            V3(rep, probe)


def test_ac8_sealer_binds_verdict_report_and_extrinsics(tmp_path: Path) -> None:
    rep, h = V2(A2, R2), "b" * 64
    probe = P(("cam_dtl", "cam_fo"), 0.42, 600.0, h)
    v3d = V3(rep, probe)
    with pytest.raises(g.Steps23ContractError):
        SEAL(tmp_path / "a", "s1", rep, v3d, calibration_probe=probe)
    with pytest.raises(g.Steps23ContractError):
        SEAL(tmp_path / "b", "s1", rep, v3d, extrinsics_sha256=h)
    with pytest.raises(g.Steps23ContractError):
        SEAL(
            tmp_path / "c",
            "s1",
            rep,
            v3d,
            extrinsics_sha256="c" * 64,
            calibration_probe=probe,
        )
    ok = SEAL(
        tmp_path / "d", "s1", rep, v3d, extrinsics_sha256=h, calibration_probe=probe
    )
    _ok(ok.metric_3d_eligible and ok.extrinsics_sha256 == h, "calibrated seal")
    blocked = V2(A2, (R("cam_fo", 0.002, 120.0, True), R2[1]))
    forged_v = g.Step3CalibrationVerdict(
        "calibrated_ready", True, False, "calibrated_multiview", True, "x"
    )
    with pytest.raises(g.Steps23ContractError):
        SEAL(
            tmp_path / "e",
            "s1",
            blocked,
            forged_v,
            extrinsics_sha256=h,
            calibration_probe=probe,
        )
    lying_v = g.Step3CalibrationVerdict(
        "preview_only", True, True, "preview_only", True, "calibration_missing"
    )
    with pytest.raises(g.Steps23ContractError):
        SEAL(tmp_path / "f", "s1", rep, lying_v)


_HUGE = 10**400  # a Python int too large for float()
_SHA = "a" * 64


@pytest.mark.parametrize("sign", [1, -1], ids=["pos", "neg"])
@pytest.mark.parametrize(
    "build",
    [
        lambda h: A("cam_a", "ang_a", h, 60.0),
        lambda h: A("cam_a", "ang_a", 0.004, h),
        lambda h: R("cam_a", h, 60.0, False),
        lambda h: R("cam_a", 0.004, h, False),
        lambda h: P(("cam_a", "cam_b"), h, 10.0, _SHA),
        lambda h: P(("cam_a", "cam_b"), 0.5, h, _SHA),
        lambda h: V2(A2, R2, max_exposure_rel_err=h),
        lambda h: V3(V2(A2, R2), max_reproj_rms_px=h),
    ],
    ids=[
        "assign_exp",
        "assign_fps",
        "readback_exp",
        "readback_fps",
        "probe_rms",
        "probe_age",
        "max_exposure_rel_err",
        "max_reproj_rms_px",
    ],
)
def test_huge_int_raises_the_contract_error(
    build: Callable[[int], object], sign: int
) -> None:
    with pytest.raises(g.Steps23ContractError):
        build(sign * _HUGE)


@pytest.mark.parametrize(
    "build",
    [
        lambda: V2(cast(Any, (A2[0], "cam_dtl")), R2),
        lambda: V2(A2, cast(Any, (R2[0], None))),
        lambda: V2(cast(Any, None), R2),
        lambda: P(cast(Any, (["cam_a"], "cam_b")), 0.5, 10.0, _SHA),
        lambda: P(cast(Any, None), 0.5, 10.0, _SHA),
    ],
    ids=["assign_elem", "readback_elem", "assign_none", "probe_list_id", "probe_none"],
)
def test_wrong_type_elements_raise_the_contract_error(
    build: Callable[[], object],
) -> None:
    with pytest.raises(g.Steps23ContractError):
        build()
