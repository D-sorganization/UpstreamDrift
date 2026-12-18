"""Headless Step 2/3 hardware-readback verifier, tier lock, and receipt sealer."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure, require

SCHEMA_VERSION: str = "capture-rig-simple-steps23-receipt/1"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EPS_S: float = 1e-12


class Steps23ContractError(ContractViolationError, ValueError):
    """Base contract error for Step 2/3 verification and receipt sealing."""


class DuplicateAngleAssignmentError(Steps23ContractError):
    """Raised when two cameras are assigned the same angle_id."""


class CameraReadbackMismatchError(Steps23ContractError):
    """Raised when assignment and readback camera_id sets do not match."""


class StepAdvanceBlockedError(Steps23ContractError):
    """Raised when sealing is attempted while Step 2/3 blocks advancing."""


_E = Steps23ContractError


def _dbc(c: bool, msg: str, val: Any = None, exc: Any = _E, pre: bool = True) -> None:
    if not c:
        try:
            (require if pre else ensure)(False, msg, val)
        except ContractViolationError:
            pass
        raise exc("pre" if pre else "post", msg, val)


def _f64(val: Any, name: str) -> float:
    _dbc(not isinstance(val, (bool, np.bool_)), f"{name} bool", val)
    _dbc(isinstance(val, (int, float, np.integer, np.floating)), f"{name} type", val)
    try:
        fval = float(val)
    except OverflowError:
        fval = math.inf
    _dbc(math.isfinite(fval), f"{name} non-finite", val)
    return 0.0 if fval == 0.0 else fval


def _tok(val: Any, name: str) -> str:
    _dbc(isinstance(val, str) and bool(_TOKEN_RE.fullmatch(val)), f"bad {name}", val)
    return val


def _sha(val: Any, name: str) -> str:
    ok = isinstance(val, str) and bool(_SHA256_RE.fullmatch(val))
    _dbc(ok and val != EMPTY_SHA256, f"bad {name}", val)
    return val


def _canon(payload: dict[str, Any]) -> bytes:
    def norm(o: Any) -> Any:
        if isinstance(o, float):
            return 0.0 if o == 0.0 else o
        if isinstance(o, dict):
            return {k: norm(v) for k, v in o.items()}
        return [norm(v) for v in o] if isinstance(o, (list, tuple)) else o

    s = json.dumps(
        norm(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return s.encode()


@dataclass(frozen=True, slots=True)
class CameraExposureAssignment:
    """Operator Step 2 camera angle, shutter, and FPS target."""

    camera_id: str
    angle_id: str
    target_exposure_s: float
    target_fps_hz: float

    def __post_init__(self) -> None:
        _tok(self.camera_id, "camera_id")
        _tok(self.angle_id, "angle_id")
        exp, fps = _f64(self.target_exposure_s, "exp"), _f64(self.target_fps_hz, "fps")
        _dbc(1.0e-5 <= exp <= 0.020 and fps >= 30.0 and exp <= 1.0 / fps, "bounds", exp)
        object.__setattr__(self, "target_exposure_s", exp)
        object.__setattr__(self, "target_fps_hz", fps)


@dataclass(frozen=True, slots=True)
class CameraExposureReadback:
    """Hardware driver readback for active shutter, FPS, and AE state."""

    camera_id: str
    actual_exposure_s: float
    actual_fps_hz: float
    auto_exposure_enabled: bool

    def __post_init__(self) -> None:
        _tok(self.camera_id, "camera_id")
        exp, fps = _f64(self.actual_exposure_s, "exp"), _f64(self.actual_fps_hz, "fps")
        _dbc(exp > 0.0 and fps > 0.0, "readback <= 0", (exp, fps))
        _dbc(isinstance(self.auto_exposure_enabled, bool), "AE not bool")
        object.__setattr__(self, "actual_exposure_s", exp)
        object.__setattr__(self, "actual_fps_hz", fps)


@dataclass(frozen=True, slots=True)
class VerifiedCameraBinding:
    """Canonically verified camera-to-angle binding with readback metrics."""

    camera_id: str
    angle_id: str
    actual_exposure_s: float
    actual_fps_hz: float
    exposure_rel_err: float


@dataclass(frozen=True, slots=True)
class Step2ReadbackReport:
    """Result of Step 2 bijection and hardware readback verification."""

    step2_ready: bool
    verified_bindings: tuple[VerifiedCameraBinding, ...]
    max_exposure_rel_err: float
    blocking_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CalibrationProbeInput:
    """Calibration summary input for Step 3 epistemic tier evaluation."""

    calibrated_camera_ids: tuple[str, ...]
    reproj_rms_px: float
    calibration_age_s: float
    extrinsics_sha256: str

    def __post_init__(self) -> None:
        cids = self.calibrated_camera_ids
        _dbc(isinstance(cids, tuple) and bool(cids), "cam_ids must be a tuple", cids)
        for cid in cids:
            _tok(cid, "cid")
        _dbc(len(set(cids)) == len(cids), "bad cam_ids")
        rms, age = _f64(self.reproj_rms_px, "rms"), _f64(self.calibration_age_s, "age")
        _dbc(rms > 0.0 and age >= 0.0, "bad rms/age", (rms, age))
        _sha(self.extrinsics_sha256, "sha")
        object.__setattr__(self, "calibrated_camera_ids", tuple(sorted(cids)))
        object.__setattr__(self, "reproj_rms_px", rms)
        object.__setattr__(self, "calibration_age_s", age)


@dataclass(frozen=True, slots=True)
class Step3CalibrationVerdict:
    """Step 3 calibration tier lock verdict."""

    verdict: Literal["blocked_step2", "preview_only", "calibrated_ready"]
    can_advance_to_record: bool
    preview_only: bool
    claim_tier: Literal["unqualified", "preview_only", "calibrated_multiview"]
    metric_3d_eligible: bool
    reason_code: str


@dataclass(frozen=True, slots=True)
class Steps23SetupReceiptV1:
    """Tamper-evident RFC-8259 setup receipt for Step 4 handoff."""

    schema_version: str
    session_id: str
    verified_bindings: tuple[VerifiedCameraBinding, ...]
    verdict: str
    claim_tier: str
    preview_only: bool
    metric_3d_eligible: bool
    reason_code: str
    extrinsics_sha256: str | None
    receipt_sha256: str


def verify_step2_assignment_readback(
    assignments: Sequence[CameraExposureAssignment],
    readbacks: Sequence[CameraExposureReadback],
    *,
    max_exposure_rel_err: float = 0.05,
    min_fps_ratio: float = 0.98,
) -> Step2ReadbackReport:
    """Verify Step 2 camera-angle bijection and hardware readbacks."""
    max_err, min_fps = _f64(max_exposure_rel_err, "err"), _f64(min_fps_ratio, "fps")
    _dbc(0.0 < max_err <= 0.10 and 0.90 <= min_fps <= 1.0, "tolerance bounds")
    _dbc(bool(assignments) and bool(readbacks), "empty inputs")
    typed = all(isinstance(a, CameraExposureAssignment) for a in assignments) and all(
        isinstance(r, CameraExposureReadback) for r in readbacks
    )
    _dbc(typed, "assignments/readbacks element type")
    am, rm = {a.camera_id: a for a in assignments}, {r.camera_id: r for r in readbacks}
    ok = len(am) == len(assignments) and len(rm) == len(readbacks)
    _dbc(ok and set(am) == set(rm), "mismatch", None, CameraReadbackMismatchError)
    angles = [a.angle_id for a in assignments]
    _dbc(len(set(angles)) == len(angles), "dup", None, DuplicateAngleAssignmentError)
    bindings, reasons, B = [], [], VerifiedCameraBinding
    for cid in sorted(am):
        a, r = am[cid], rm[cid]
        rel = abs(r.actual_exposure_s - a.target_exposure_s) / a.target_exposure_s
        ae, af = r.actual_exposure_s, r.actual_fps_hz
        if r.auto_exposure_enabled:
            reasons.append(f"{cid}:auto_exposure_active")
        if rel > max_err:
            reasons.append(f"{cid}:exposure_drift")
        if ae > 1.0 / af + _EPS_S:
            reasons.append(f"{cid}:exposure_exceeds_frame_period")
        if af < a.target_fps_hz * min_fps:
            reasons.append(f"{cid}:fps_shortfall")
        bindings.append(B(cid, a.angle_id, ae, af, rel))
    blocked = tuple(sorted(reasons))
    ready = len(blocked) == 0
    _dbc(ready is (not blocked and len(bindings) >= 1), "POST-01", pre=False)
    max_obs = max(b.exposure_rel_err for b in bindings)
    return Step2ReadbackReport(ready, tuple(bindings), max_obs, blocked)


_VERDICT_FLAGS: dict[str, tuple[bool, bool, str, bool]] = {
    "blocked_step2": (False, True, "unqualified", False),
    "preview_only": (True, True, "preview_only", False),
    "calibrated_ready": (True, False, "calibrated_multiview", True),
}
_MAX_REPORT_REL_ERR = 0.10


def _check_report(rep: Any) -> tuple[str, ...]:
    """Fail closed on a forged or internally inconsistent Step 2 report.

    Returns the sorted bound camera ids. ``step2_ready`` must equal "no
    blocking reasons, at least one binding and a bounded recomputed maximum
    exposure error".
    """
    _dbc(isinstance(rep, Step2ReadbackReport), "step2_report type", type(rep))
    binds = rep.verified_bindings
    ok = isinstance(binds, tuple) and all(
        isinstance(b, VerifiedCameraBinding) for b in binds
    )
    _dbc(ok, "verified_bindings must be a tuple of VerifiedCameraBinding")
    cams = tuple(sorted(b.camera_id for b in binds))
    _dbc(len(set(cams)) == len(cams), "duplicate camera in report", cams)
    reasons = rep.blocking_reasons
    ok = isinstance(reasons, tuple) and all(isinstance(r, str) for r in reasons)
    _dbc(ok, "blocking_reasons must be a tuple of str")
    _dbc(isinstance(rep.step2_ready, bool), "step2_ready must be bool")
    if not binds:
        _dbc(not rep.step2_ready, "step2_ready without bindings")
        return cams
    errs = [_f64(b.exposure_rel_err, "exposure_rel_err") for b in binds]
    max_err = _f64(rep.max_exposure_rel_err, "max_exposure_rel_err")
    _dbc(min(errs) >= 0.0, "negative exposure_rel_err", min(errs))
    _dbc(abs(max_err - max(errs)) <= 1e-12, "max_exposure_rel_err mismatch", max_err)
    expect = not reasons and max_err <= _MAX_REPORT_REL_ERR
    _dbc(rep.step2_ready is expect, "step2_ready inconsistent with report", reasons)
    return cams


def evaluate_step3_calibration_lock(
    step2_report: Step2ReadbackReport,
    calibration_probe: CalibrationProbeInput | None = None,
    *,
    max_reproj_rms_px: float = 1.0,
    max_calibration_age_s: float = 86400.0,
) -> Step3CalibrationVerdict:
    """Evaluate Step 3 calibration qualification and preview_only tier lock."""
    max_rms, max_age = (
        _f64(max_reproj_rms_px, "rms"),
        _f64(max_calibration_age_s, "age"),
    )
    _dbc(0.0 < max_rms <= 1.5 and 0.0 < max_age <= 604800.0, "step3 bounds")
    bound = _check_report(step2_report)
    p, V = calibration_probe, Step3CalibrationVerdict
    t: Literal["calibrated_multiview"] = "calibrated_multiview"
    if not step2_report.step2_ready:
        return V("blocked_step2", False, True, "unqualified", False, "step2_blocked")
    c = (
        (len(bound) == 1, "single_camera_monocular"),
        (p is None, "calibration_missing"),
        (
            p is not None and p.calibrated_camera_ids != bound,
            "calibration_camera_mismatch",
        ),
        (p is not None and p.reproj_rms_px > max_rms, "reproj_rms_exceeded"),
        (p is not None and p.calibration_age_s > max_age, "calibration_stale"),
    )
    r = next((tag for cond, tag in c if cond), None)
    if r is not None:
        return V("preview_only", True, True, "preview_only", False, r)
    _dbc(len(bound) >= 2, "POST-02", pre=False)
    return V("calibrated_ready", True, False, t, True, f"{t}_ready")


def _dig(r: Steps23SetupReceiptV1) -> str:
    d = asdict(r)
    d.pop("receipt_sha256", None)
    return hashlib.sha256(_canon(d)).hexdigest()


def verify_steps23_receipt_digest(receipt: Steps23SetupReceiptV1) -> bool:
    """Verify canonical SHA-256 digest of a Step 2/3 setup receipt."""
    return hmac.compare_digest(_dig(receipt), receipt.receipt_sha256)


def seal_steps23_setup_receipt(
    session_dir: Path,
    session_id: str,
    step2_report: Step2ReadbackReport,
    step3_verdict: Step3CalibrationVerdict,
    *,
    extrinsics_sha256: str | None = None,
    calibration_probe: CalibrationProbeInput | None = None,
) -> Steps23SetupReceiptV1:
    """Atomically seal simple_steps23_receipt.json for Step 4 handoff.

    Preconditions: ``step2_report`` is internally consistent; ``step3_verdict``
    carries the canonical flags for its verdict and agrees with the report; a
    ``calibrated_ready`` verdict needs ``calibration_probe`` covering exactly
    the bound cameras and ``extrinsics_sha256`` equal to the probe's digest.
    """
    _tok(session_id, "session_id")
    path = Path(session_dir)
    _dbc(".." not in path.parts, "path traversal", str(session_dir))
    v = step3_verdict
    _dbc(isinstance(v, Step3CalibrationVerdict), "step3_verdict type", type(v))
    _dbc(v.can_advance_to_record, "blocked", v.verdict, StepAdvanceBlockedError)
    flags = (v.can_advance_to_record, v.preview_only, v.claim_tier)
    canon = _VERDICT_FLAGS.get(v.verdict)
    _dbc(canon == (*flags, v.metric_3d_eligible), "verdict flags", v.verdict)
    cams = _check_report(step2_report)
    _dbc(step2_report.step2_ready, "verdict advances a blocked Step 2 report")
    ext = _sha(extrinsics_sha256, "extrinsics") if extrinsics_sha256 else None
    if v.verdict == "calibrated_ready":
        p = calibration_probe
        if not isinstance(p, CalibrationProbeInput):
            raise _E("pre", "calibrated seal needs calibration_probe", type(p))
        _dbc(len(cams) >= 2 and p.calibrated_camera_ids == cams, "probe cameras")
        _dbc(ext is not None and ext == p.extrinsics_sha256, "extrinsics digest")
    binds = tuple(sorted(step2_report.verified_bindings, key=lambda b: b.camera_id))
    head = (SCHEMA_VERSION, session_id, binds, v.verdict, v.claim_tier)
    tail = (v.preview_only, v.metric_3d_eligible, v.reason_code, ext, "")
    draft = Steps23SetupReceiptV1(*head, *tail)
    receipt = replace(draft, receipt_sha256=_dig(draft))
    path.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".s23.", suffix=".tmp", dir=str(path))
    tp = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as h:
            h.write(_canon(asdict(receipt)))
            h.flush()
            os.fsync(h.fileno())
        os.replace(tp, path / "simple_steps23_receipt.json")
    except Exception:
        tp.unlink(missing_ok=True)
        raise
    _dbc(verify_steps23_receipt_digest(receipt), "POST-03", pre=False)
    return receipt
