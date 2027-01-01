"""WP-3 gated triangulation -> golfer IK bridge contracts (#16390)."""

from __future__ import annotations

import ast
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct import wp3_golfer_ik_adapter as ik
from src.motion_capture.reconstruct.acquisition_receipt import (
    AcquisitionReceipt,
    RigRegistration,
    RigRegistry,
)
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov
from src.motion_capture.reconstruct.gated_triangulation import (
    GatedTriangulation,
    LandmarkGate,
    triangulate_gated_multiview,
)
from src.motion_capture.reconstruct.multiview_capture import (
    CameraStream,
    MultiViewCapture,
    validate_multiview_capture,
)
from src.motion_capture.reconstruct.triangulation_confidence_gate import TIER_DEGRADED
from src.motion_capture.reconstruct.wp3_gated_golfer_ik import (
    Wp3GatedGolferIkResult,
    gated_triangulation_to_ik_batch,
    run_wp3_gated_golfer_ik,
)

pytestmark = pytest.mark.unit
FPS, FRAMES = 200.0, 4
CAMS = ("cam0", "cam1", "cam2", "cam3")
RIG_ID, SESS = "rig-lab-upright", "2026-12-24-session-a"
TAG, FRAME = "rtmpose_wholebody_coco_clean", "z_up_rh"
JOINTS = (
    "pelvis", "left_hip", "right_hip", "thorax", "left_wrist", "right_wrist", "club_hosel",
)  # fmt: skip
WIDE = ((4.0, 0.0, 1.2), (0.0, 4.0, 1.2), (-3.0, 2.5, 2.5), (0.0, -4.0, 1.5))
TRUTH = np.array(
    [[0, 0, 0.95], [0, 0.12, 0.93], [0, -0.12, 0.93], [0, 0, 1.4],
     [0.35, 0.2, 1.1], [0.35, -0.18, 1.05], [0.65, 0.35, 0.1]], dtype=np.float64
)  # fmt: skip
TOTALS = np.array(
    [[0.1, -0.05, 0.2], [0.12, -0.04, 0.24], [0.14, -0.03, 0.28], [0.15, -0.02, 0.3]]
)


def _rig(
    spots: tuple[tuple[float, float, float], ...] = WIDE, truth: np.ndarray = TRUTH
) -> tuple[MultiViewCapture, list[PinholeCamera], np.ndarray, np.ndarray]:
    k = intrinsics_from_fov(1920, 1200, 70.0)
    z = np.array([0.0, 0.0, 1.0])
    cams = [
        PinholeCamera(c, k, look_at(np.array(p), z, z), np.array(p), (1920, 1200))
        for c, p in zip(CAMS, spots, strict=True)
    ]
    cap = validate_multiview_capture(
        tuple(CameraStream(c, FPS, "global", np.arange(FRAMES) / FPS) for c in CAMS)
    )
    px = np.repeat(np.stack([c.project(truth)[0] for c in cams])[None], FRAMES, axis=0)
    return cap, cams, px, np.full(px.shape[:3], 0.9)


def _rcpt(
    cap: MultiViewCapture, px: np.ndarray, conf: np.ndarray, off: float = 60.0
) -> AcquisitionReceipt:
    return AcquisitionReceipt.for_capture(
        rig_id=RIG_ID,
        session_id=SESS,
        capture=cap,
        assignments=tuple((s.camera_id, f"v{i}") for i, s in enumerate(cap.streams)),
        expires_at_s=cap.start_s + (cap.frames - 1) / cap.fps + off,
        pixels=px,
        confidence=conf,
    )


def _take(
    spots: tuple[tuple[float, float, float], ...] = WIDE,
    joints: tuple[str, ...] = JOINTS,
    core: tuple[str, ...] = JOINTS[:4],
    truth: np.ndarray = TRUTH,
    fallback: bool = False,
    mutate: Any = None,
) -> tuple[GatedTriangulation, RigRegistry]:
    cap, cams, px, conf = _rig(spots, truth)
    if mutate is not None:
        mutate(px, conf)
    reg = RigRegistry((RigRegistration(RIG_ID, CAMS),))
    gate = LandmarkGate(
        joints, core, ("club_hosel",), TAG, FRAME, _rcpt(cap, px, conf), reg, fallback
    )
    return triangulate_gated_multiview(cap, cams, px, conf, gate), reg


def _solver(
    payload: ik.Wp3GolferIkPayload,
    drift: float = 0.0,
    flip: bool = False,
    rmse: float = 0.006,
    peak: float = 0.012,
    seen: list[ik.Wp3GolferIkPayload] | None = None,
) -> ik.GolferIkRawSolution:
    if seen is not None:
        seen.append(payload)
    n = payload.timestamps_s.shape[0]
    trunk = ik.coupled_trunk_coordinates(TOTALS[:n]).copy()
    trunk[1, 0] += drift
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    if flip:
        quat[2] = -quat[2]
    return ik.GolferIkRawSolution(quat, trunk, rmse, peak)


def _b(g: GatedTriangulation, reg: RigRegistry, cal: Any = True) -> Any:
    return gated_triangulation_to_ik_batch(g, registry=reg, calibration_verified=cal)


def _r(g: GatedTriangulation, reg: RigRegistry, fn: Any) -> Wp3GatedGolferIkResult:
    return run_wp3_gated_golfer_ik(
        g, registry=reg, calibration_verified=True, ik_solver=fn
    )


def test_clean_take_and_quarantined_distal_joint() -> None:
    g, reg = _take()
    before = g.joints.positions_m.copy(), g.joints.times_s.copy()
    seen: list[ik.Wp3GolferIkPayload] = []
    batch = _b(g, reg)
    assert (batch.tier, batch.provenance_badge, batch.source_model_id) == (
        ik.WP3_TIER,
        "derived",
        TAG,
    )
    assert batch.markers_3d_m.flags.writeable is False
    res = _r(g, reg, lambda p: _solver(p, seen=seen))
    assert isinstance(res, Wp3GatedGolferIkResult) and len(seen) == 1
    assert res.provenance_badge == "derived" == res.ik_result.provenance_badge
    assert len(res.receipt_sha256) == 64
    assert res.receipt_sha256 != res.ik_result.receipt_sha256
    assert _r(g, reg, _solver).receipt_sha256 == res.receipt_sha256
    assert (
        _r(g, reg, lambda p: _solver(p, rmse=0.009)).receipt_sha256
        != res.receipt_sha256
    )
    np.testing.assert_array_equal(g.joints.positions_m, before[0])
    np.testing.assert_array_equal(g.joints.times_s, before[1])
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="badge"):
        replace(res, provenance_badge="model_scenario")

    near = ((4.0, 0.0, 1.2), (4.0, 0.3, 1.2), (-3.0, 2.5, 2.5), (0.0, -4.0, 1.5))

    def hide_wide(px: np.ndarray, conf: np.ndarray) -> None:
        px[:, 2:, 4], conf[:, 2:, 4] = np.nan, np.nan

    qt, qreg = _take(spots=near, mutate=hide_wide)
    qseen: list[ik.Wp3GolferIkPayload] = []
    _r(qt, qreg, lambda p: _solver(p, seen=qseen))
    assert np.isnan(qseen[0].markers_3d_m[:, 4]).all()
    assert not qseen[0].observed_mask[:, 4].any()


def test_degraded_take_and_forged_reports_fail_closed() -> None:
    def drop_wrists(px: np.ndarray, conf: np.ndarray) -> None:
        conf[1, :, 4:6] = 0.1

    deg, reg = _take(fallback=True, mutate=drop_wrists)
    called = False

    def spy(p: ik.Wp3GolferIkPayload) -> ik.GolferIkRawSolution:
        nonlocal called
        called = True
        return _solver(p)

    with pytest.raises(
        ik.Wp3ProvenanceEscalationError, match="degraded|model_scenario"
    ):
        _r(deg, reg, spy)
    assert called is False
    forged = replace(deg, joints=replace(deg.joints, publication_eligible=True))
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="authoritative"):
        _b(forged, reg)

    c, reg2 = _take()
    with pytest.raises(ik.Wp3AdapterContractError, match="reports"):
        _b(replace(c, reports=c.reports[:-1]), reg2)
    for bad in (
        replace(c.reports[0], tier_outcome=TIER_DEGRADED),
        replace(c.reports[0], publication_eligible=1),  # type: ignore[arg-type]
    ):
        with pytest.raises(ik.Wp3ProvenanceEscalationError, match="authoritative"):
            _b(replace(c, reports=(bad, *c.reports[1:])), reg2)
    mask = c.reports[0].triangulable_mask.copy()
    mask[4] = False
    rep = replace(c.reports[0], triangulable_mask=mask)
    with pytest.raises(ik.Wp3AdapterContractError, match="quarantined"):
        _b(replace(c, reports=(rep, *c.reports[1:])), reg2)


def test_calibration_acquisition_and_metadata_fail_closed() -> None:
    g, reg = _take()
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="calibration"):
        _b(g, reg, False)
    with pytest.raises(ik.Wp3AdapterContractError, match="bool"):
        _b(g, reg, 1)
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="rig_unregistered"):
        _b(g, RigRegistry((RigRegistration("rig-other", CAMS),)))
    bad_det = replace(g, joints=replace(g.joints, detections_sha256="f" * 64))
    with pytest.raises(
        ik.Wp3ProvenanceEscalationError, match="receipt_detections_mismatch"
    ):
        _b(bad_det, reg)
    bad_dig = replace(g, acquisition=replace(g.acquisition, digest="e" * 64))
    with pytest.raises(
        ik.Wp3ProvenanceEscalationError, match="receipt_digest_mismatch"
    ):
        _b(bad_dig, reg)
    cap, _, px, conf = _rig()
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="receipt_expired"):
        _b(replace(g, acquisition=_rcpt(cap, px, conf, -1.0)), reg)
    for tag, msg in (
        ("", "detector_tag"),
        ("h-36-m_v1", "restricted"),
        ("smpl-x", "restricted"),
    ):
        with pytest.raises(ik.Wp3ProvenanceEscalationError, match=msg):
            _b(replace(g, detector_tag=tag), reg)
    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="z_up_rh"):
        _b(replace(g, coordinate_frame="y_up"), reg)


def test_anchors_solver_subclasses_and_python_o() -> None:
    sub, rsub = _take(
        joints=("pelvis", "left_hip", "thorax", "left_wrist", "club_hosel"),
        core=("pelvis", "left_hip", "thorax"),
        truth=TRUTH[[0, 1, 3, 4, 6]],
    )
    with pytest.raises(ik.Wp3AdapterContractError, match="anchor"):
        _b(sub, rsub)
    g, reg = _take()
    with pytest.raises(ik.CoupledTrunkDofViolationError):
        _r(g, reg, lambda p: _solver(p, drift=0.05))
    with pytest.raises(ik.Wp3AdapterContractError, match="hemisphere"):
        _r(g, reg, lambda p: _solver(p, flip=True))
    with pytest.raises(ik.Wp3IkResidualError):
        _r(g, reg, lambda p: _solver(p, rmse=0.025, peak=0.03))
    with pytest.raises(ik.Wp3AdapterContractError, match="callable"):
        _r(g, reg, "bad")

    class FReceipt(AcquisitionReceipt):
        def verify(self, capture: Any, r: Any, d: str) -> None:
            return None

    class FGated(GatedTriangulation):
        pass

    class FReg(RigRegistry):
        pass

    with pytest.raises(ik.Wp3ProvenanceEscalationError, match="AcquisitionReceipt"):
        _b(replace(g, acquisition=FReceipt(**asdict(g.acquisition))), reg)
    fg = FGated(g.joints, g.reports, g.acquisition, g.detector_tag, g.coordinate_frame)
    with pytest.raises(ik.Wp3AdapterContractError, match="GatedTriangulation"):
        _b(fg, reg)
    with pytest.raises(ik.Wp3AdapterContractError, match="RigRegistry"):
        _b(g, FReg(reg.rigs))

    src = (
        Path(__file__).resolve().parents[3]
        / "src/motion_capture/reconstruct/wp3_gated_golfer_ik.py"
    )
    assert not [
        n
        for n in ast.walk(ast.parse(src.read_text("utf-8")))
        if isinstance(n, ast.Assert)
    ]
