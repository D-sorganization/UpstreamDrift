"""The WP-3 confidence gate runs ahead of triangulation and publication (#16390)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct.acquisition_receipt import (
    AcquisitionBindingError,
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
from src.motion_capture.reconstruct.publication_projection import (
    LicenseComponent,
    PublicationContractError,
    ReleaseGates,
    RunIdentity,
    build_publication_projection,
)
from src.motion_capture.reconstruct.triangulation_confidence_gate import (
    MissingnessContractError,
    NonFiniteOrBoolInputError,
    RestrictedProvenanceError,
    TriangulationCoreCollapseError,
    TriangulationCoverageCollapseError,
)

pytestmark = pytest.mark.unit

FPS = 200.0
FRAMES = 3
CAM_IDS = ("cam0", "cam1", "cam2", "cam3")
GATE = LandmarkGate(
    joint_names=("pelvis", "thorax", "wrist_l", "wrist_r", "club_hosel"),
    core_joints=("pelvis", "thorax"),
    club_joints=("club_hosel",),
    detector_tag="rtmpose_wholebody_coco_clean",
    coordinate_frame="z_up_rh",
)
TRUTH = np.array(
    [[0.0, 0.0, 1.0], [0.0, 0.1, 1.4], [0.3, 0.2, 0.9], [0.4, 0.2, 0.8], [0.6, 0.4, 0]]
)
WIDE = ((4.0, 0.0, 1.2), (0.0, 4.0, 1.2), (-3.0, 2.5, 2.5), (0.0, -4.0, 1.5))
RIG_ID = "rig-lab-upright"


def _receipt(capture: MultiViewCapture) -> AcquisitionReceipt:
    return AcquisitionReceipt.for_capture(
        rig_id=RIG_ID,
        session_id="2026-12-21-session-a",
        capture=capture,
        assignments=tuple(
            (stream.camera_id, f"view_{index}")
            for index, stream in enumerate(capture.streams)
        ),
        expires_at_s=capture.start_s + (capture.frames - 1) / capture.fps + 60.0,
    )


def _registry(capture: MultiViewCapture) -> RigRegistry:
    return RigRegistry(
        (RigRegistration(RIG_ID, tuple(s.camera_id for s in capture.streams)),)
    )


def _rig(
    spots: tuple[tuple[float, float, float], ...] = WIDE,
    cam_ids: tuple[str, ...] = CAM_IDS,
) -> tuple[MultiViewCapture, list[PinholeCamera], np.ndarray, np.ndarray]:
    k = intrinsics_from_fov(1920, 1200, 70.0)
    target, up = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])
    cams = [
        PinholeCamera(
            cid, k, look_at(np.array(p), target, up), np.array(p), (1920, 1200)
        )
        for cid, p in zip(cam_ids, spots, strict=True)
    ]
    capture = validate_multiview_capture(
        tuple(
            CameraStream(cid, FPS, "global", np.arange(FRAMES) / FPS) for cid in cam_ids
        )
    )
    view = np.stack([cam.project(TRUTH)[0] for cam in cams])
    pixels = np.repeat(view[None], FRAMES, axis=0)
    return capture, cams, pixels, np.full(pixels.shape[:3], 0.9)


def _degraded() -> GatedTriangulation:
    capture, cams, px, conf = _rig()
    conf[1, :, 2:4] = 0.1  # both wrists lost in frame 1: body coverage 0.5
    gate = dataclasses.replace(GATE, allow_monocular_fallback=True)
    return triangulate_gated_multiview(
        capture,
        cams,
        px,
        conf,
        gate,
        acquisition=_receipt(capture),
        registry=_registry(capture),
    )


def _publish(result: GatedTriangulation) -> dict[str, object]:
    return build_publication_projection(
        result.joints,
        ReleaseGates(
            privacy_approved=True,
            security_approved=True,
            malware_scan_passed=True,
            consent="public_release_approved",
            origin="live_lab",
            protocol_version="wp3-rgbc-1",
            qualification_passed=True,
            qualification_evidence="test protocol run",
        ),
        source_revision="0" * 40,
        release_manifest_sha256="a" * 64,
        components=(LicenseComponent("UpstreamDrift", "MIT", "embedded"),),
        run_identity=RunIdentity("golf", "c" * 40, "b" * 64, "d" * 40),
        acquisition_receipt=result.acquisition,
        rig_registry=_registry(result.joints.capture),
    )


def test_clean_take_is_recovered_and_publishable() -> None:
    capture, cams, px, conf = _rig()
    before = px.copy(), conf.copy()
    result = triangulate_gated_multiview(
        capture,
        cams,
        px,
        conf,
        GATE,
        acquisition=_receipt(capture),
        registry=_registry(capture),
    )
    assert np.allclose(result.joints.positions_m, TRUTH, atol=1e-6)
    assert len(result.reports) == FRAMES
    assert result.provenance_badge == "derived"
    assert result.joints.publication_eligible is True
    assert _publish(result)["claims"]
    assert np.array_equal(px, before[0]) and np.array_equal(conf, before[1])


def test_low_confidence_view_never_reaches_the_solver() -> None:
    capture, cams, px, conf = _rig()
    px[0, 2, 2] += 3.0  # inside the 8 px reprojection gate, so DLT would average it
    conf[0, 2, 2] = 0.2  # below the 0.30 distal threshold
    result = triangulate_gated_multiview(
        capture,
        cams,
        px,
        conf,
        GATE,
        acquisition=_receipt(capture),
        registry=_registry(capture),
    )
    assert result.joints.contributing_views[0, 2] == 3
    assert np.allclose(result.joints.positions_m[0, 2], TRUTH[2], atol=1e-6)


def test_narrow_baseline_distal_joint_is_quarantined() -> None:
    near = ((4.0, 0.0, 1.2), (4.0, 0.3, 1.2), (-3.0, 2.5, 2.5), (0.0, -4.0, 1.5))
    capture, cams, px, conf = _rig(near)
    px[:, 2:, 2] = np.nan  # only the two adjacent cameras see the left wrist
    conf[:, 2:, 2] = np.nan
    result = triangulate_gated_multiview(
        capture,
        cams,
        px,
        conf,
        GATE,
        acquisition=_receipt(capture),
        registry=_registry(capture),
    )
    assert np.isnan(result.joints.positions_m[:, 2]).all()
    assert result.joints.ok_mask[:, [0, 1, 3, 4]].all()


def test_degraded_take_is_never_published_as_derived() -> None:
    result = _degraded()
    assert result.provenance_badge == "model_scenario"
    assert result.joints.publication_eligible is False
    with pytest.raises(PublicationContractError, match="confidence gate"):
        _publish(result)
    with pytest.raises(ValueError, match="confidence gate"):
        result.joints.derived_kinematics_payload()


def test_collapse_names_the_frame_and_fails_closed() -> None:
    capture, cams, px, conf = _rig()
    low_core = conf.copy()
    low_core[2, :3, 0] = 0.2
    with pytest.raises(TriangulationCoreCollapseError, match="frame 2"):
        triangulate_gated_multiview(
            capture,
            cams,
            px,
            low_core,
            GATE,
            acquisition=_receipt(capture),
            registry=_registry(capture),
        )
    conf[1, :, 2:4] = 0.1
    with pytest.raises(TriangulationCoverageCollapseError, match="frame 1"):
        triangulate_gated_multiview(
            capture,
            cams,
            px,
            conf,
            GATE,
            acquisition=_receipt(capture),
            registry=_registry(capture),
        )


def test_solver_rejection_after_the_gate_still_fails_closed() -> None:
    noise = np.array([[40.0, 0.0], [-40.0, 10.0], [0.0, -35.0], [30.0, 30.0]])
    capture, cams, px, conf = _rig()
    core = px.copy()
    core[0, :, 0] += noise
    with pytest.raises(TriangulationCoreCollapseError, match="pelvis"):
        triangulate_gated_multiview(
            capture,
            cams,
            core,
            conf,
            GATE,
            acquisition=_receipt(capture),
            registry=_registry(capture),
            gate_px=200.0,
            max_rms_px=1.0,
        )
    px[0, :, 2:4] += noise[:, None]  # solved body coverage falls to 0.5
    result = triangulate_gated_multiview(
        capture,
        cams,
        px,
        conf,
        GATE,
        acquisition=_receipt(capture),
        registry=_registry(capture),
        gate_px=200.0,
        max_rms_px=1.0,
    )
    assert result.joints.publication_eligible is False
    assert result.provenance_badge == "model_scenario"


def test_input_contracts_fail_closed() -> None:
    capture, cams, px, conf = _rig()

    def run(pixels=px, confidence=conf, cameras=cams, **changes):
        gate = dataclasses.replace(GATE, **changes)
        return triangulate_gated_multiview(
            capture,
            cameras,
            pixels,
            confidence,
            gate,
            acquisition=_receipt(capture),
            registry=_registry(capture),
        )

    with pytest.raises(NonFiniteOrBoolInputError, match="coordinate_frame"):
        run(coordinate_frame="y_up")
    with pytest.raises(RestrictedProvenanceError):
        run(detector_tag="smplx_lifter")
    with pytest.raises(NonFiniteOrBoolInputError, match="pixels"):
        run(pixels=px[..., :1])
    with pytest.raises(NonFiniteOrBoolInputError, match="pixels"):
        run(pixels=px[:0], confidence=conf[:0])
    with pytest.raises(NonFiniteOrBoolInputError, match="confidence"):
        run(confidence=conf[:, :3])
    with pytest.raises(NonFiniteOrBoolInputError, match="confidence"):
        run(confidence=np.ones(conf.shape, dtype=np.bool_))
    half_missing = px.copy()
    half_missing[0, 0, 0, 0] = np.nan
    with pytest.raises(MissingnessContractError):
        run(pixels=half_missing)
    with pytest.raises(Exception, match="camera"):
        run(cameras=cams[:3])
    joints = run().joints
    with pytest.raises(ValueError, match="publication_eligible"):
        dataclasses.replace(joints, publication_eligible=1)


def test_gated_gate_refuses_a_take_without_an_acquisition_receipt() -> None:
    """No receipt, no publication-eligible joints: the gate refuses, never downgrades."""
    capture, cams, px, conf = _rig()
    with pytest.raises(AcquisitionBindingError, match="acquisition receipt"):
        triangulate_gated_multiview(
            capture,
            cams,
            px,
            conf,
            GATE,
            acquisition=None,
            registry=_registry(capture),
        )


def test_gated_gate_refuses_a_contaminated_capture_before_gating() -> None:
    """A camera id naming a benchmark source never reaches a derived badge."""
    contaminated = ("h36m-cam0", *CAM_IDS[1:])
    capture, cams, px, conf = _rig(cam_ids=contaminated)
    with pytest.raises(AcquisitionBindingError, match="restricted"):
        triangulate_gated_multiview(
            capture,
            cams,
            px,
            conf,
            GATE,
            acquisition=_receipt(capture),
            registry=_registry(capture),
        )
