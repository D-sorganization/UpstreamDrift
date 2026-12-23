"""WP-3 publication is bound to an acquisition receipt and clean capture ids (#17058).

``publication_eligible`` must not rest on a self-declared ``origin`` string and a
``detector_tag`` screen alone. A capture reaches the ADR-0001 publication
projection only when it carries an acquisition receipt whose digest the gate
recomputes from the capture's own stream metadata, whose rig is declared in the
caller's rig registry, and whose camera identifiers name no restricted
benchmark source. Every refusal is an explicit contract error, so ``python -O``
keeps it.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct.acquisition_receipt import (
    AcquisitionReceipt,
    AcquisitionReceiptError,
    RestrictedCaptureIdentifierError,
    RigRegistration,
    RigRegistry,
    streams_digest,
)
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov
from src.motion_capture.reconstruct.multiview_capture import (
    CameraStream,
    MultiViewCapture,
    validate_multiview_capture,
)
from src.motion_capture.reconstruct.multiview_triangulation import (
    DerivedJoints,
    triangulate_multiview,
)
from src.motion_capture.reconstruct.publication_projection import (
    PUBLICATION_SCHEMA_ID,
    LicenseComponent,
    PublicationContractError,
    ReleaseGates,
    RunIdentity,
    build_publication_projection,
)

pytestmark = pytest.mark.unit

FPS = 200.0
FRAMES = 5
START_S = 0.5
JOINTS = ("wrist_r", "club_hosel")
CAM_IDS = ("cam0", "cam1", "cam2", "cam3")
RIG_ID = "rig-lab-upright"
SESSION_ID = "2026-12-21-session-a"
REVISION = "0" * 40
MANIFEST_SHA = "a" * 64
RUN_ID = "b" * 64
SPOTS = (
    np.array([0.0, 1.2, 4.0]),
    np.array([-4.0, 1.2, 0.0]),
    np.array([2.5, 3.0, 3.0]),
    np.array([0.0, 1.5, -4.0]),
)


def _capture(cam_ids: tuple[str, ...] = CAM_IDS) -> MultiViewCapture:
    return validate_multiview_capture(
        tuple(
            CameraStream(cid, FPS, "global", START_S + np.arange(FRAMES) / FPS)
            for cid in cam_ids
        )
    )


def _cameras(cam_ids: tuple[str, ...] = CAM_IDS) -> list[PinholeCamera]:
    k = intrinsics_from_fov(1920, 1200, 70.0)
    target = np.array([0.0, 1.0, 0.0])
    return [
        PinholeCamera(cid, k, look_at(p, target), p, (1920, 1200))
        for cid, p in zip(cam_ids, SPOTS, strict=True)
    ]


def _pixels(cam_ids: tuple[str, ...] = CAM_IDS, shift_m: float = 0.0) -> np.ndarray:
    cams = _cameras(cam_ids)
    base = np.array([[0.25, 0.9, -0.1], [0.5, 0.8, 0.2]]) + shift_m
    truth = base[None, :, :] + np.arange(FRAMES)[:, None, None] * np.array(
        [[[0.01, 0.0, 0.02], [-0.02, 0.01, 0.0]]]
    )
    pixels = np.full((FRAMES, len(cams), len(JOINTS), 2), np.nan)
    for f in range(FRAMES):
        for j in range(len(JOINTS)):
            for c, cam in enumerate(cams):
                pixels[f, c, j] = cam.project(truth[f, j][None, :])[0][0]
    return pixels


def _joints(cam_ids: tuple[str, ...] = CAM_IDS, shift_m: float = 0.0) -> DerivedJoints:
    return triangulate_multiview(
        _capture(cam_ids),
        _cameras(cam_ids),
        _pixels(cam_ids, shift_m),
        joint_names=JOINTS,
    )


def _assignments(cam_ids: tuple[str, ...] = CAM_IDS) -> tuple[tuple[str, str], ...]:
    return tuple((cid, f"view_{i}") for i, cid in enumerate(cam_ids))


def _stamps(count: int = len(CAM_IDS)) -> tuple[float, ...]:
    return (START_S,) * count


def _receipt(
    capture: MultiViewCapture | None = None,
    cam_ids: tuple[str, ...] = CAM_IDS,
) -> AcquisitionReceipt:
    capture = capture if capture is not None else _capture(cam_ids)
    return AcquisitionReceipt.for_capture(
        rig_id=RIG_ID,
        session_id=SESSION_ID,
        capture=capture,
        assignments=_assignments(cam_ids),
        expires_at_s=capture.start_s + (capture.frames - 1) / capture.fps + 60.0,
        pixels=_pixels(cam_ids),
    )


def _registry(rig_id: str = RIG_ID, cam_ids: tuple[str, ...] = CAM_IDS) -> RigRegistry:
    return RigRegistry((RigRegistration(rig_id, cam_ids),))


def _gates() -> ReleaseGates:
    return ReleaseGates(
        privacy_approved=True,
        security_approved=True,
        malware_scan_passed=True,
        consent="public_release_approved",
        origin="live_lab",
        protocol_version="wp3-rgbc-1",
        qualification_passed=True,
        qualification_evidence="wp3-rgbc-1 protocol run 2026-12-14",
    )


def _publish(
    joints: DerivedJoints,
    receipt: AcquisitionReceipt | None,
    registry: RigRegistry | None,
) -> dict[str, object]:
    return build_publication_projection(
        joints,
        _gates(),
        source_revision=REVISION,
        release_manifest_sha256=MANIFEST_SHA,
        components=(LicenseComponent("UpstreamDrift", "MIT", "embedded"),),
        run_identity=RunIdentity("golf", "c" * 40, RUN_ID, "d" * 40),
        acquisition_receipt=receipt,
        rig_registry=registry,
    )


def test_publication_is_refused_when_the_acquisition_receipt_is_absent() -> None:
    """A self-declared origin is no longer sufficient: no receipt, no manifest."""
    with pytest.raises(PublicationContractError, match="acquisition receipt"):
        _publish(_joints(), None, _registry())


def test_publication_refused_without_a_declared_rig_registry() -> None:
    """A receipt cannot verify itself: the declared registry is required too."""
    with pytest.raises(PublicationContractError, match="acquisition receipt"):
        _publish(_joints(), _receipt(), None)


@pytest.mark.parametrize(
    "camera_id",
    ["h36m-subject1-cam0", "H36M_cam1", "h-36-m-cam2", "Human3.6M/cam3"],
)
def test_publication_refused_when_a_camera_id_names_a_benchmark(
    camera_id: str,
) -> None:
    """A clean detector tag does not launder a contaminated camera identifier."""
    cam_ids = (camera_id, *CAM_IDS[1:])
    with pytest.raises(PublicationContractError, match="restricted"):
        _publish(_joints(cam_ids), _receipt(cam_ids=cam_ids), _registry())


def test_a_stream_identifier_naming_a_benchmark_is_refused() -> None:
    """The screen reaches the receipt's per-stream assignment names too."""
    receipt = dataclasses.replace(
        _receipt(),
        assignments=(("cam0", "amass_view_0"), *_assignments()[1:]),
    )
    with pytest.raises(PublicationContractError, match="restricted"):
        _publish(_joints(), receipt, _registry())


def test_forged_receipt_with_a_digest_mismatch_is_refused() -> None:
    """Right shape, wrong digest: the gate recomputes it from the capture."""
    forged = dataclasses.replace(_receipt(), digest="0" * 64)
    with pytest.raises(PublicationContractError, match="digest"):
        _publish(_joints(), forged, _registry())


def test_receipt_naming_a_stream_absent_from_the_capture_is_refused() -> None:
    """A receipt cannot claim a stream the capture never recorded."""
    forged = dataclasses.replace(
        _receipt(),
        assignments=(*_assignments(), ("cam9", "view_9")),
        captured_at_s=(*_stamps(), START_S),
    )
    with pytest.raises(PublicationContractError, match="absent from the capture"):
        _publish(_joints(), forged, _registry())


def test_receipt_missing_a_capture_stream_is_refused() -> None:
    """Every capture stream must be assigned by the receipt."""
    partial = dataclasses.replace(
        _receipt(),
        assignments=_assignments()[:-1],
        captured_at_s=_stamps(len(CAM_IDS) - 1),
    )
    with pytest.raises(PublicationContractError, match="acquisition receipt"):
        _publish(_joints(), partial, _registry())


def test_receipt_from_an_unregistered_rig_is_refused() -> None:
    """A well-shaped receipt for a rig the registry never heard of is forged."""
    with pytest.raises(PublicationContractError, match="rig"):
        _publish(_joints(), _receipt(), _registry(rig_id="rig-elsewhere"))


def test_receipt_that_does_not_cover_the_capture_window_is_expired() -> None:
    """Expiry is measured on the capture clock, so the refusal is deterministic."""
    capture = _capture()
    expired = dataclasses.replace(
        _receipt(capture), expires_at_s=float(capture.start_s)
    )
    with pytest.raises(PublicationContractError, match="expired"):
        _publish(_joints(), expired, _registry())


def test_receipt_capture_timestamps_must_match_the_capture() -> None:
    """Receipt timestamps are the capture's own first-frame instants."""
    forged = dataclasses.replace(
        _receipt(), captured_at_s=tuple(t + 0.25 for t in _stamps())
    )
    with pytest.raises(PublicationContractError, match="timestamp"):
        _publish(_joints(), forged, _registry())


def test_receipt_replayed_onto_another_take_is_refused() -> None:
    """Same rig and capture clock, different data: the receipt does not transfer."""
    with pytest.raises(PublicationContractError, match="receipt_detections_mismatch"):
        _publish(_joints(shift_m=0.05), _receipt(), _registry())


@pytest.mark.parametrize(
    "overrides",
    [
        {"session_id": "never-happened"},
        {"assignments": tuple((cid, "zzz") for cid in CAM_IDS)},
        {"expires_at_s": 1e30},
        {"rig_id": "made-up"},
    ],
)
def test_receipt_edited_after_issue_is_refused(overrides: dict[str, object]) -> None:
    """The digest seals the receipt's own fields, not only the stream metadata."""
    edited = dataclasses.replace(_receipt(), **overrides)
    with pytest.raises(PublicationContractError, match="receipt_digest_mismatch"):
        _publish(_joints(), edited, _registry(rig_id=edited.rig_id))


def test_rig_declaring_a_different_camera_set_is_refused() -> None:
    """A registered rig must own exactly the capture's cameras."""
    registry = _registry(cam_ids=(*CAM_IDS[:-1], "cam9"))
    with pytest.raises(PublicationContractError, match="capture_rig_mismatch"):
        _publish(_joints(), _receipt(), registry)


def test_receipt_subclass_cannot_bypass_verification() -> None:
    """An overridden ``verify`` is not an acquisition receipt."""

    class _Lenient(AcquisitionReceipt):
        def verify(self, *args: object) -> None:
            return None

    lenient = _Lenient(**dataclasses.asdict(_receipt()))
    with pytest.raises(PublicationContractError, match="receipt_missing"):
        _publish(_joints(), lenient, _registry())


def test_genuine_receipt_keeps_the_publication_path_and_manifest_shape() -> None:
    """Positive control: a bound receipt changes nothing about the artifact."""
    manifest = _publish(_joints(), _receipt(), _registry())
    assert manifest["schema"] == PUBLICATION_SCHEMA_ID
    assert set(manifest) == {
        "schema",
        "source",
        "license",
        "privacy",
        "security",
        "qualification",
        "claims",
        "artifacts",
    }
    assert manifest["qualification"]["origin"] == "live_lab"
    (artifact,) = manifest["artifacts"]
    assert artifact["classification"] == "sanitized_derived"
    assert manifest["claims"][0]["evidence_class"] == "derived"


def test_receipt_digest_is_recomputed_from_the_capture_stream_metadata() -> None:
    """The digest covers camera ids, rate, shutter and frame timestamps."""
    capture = _capture()
    digest = streams_digest(capture.streams)
    assert streams_digest(tuple(reversed(capture.streams))) != digest
    shifted = tuple(
        dataclasses.replace(s, frame_times_s=s.frame_times_s + 0.001)
        for s in capture.streams
    )
    assert streams_digest(shifted) != digest


def test_receipt_shape_is_validated_at_construction() -> None:
    """Malformed receipts fail closed before any capture is consulted."""
    base = {
        "rig_id": RIG_ID,
        "session_id": SESSION_ID,
        "assignments": _assignments(),
        "captured_at_s": _stamps(),
        "expires_at_s": 1.0,
        "detections_sha256": "f" * 64,
        "digest": "e" * 64,
    }
    for overrides in (
        {"rig_id": " "},
        {"session_id": ""},
        {"assignments": ()},
        {"assignments": (("cam0", "view_0"), ("cam0", "view_1"))},
        {"captured_at_s": _stamps(2)},
        {"expires_at_s": float("nan")},
        {"digest": "e" * 63},
        {"detections_sha256": "f" * 63},
    ):
        fields = {**base, **overrides}
        with pytest.raises(AcquisitionReceiptError):
            AcquisitionReceipt(**fields)


def test_registry_refuses_duplicate_rigs_and_unknown_rigs() -> None:
    """The registry is a declaration, not a lookup that invents entries."""
    with pytest.raises(AcquisitionReceiptError):
        RigRegistry(
            (RigRegistration(RIG_ID, CAM_IDS), RigRegistration(RIG_ID, CAM_IDS))
        )
    with pytest.raises(AcquisitionReceiptError, match="rig"):
        _registry().for_rig("rig-elsewhere")


@pytest.mark.parametrize("field", ("rig_id", "session_id"))
@pytest.mark.parametrize(
    "value", ("h36m-rig-session", "H36M_session", "human3.6m-session")
)
def test_receipt_rig_and_session_ids_naming_a_benchmark_are_refused(
    field: str, value: str
) -> None:
    """rig_id and session_id are screened, not only checked non-empty (#17122)."""
    receipt = dataclasses.replace(_receipt(), **{field: value})
    with pytest.raises(PublicationContractError, match="restricted"):
        _publish(_joints(), receipt, _registry())


def test_registered_rig_id_naming_a_benchmark_is_refused() -> None:
    """A rig whose own id names a restricted source cannot be declared (#17122)."""
    with pytest.raises(RestrictedCaptureIdentifierError, match="restricted"):
        RigRegistration("amass-rig", CAM_IDS)


def test_restricted_identifier_screening_normalises_case_and_punctuation() -> None:
    """Every spelling of a restricted dataset is refused, clean ids pass."""
    from src.motion_capture.reconstruct.acquisition_receipt import (
        screen_identifiers,
    )

    for value in ("h36m", "H36M", "h-36-m", "human3.6m", "Human36M"):
        with pytest.raises(RestrictedCaptureIdentifierError, match="restricted"):
            screen_identifiers("camera_id", (value,))
    screen_identifiers("camera_id", CAM_IDS)
