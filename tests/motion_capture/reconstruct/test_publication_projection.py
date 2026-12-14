"""WP-3 publication projection wrapping (#16390): the ADR-0001 boundary is
fail-closed -- a v1 manifest is built only when the declared release gates
hold, and every link is revision-pinned."""

import hashlib
import json
import re

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov
from src.motion_capture.reconstruct.multiview_capture import (
    CameraStream,
    validate_multiview_capture,
)
from src.motion_capture.reconstruct.multiview_triangulation import (
    DERIVED_KINEMATICS_SCHEMA,
    triangulate_multiview,
)
from src.motion_capture.reconstruct.publication_projection import (
    PUBLICATION_SCHEMA_ID,
    SOURCE_REPOSITORY,
    LicenseComponent,
    PublicationContractError,
    ReleaseGates,
    build_publication_projection,
    derived_kinematics_artifact_bytes,
)

pytestmark = pytest.mark.unit

FPS = 200.0
FRAMES = 5
JOINTS = ("wrist_r", "club_hosel")
CAM_IDS = ("cam0", "cam1", "cam2", "cam3")
REVISION = "0123456789abcdef0123456789abcdef01234567"
MANIFEST_SHA = "a" * 64


def _joints(all_nan: bool = False):
    k = intrinsics_from_fov(1920, 1200, 70.0)
    target = np.array([0.0, 1.0, 0.0])
    spots = [
        np.array([0.0, 1.2, 4.0]),
        np.array([-4.0, 1.2, 0.0]),
        np.array([2.5, 3.0, 3.0]),
        np.array([0.0, 1.5, -4.0]),
    ]
    cams = [
        PinholeCamera(cid, k, look_at(p, target), p, (1920, 1200))
        for cid, p in zip(CAM_IDS, spots, strict=True)
    ]
    streams = tuple(
        CameraStream(cid, FPS, "global", np.arange(FRAMES) / FPS) for cid in CAM_IDS
    )
    capture = validate_multiview_capture(streams)
    base = np.array([[0.25, 0.9, -0.1], [0.5, 0.8, 0.2]])
    truth = base[None, :, :] + np.arange(FRAMES)[:, None, None] * np.array(
        [[[0.01, 0.0, 0.02], [-0.02, 0.01, 0.0]]]
    )
    pixels = np.full((FRAMES, len(cams), len(JOINTS), 2), np.nan)
    if not all_nan:
        for f in range(FRAMES):
            for j in range(len(JOINTS)):
                for c, cam in enumerate(cams):
                    pixels[f, c, j] = cam.project(truth[f, j][None, :])[0][0]
    return triangulate_multiview(capture, cams, pixels, joint_names=JOINTS)


def _gates(**overrides) -> ReleaseGates:
    fields = {
        "privacy_approved": True,
        "security_approved": True,
        "malware_scan_passed": True,
        "consent": "public_release_approved",
        "origin": "live_lab",
        "protocol_version": "wp3-rgbc-1",
    }
    fields.update(overrides)
    return ReleaseGates(**fields)


def _components() -> tuple[LicenseComponent, ...]:
    return (
        LicenseComponent("UpstreamDrift motion_capture", "MIT", "embedded"),
        LicenseComponent("OpenCap-core", "Apache-2.0", "linked"),
    )


def _manifest(**kwargs):
    kwargs.setdefault("source_revision", REVISION)
    kwargs.setdefault("release_manifest_sha256", MANIFEST_SHA)
    kwargs.setdefault("gates", _gates())
    kwargs.setdefault("components", _components())
    return build_publication_projection(_joints(), **kwargs)


def test_manifest_uses_the_affinedrift_publication_schema_and_upstreamdrift_source():
    manifest = _manifest()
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
    source = manifest["source"]
    assert source["repository"] == SOURCE_REPOSITORY == "D-sorganization/UpstreamDrift"
    assert source["revision"] == REVISION
    assert source["release_manifest_sha256"] == MANIFEST_SHA
    assert (
        source["source_url"]
        == f"https://github.com/{SOURCE_REPOSITORY}/tree/{REVISION}"
    )


def test_artifact_locks_the_canonical_derived_kinematics_bytes():
    joints = _joints()
    raw = derived_kinematics_artifact_bytes(joints)
    manifest = build_publication_projection(
        joints,
        _gates(),
        source_revision=REVISION,
        release_manifest_sha256=MANIFEST_SHA,
        components=_components(),
    )
    (artifact,) = manifest["artifacts"]
    assert artifact["sha256"] == hashlib.sha256(raw).hexdigest()
    assert artifact["bytes"] == len(raw)
    assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
    payload = json.loads(raw.decode("utf-8"))
    assert payload["schema"] == DERIVED_KINEMATICS_SCHEMA
    assert payload["authority"] == "derived"
    assert artifact["path"] == "artifacts/derived_kinematics.json"
    assert artifact["kind"] == "derived_kinematics"
    assert artifact["classification"] == "sanitized_derived"
    assert artifact["media_type"] == "application/json"
    assert artifact["source_license"] == "MIT"
    assert (
        artifact["source_url"]
        == f"https://github.com/{SOURCE_REPOSITORY}/blob/{REVISION}/artifacts/derived_kinematics.json"
    )


def test_derived_claim_references_the_pinned_artifact():
    manifest = _manifest()
    (claim,) = manifest["claims"]
    assert claim["evidence_class"] == "derived"
    assert claim["status"] == "qualified"
    assert claim["artifact_ids"] == [manifest["artifacts"][0]["id"]]
    assert manifest["qualification"]["authority_repository"] == SOURCE_REPOSITORY
    assert manifest["qualification"]["status"] == "qualified"


def test_projection_is_sanitized_pinned_and_deterministic() -> None:
    blob = json.dumps(_manifest())
    for cam_id in CAM_IDS:
        assert cam_id not in blob
    assert "/main" not in blob
    assert REVISION in blob
    assert _manifest() == _manifest()
    assert derived_kinematics_artifact_bytes(
        _joints()
    ) == derived_kinematics_artifact_bytes(_joints())


def test_gates_are_never_fabricated():
    manifest = _manifest()
    assert manifest["privacy"] == {
        "review": "approved",
        "consent": "public_release_approved",
        "retention": "sanitized_artifacts_only",
        "contains_raw_video": False,
        "contains_pii": False,
        "contains_secrets": False,
    }
    assert manifest["security"] == {"review": "approved", "malware_scan": "passed"}


@pytest.mark.parametrize(
    "closed_gate",
    ["privacy_approved", "security_approved", "malware_scan_passed"],
)
def test_closed_release_gate_refuses_publication(closed_gate: str) -> None:
    gates = _gates(**{closed_gate: False})
    with pytest.raises(PublicationContractError, match=closed_gate):
        _manifest(gates=gates)


def test_live_lab_without_public_release_consent_is_refused() -> None:
    with pytest.raises(PublicationContractError, match="consent"):
        _manifest(gates=_gates(consent="not_applicable"))


def test_synthetic_origin_cannot_back_a_derived_publication() -> None:
    with pytest.raises(PublicationContractError, match="synthetic"):
        _manifest(gates=_gates(origin="synthetic", consent="not_applicable"))


@pytest.mark.parametrize("bad_revision", ["main", "deadbeef", "A" * 40, REVISION[:-1]])
def test_source_revision_must_be_a_lowercase_full_sha(bad_revision: str) -> None:
    with pytest.raises(PublicationContractError, match="revision"):
        _manifest(source_revision=bad_revision)


@pytest.mark.parametrize("bad_digest", ["", "f" * 63, "F" * 64])
def test_release_manifest_sha256_must_be_pinned(bad_digest: str) -> None:
    with pytest.raises(PublicationContractError, match="release manifest"):
        _manifest(release_manifest_sha256=bad_digest)


def test_at_least_one_license_component_is_required() -> None:
    with pytest.raises(PublicationContractError, match="component"):
        _manifest(components=())


def test_component_must_carry_an_approved_license_and_distribution() -> None:
    with pytest.raises(PublicationContractError, match="license"):
        LicenseComponent("anything", "GVHMR non-commercial", "embedded")
    with pytest.raises(PublicationContractError, match="distribution"):
        LicenseComponent("anything", "MIT", "bundled")


def test_take_without_any_triangulated_joint_is_refused() -> None:
    with pytest.raises(PublicationContractError, match="triangulated"):
        build_publication_projection(
            _joints(all_nan=True),
            _gates(),
            source_revision=REVISION,
            release_manifest_sha256=MANIFEST_SHA,
            components=_components(),
        )


def test_gate_declares_valid_origin_and_protocol() -> None:
    with pytest.raises(PublicationContractError):
        _gates(origin="backyard")
    with pytest.raises(PublicationContractError):
        _gates(protocol_version="  ")
