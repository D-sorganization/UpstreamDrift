"""WP-3 publication projection wrapping (#16390): the ADR-0001 boundary is
fail-closed -- a v1 manifest is built only when the declared release gates
hold, and every link is revision-pinned."""

import hashlib
import json
import re

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct.acquisition_receipt import (
    AcquisitionReceipt,
    RigRegistration,
    RigRegistry,
)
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
    RunIdentity,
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
RUN_ID = "b" * 64
RIG_ID = "rig-lab-upright"
MODEL_REVISION = "c" * 40
UD_COMMIT = "d" * 40


def _take(all_nan: bool = False, cam_ids: tuple[str, ...] = CAM_IDS):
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
        for cid, p in zip(cam_ids, spots, strict=True)
    ]
    streams = tuple(
        CameraStream(cid, FPS, "global", np.arange(FRAMES) / FPS) for cid in cam_ids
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
    return capture, cams, pixels


def _joints(all_nan: bool = False, cam_ids: tuple[str, ...] = CAM_IDS):
    return triangulate_multiview(*_take(all_nan, cam_ids), joint_names=JOINTS)


def _gates(**overrides) -> ReleaseGates:
    fields = {
        "privacy_approved": True,
        "security_approved": True,
        "malware_scan_passed": True,
        "consent": "public_release_approved",
        "origin": "live_lab",
        "protocol_version": "wp3-rgbc-1",
        "qualification_passed": True,
        "qualification_evidence": "wp3-rgbc-1 protocol run 2026-12-14",
    }
    fields.update(overrides)
    return ReleaseGates(**fields)


def _run_identity(**overrides) -> RunIdentity:
    fields = {
        "model_id": "upstreamdrift-golf-swing",
        "model_revision": MODEL_REVISION,
        "run_id": RUN_ID,
        "ud_commit": UD_COMMIT,
    }
    fields.update(overrides)
    return RunIdentity(**fields)


def _receipt(joints):
    capture = joints.capture
    return AcquisitionReceipt.for_capture(
        rig_id=RIG_ID,
        session_id="2026-12-21-session-a",
        capture=capture,
        assignments=tuple(
            (stream.camera_id, f"view_{index}")
            for index, stream in enumerate(capture.streams)
        ),
        expires_at_s=capture.start_s + (capture.frames - 1) / capture.fps + 60.0,
        pixels=_take(cam_ids=tuple(s.camera_id for s in capture.streams))[2],
    )


def _registry(joints) -> RigRegistry:
    return RigRegistry(
        (RigRegistration(RIG_ID, tuple(s.camera_id for s in joints.capture.streams)),)
    )


def _components() -> tuple[LicenseComponent, ...]:
    return (
        LicenseComponent("UpstreamDrift motion_capture", "MIT", "embedded"),
        LicenseComponent("OpenCap-core", "Apache-2.0", "linked"),
    )


def _manifest(**kwargs):
    joints = kwargs.pop("joints", None) or _joints()
    kwargs.setdefault("source_revision", REVISION)
    kwargs.setdefault("release_manifest_sha256", MANIFEST_SHA)
    kwargs.setdefault("gates", _gates())
    kwargs.setdefault("components", _components())
    kwargs.setdefault("run_identity", _run_identity())
    kwargs.setdefault("acquisition_receipt", _receipt(joints))
    kwargs.setdefault("rig_registry", _registry(joints))
    return build_publication_projection(joints, **kwargs)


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
        run_identity=_run_identity(),
        acquisition_receipt=_receipt(joints),
        rig_registry=_registry(joints),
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


def test_artifact_run_identity_binds_the_upstreamdrift_run():
    manifest = _manifest()
    (artifact,) = manifest["artifacts"]
    assert artifact["run"] == {
        "model_id": "upstreamdrift-golf-swing",
        "model_revision": MODEL_REVISION,
        "run_id": RUN_ID,
        "ud_commit": UD_COMMIT,
        "claim_class": "derived",
    }
    (claim,) = manifest["claims"]
    assert claim["evidence_class"] == artifact["run"]["claim_class"]


def test_v1_field_sets_are_pinned_for_the_affinedrift_boundary():
    manifest = _manifest()
    (artifact,) = manifest["artifacts"]
    assert set(artifact) == {
        "id",
        "path",
        "kind",
        "classification",
        "media_type",
        "sha256",
        "bytes",
        "source_license",
        "source_url",
        "run",
    }
    assert set(artifact["run"]) == {
        "model_id",
        "model_revision",
        "run_id",
        "ud_commit",
        "claim_class",
    }
    assert set(manifest["qualification"]) == {
        "origin",
        "status",
        "authority_repository",
        "protocol_version",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_id": "  "},
        {"model_revision": "main"},
        {"model_revision": "a" * 39},
        {"run_id": "b" * 63},
        {"ud_commit": "deadbeef"},
        {"ud_commit": "D" * 40},
    ],
)
def test_run_identity_refuses_mutable_or_malformed_fields(overrides) -> None:
    with pytest.raises(PublicationContractError):
        _run_identity(**overrides)


def test_sha256_model_file_revision_is_accepted() -> None:
    identity = _run_identity(model_revision=f"sha256:{'e' * 64}")
    assert identity.model_revision.startswith("sha256:")


def test_missing_run_identity_is_refused() -> None:
    with pytest.raises(PublicationContractError, match="run identity"):
        _manifest(run_identity=None)


def test_missing_release_gates_is_refused() -> None:
    with pytest.raises(PublicationContractError, match="release gates"):
        _manifest(gates=None)


def test_camera_identity_postcondition_fails_closed_with_dbc_off() -> None:
    from src.shared.python.core.contracts.level import (
        ContractLevel,
        get_contract_level,
        set_contract_level,
    )

    joints = _joints()
    prior_level = get_contract_level()
    set_contract_level(ContractLevel.OFF)
    try:
        with pytest.raises(PublicationContractError, match="camera"):
            build_publication_projection(
                joints,
                _gates(),
                source_revision=REVISION,
                release_manifest_sha256=MANIFEST_SHA,
                components=(LicenseComponent("cam0", "MIT", "embedded"),),
                run_identity=_run_identity(),
                acquisition_receipt=_receipt(joints),
                rig_registry=_registry(joints),
            )
    finally:
        set_contract_level(prior_level)


def test_short_camera_id_that_is_a_substring_of_a_digest_is_not_a_leak() -> None:
    joints = _joints(cam_ids=("a", "0", "1", "2"))
    manifest = build_publication_projection(
        joints,
        _gates(),
        source_revision=REVISION,
        release_manifest_sha256=MANIFEST_SHA,
        components=_components(),
        run_identity=_run_identity(),
        acquisition_receipt=_receipt(joints),
        rig_registry=_registry(joints),
    )
    assert manifest["schema"] == PUBLICATION_SCHEMA_ID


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


def test_qualification_gate_must_be_declared_passed() -> None:
    with pytest.raises(PublicationContractError, match="qualification"):
        _manifest(gates=_gates(qualification_passed=False))


def test_protected_release_without_qualification_is_refused() -> None:
    gates = _gates(
        origin="protected_release",
        consent="not_applicable",
        qualification_passed=False,
    )
    with pytest.raises(PublicationContractError, match="qualification"):
        _manifest(gates=gates)


def test_qualification_gate_requires_a_protocol_run_reference() -> None:
    with pytest.raises(PublicationContractError, match="qualification"):
        _manifest(gates=_gates(qualification_evidence="  "))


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
            run_identity=_run_identity(),
            acquisition_receipt=_receipt(_joints()),
            rig_registry=_registry(_joints()),
        )


def test_gate_declares_valid_origin_and_protocol() -> None:
    with pytest.raises(PublicationContractError):
        _gates(origin="backyard")
    with pytest.raises(PublicationContractError):
        _gates(protocol_version="  ")
