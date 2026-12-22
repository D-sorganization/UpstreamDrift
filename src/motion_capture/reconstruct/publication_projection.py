"""WP-3 sanitized publication projection wrapping (#16390).

AffineDrift ADR-0001 accepts markerless mocap evidence only as an
``affinedrift/mocap-publication-projection/v1`` manifest whose source and
artifacts are revision-pinned and whose release gates already hold. This is
the UpstreamDrift side of that boundary: it wraps a triangulated take's
sanitized ``upstreamdrift/mocap-derived-kinematics/v1`` payload into such a
manifest. It never fabricates a gate: the caller declares the gate state in
:class:`ReleaseGates`, including the qualification protocol run, and the
builder refuses to emit an approval it was not given. Each artifact is bound
to the caller's declared :class:`RunIdentity` (model, revision, run manifest
digest and UpstreamDrift commit) with the ``derived`` claim class. A synthetic
take cannot back a ``derived`` claim, an empty take publishes nothing, camera
identities stay inside UpstreamDrift, and the artifact digest locks the
canonical bytes of :func:`derived_kinematics_artifact_bytes` so the released
file and the manifest entry cannot drift apart.

A declared ``origin`` is a secondary assertion, not a trust boundary (#17058):
the builder also requires an :class:`~.acquisition_receipt.AcquisitionReceipt`
that :meth:`~.acquisition_receipt.AcquisitionReceipt.verify` re-derives from this
take against the caller's :class:`~.acquisition_receipt.RigRegistry`, and it
screens the capture's camera and stream identifiers for restricted benchmark
sources. Absent, expired, unregistered, mismatched or forged evidence refuses
the projection with :class:`PublicationContractError`; the badge is never
silently downgraded.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .acquisition_receipt import (
    AcquisitionBindingError,
    AcquisitionReceipt,
    RigRegistry,
)
from .multiview_capture import DERIVED
from .multiview_triangulation import DERIVED_KINEMATICS_SCHEMA, DerivedJoints

PUBLICATION_SCHEMA_ID = "affinedrift/mocap-publication-projection/v1"
SOURCE_REPOSITORY = "D-sorganization/UpstreamDrift"
PUBLICATION_SPDX = "MIT"
APPROVED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
        "ISC",
        "MIT",
    }
)
APPROVED_DISTRIBUTIONS = frozenset({"embedded", "linked"})
ORIGINS = frozenset({"live_lab", "protected_release", "synthetic"})
CONSENTS = frozenset({"not_applicable", "public_release_approved"})
PUBLIC_RELEASE_CONSENT = "public_release_approved"
DERIVED_ARTIFACT_ID = "derived-kinematics"
DERIVED_ARTIFACT_PATH = "artifacts/derived_kinematics.json"
DERIVED_CLAIM_ID = "wp3-derived-kinematics"
REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")
DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
MODEL_REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})")


class PublicationContractError(ValueError):
    """A publication projection would claim more than its evidence supports."""


@dataclass(frozen=True)
class LicenseComponent:
    """One declared component: ``name``, an approved ``spdx`` licence and
    ``distribution`` (``embedded`` or ``linked``). Non-commercial research
    licences are refused at construction."""

    name: str
    spdx: str
    distribution: str

    def __post_init__(self) -> None:
        """Refuse unapproved licenses, distributions and blank names."""
        if not self.name.strip():
            raise PublicationContractError("component name must be non-empty")
        if self.spdx not in APPROVED_LICENSES:
            raise PublicationContractError(
                f"component license {self.spdx!r} is not approved for publication"
            )
        if self.distribution not in APPROVED_DISTRIBUTIONS:
            raise PublicationContractError(
                f"component distribution {self.distribution!r} must be embedded or linked"
            )


@dataclass(frozen=True)
class RunIdentity:
    """The UpstreamDrift run that produced the derived artifact: the model and
    its immutable revision, the sha256 of the canonical run manifest and the
    UpstreamDrift commit. ADR-0001 binds every artifact to it; this projection
    always claims the ``derived`` class."""

    model_id: str
    model_revision: str
    run_id: str
    ud_commit: str

    def __post_init__(self) -> None:
        """Refuse blank model ids and mutable or abbreviated revisions."""
        if not self.model_id.strip():
            raise PublicationContractError("run model_id must be non-empty")
        if MODEL_REVISION_PATTERN.fullmatch(self.model_revision) is None:
            raise PublicationContractError(
                "run model_revision must be a full lowercase 40-hex commit sha "
                "or a 'sha256:<64-hex>' model-file digest"
            )
        if DIGEST_PATTERN.fullmatch(self.run_id) is None:
            raise PublicationContractError(
                "run_id must be the full lowercase sha256 of the canonical run manifest"
            )
        if REVISION_PATTERN.fullmatch(self.ud_commit) is None:
            raise PublicationContractError(
                "run ud_commit must be a full lowercase 40-hex commit sha"
            )

    def as_run_block(self) -> dict[str, str]:
        """The ADR-0001 artifact ``run`` object; the class is always derived."""
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "run_id": self.run_id,
            "ud_commit": self.ud_commit,
            "claim_class": DERIVED,
        }


@dataclass(frozen=True)
class ReleaseGates:
    """The caller's declared ADR-0001 release-gate state for one take:
    the three approvals, ``consent``, ``origin``, the qualification gate
    with its protocol-run reference, and the qualification ``protocol_version``.
    The evidence reference is validated but not emitted: the pinned v1
    qualification field set has no slot for it."""

    privacy_approved: bool
    security_approved: bool
    malware_scan_passed: bool
    consent: str
    origin: str
    protocol_version: str
    qualification_passed: bool
    qualification_evidence: str

    def __post_init__(self) -> None:
        """Keep the declaration inside the schema's closed vocabularies."""
        if self.origin not in ORIGINS:
            raise PublicationContractError(f"unknown release origin {self.origin!r}")
        if self.consent not in CONSENTS:
            raise PublicationContractError(f"unknown consent {self.consent!r}")
        if not self.protocol_version.strip():
            raise PublicationContractError("protocol_version must be non-empty")

    def assert_open(self) -> None:
        """Refuse publication while any declared gate is closed or mismatched."""
        for gate in ("privacy_approved", "security_approved", "malware_scan_passed"):
            if not getattr(self, gate):
                raise PublicationContractError(
                    f"{gate} gate is closed; an ADR-0001 approval is never "
                    "fabricated by the projection builder"
                )
        if not self.qualification_passed:
            raise PublicationContractError(
                "qualification gate is closed; a qualified projection needs a "
                "declared protocol run, never a fabricated status"
            )
        if not self.qualification_evidence.strip():
            raise PublicationContractError(
                "qualification evidence reference must be non-empty when the "
                "qualification gate is declared passed"
            )
        if self.origin == "synthetic":
            raise PublicationContractError(
                "a synthetic take cannot back a derived WP-3 publication; "
                "it publishes as a model_scenario, not as this projection"
            )
        if self.origin == "live_lab" and self.consent != PUBLIC_RELEASE_CONSENT:
            raise PublicationContractError(
                "live-lab evidence requires public_release_approved consent"
            )


def derived_kinematics_artifact_bytes(joints: DerivedJoints) -> bytes:
    """Canonical UTF-8 bytes of the sanitized payload the manifest pins.

    Postcondition: key-ordered JSON of
    :meth:`DerivedJoints.derived_kinematics_payload`, NaN-free.
    """
    payload = joints.derived_kinematics_payload()
    if payload.get("schema") != DERIVED_KINEMATICS_SCHEMA:
        raise PublicationContractError(
            "payload must carry the sanitized derived-kinematics schema"
        )
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _bind_acquisition(
    joints: DerivedJoints,
    acquisition_receipt: AcquisitionReceipt | None,
    rig_registry: RigRegistry | None,
) -> None:
    """Refuse publication unless the receipt provably binds this capture (#17058).

    Raises:
        PublicationContractError: the receipt or the declared rig registry is
            absent, or the receipt is expired, unregistered, mismatched,
            forged, or names a restricted benchmark source.
    """
    if type(acquisition_receipt) is not AcquisitionReceipt:
        raise PublicationContractError(
            "acquisition receipt refused (receipt_missing): a declared origin "
            "string is not a trust boundary; publication requires an acquisition "
            "receipt bound to the capture"
        )
    if not isinstance(rig_registry, RigRegistry):
        raise PublicationContractError(
            "acquisition receipt refused (rig_registry_missing): the receipt is "
            "verified against a declared rig registry"
        )
    try:
        acquisition_receipt.verify(
            joints.capture, rig_registry, joints.detections_sha256
        )
    except AcquisitionBindingError as exc:
        raise PublicationContractError(str(exc)) from exc


def _validate_publication_inputs(
    joints: DerivedJoints,
    gates: ReleaseGates,
    source_revision: str,
    release_manifest_sha256: str,
    components: Sequence[LicenseComponent],
    run_identity: RunIdentity,
    acquisition_receipt: AcquisitionReceipt | None,
    rig_registry: RigRegistry | None,
) -> tuple[LicenseComponent, ...]:
    if REVISION_PATTERN.fullmatch(source_revision) is None:
        raise PublicationContractError(
            f"source_revision {source_revision!r} must be a full lowercase 40-hex commit sha"
        )
    if DIGEST_PATTERN.fullmatch(release_manifest_sha256) is None:
        raise PublicationContractError(
            "release manifest sha256 must be a full lowercase 64-hex digest"
        )
    if not isinstance(run_identity, RunIdentity):
        raise PublicationContractError(
            "a declared run identity is required to bind the artifact to its run"
        )
    if not isinstance(gates, ReleaseGates):
        raise PublicationContractError(
            "declared release gates are required; gate state is never fabricated"
        )
    gates.assert_open()
    declared = tuple(components)
    if not declared:
        raise PublicationContractError(
            "at least one license component is required for publication"
        )
    if not joints.publication_eligible:
        raise PublicationContractError(
            "the confidence gate degraded this take to a model_scenario; "
            "it cannot be published as derived kinematics"
        )
    if joints.coverage <= 0.0:
        raise PublicationContractError(
            "this take has no triangulated joints; there is nothing to publish"
        )
    _bind_acquisition(joints, acquisition_receipt, rig_registry)
    return declared


def _assert_publication_postconditions(
    manifest: dict[str, object],
    joints: DerivedJoints,
) -> None:
    blob = json.dumps(manifest)
    for stream in joints.capture.streams:
        # Match the JSON-quoted id: a short camera id is a substring of hex digests.
        # Raise directly: require() is soft under DBC_LEVEL=off/warn, but this
        # boundary must stay fail-closed at every contract level.
        if json.dumps(stream.camera_id) in blob:
            raise PublicationContractError(
                "camera identities never leave the UpstreamDrift side"
            )
    if re.search(r"/(?:tree|blob|raw)/(?:main|master)(?:/|$)", blob, re.IGNORECASE):
        raise PublicationContractError(
            "publication projection must not carry a mutable branch link"
        )


def build_publication_projection(
    joints: DerivedJoints,
    gates: ReleaseGates,
    *,
    source_revision: str,
    release_manifest_sha256: str,
    components: Sequence[LicenseComponent],
    run_identity: RunIdentity,
    acquisition_receipt: AcquisitionReceipt | None = None,
    rig_registry: RigRegistry | None = None,
) -> dict[str, object]:
    """Wrap a triangulated take into an ADR-0001 publication projection.

    Preconditions: ``gates.assert_open()`` passes; ``source_revision`` is a
    full lowercase commit sha; ``release_manifest_sha256`` is a full
    lowercase sha256; ``components`` is non-empty; ``run_identity`` is a
    well-formed :class:`RunIdentity`; ``acquisition_receipt`` is a receipt
    whose digest, rig registration, stream assignment and capture window the
    gate re-derives from this take with ``rig_registry``; the take has at least
    one triangulated joint. Postcondition: the manifest uses
    :data:`PUBLICATION_SCHEMA_ID`, every URL is revision-pinned, no camera
    identity appears in it, every artifact is bound to its run identity, and
    the artifact digest locks :func:`derived_kinematics_artifact_bytes`.

    Raises:
        PublicationContractError: a gate is closed, or the acquisition binding
            is absent or does not verify against this capture.
    """
    declared = _validate_publication_inputs(
        joints,
        gates,
        source_revision,
        release_manifest_sha256,
        components,
        run_identity,
        acquisition_receipt,
        rig_registry,
    )
    raw = derived_kinematics_artifact_bytes(joints)
    blob_prefix = f"https://github.com/{SOURCE_REPOSITORY}"
    manifest: dict[str, object] = {
        "schema": PUBLICATION_SCHEMA_ID,
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": source_revision,
            "release_manifest_sha256": release_manifest_sha256,
            "source_url": f"{blob_prefix}/tree/{source_revision}",
        },
        "license": {
            "publication_spdx": PUBLICATION_SPDX,
            "components": [
                {
                    "name": c.name,
                    "spdx": c.spdx,
                    "distribution": c.distribution,
                }
                for c in declared
            ],
        },
        "privacy": {
            "review": "approved",
            "consent": gates.consent,
            "retention": "sanitized_artifacts_only",
            "contains_raw_video": False,
            "contains_pii": False,
            "contains_secrets": False,
        },
        "security": {"review": "approved", "malware_scan": "passed"},
        "qualification": {
            "origin": gates.origin,
            "status": "qualified",
            "authority_repository": SOURCE_REPOSITORY,
            "protocol_version": gates.protocol_version,
        },
        "claims": [
            {
                "id": DERIVED_CLAIM_ID,
                "evidence_class": DERIVED,
                "status": "qualified",
                "artifact_ids": [DERIVED_ARTIFACT_ID],
            }
        ],
        "artifacts": [
            {
                "id": DERIVED_ARTIFACT_ID,
                "path": DERIVED_ARTIFACT_PATH,
                "kind": "derived_kinematics",
                "classification": "sanitized_derived",
                "media_type": "application/json",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "source_license": PUBLICATION_SPDX,
                "source_url": f"{blob_prefix}/blob/{source_revision}/{DERIVED_ARTIFACT_PATH}",
                "run": run_identity.as_run_block(),
            }
        ],
    }
    _assert_publication_postconditions(manifest, joints)
    return manifest
