"""Fail-closed weight-provenance audit for the markerless mocap pipeline."""

from __future__ import annotations

import hashlib

import pytest

from src.motion_capture.weight_provenance import (
    FORBIDDEN_WEIGHT_FAMILIES,
    PERMISSIVE_LICENSES,
    WeightProvenanceError,
    audit_weight_provenance,
)

pytestmark = pytest.mark.unit

CLEAN = {
    "name": "mediapipe_pose",
    "url": "https://storage.example.com/weights/pose_landmarker.task",
    "license": "Apache-2.0",
    "sha256": "a" * 64,
    "commercial_use": True,
}


def _audit(**overrides: object):
    return audit_weight_provenance(**{**CLEAN, **overrides})


def test_a_clean_permissive_weight_is_accepted() -> None:
    provenance = _audit()
    assert provenance.name == CLEAN["name"]
    assert provenance.url == CLEAN["url"]
    assert provenance.license == "apache-2.0"
    assert provenance.sha256 == CLEAN["sha256"]
    assert provenance.commercial_use is True


@pytest.mark.parametrize("family", FORBIDDEN_WEIGHT_FAMILIES)
@pytest.mark.parametrize("field", ["name", "url"])
def test_forbidden_model_families_are_rejected(family: str, field: str) -> None:
    bad = (
        f"{family}_weights"
        if field == "name"
        else f"https://example.com/{family}/w.bin"
    )
    with pytest.raises(WeightProvenanceError, match=family):
        _audit(**{field: bad})


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/weights.bin",  # not HTTPS
        "https://",  # no host
        "ftp://example.com/weights.bin",  # wrong scheme
        "weights.bin",  # not a URL at all
    ],
)
def test_the_source_must_be_an_https_url_with_a_host(url: str) -> None:
    with pytest.raises(WeightProvenanceError, match="HTTPS"):
        _audit(url=url)


@pytest.mark.parametrize(
    "license_id",
    ["AGPL-3.0", "CC-BY-NC-4.0", "research-only", "SMPL", "unknown", ""],
)
def test_a_non_permissive_licence_is_rejected(license_id: str) -> None:
    with pytest.raises(WeightProvenanceError, match="permissive"):
        _audit(license=license_id)


@pytest.mark.parametrize(
    "license_id",
    ["MIT", "mit license", "BSD-3-Clause", "Apache License 2.0", "MPL-2.0"],
)
def test_known_permissive_licence_spellings_normalize(license_id: str) -> None:
    assert _audit(license=license_id).license in PERMISSIVE_LICENSES


@pytest.mark.parametrize("digest", ["", "abc", "A" * 64, "z" * 64, "a" * 63])
def test_sha256_must_be_pinned_as_lowercase_hex(digest: str) -> None:
    with pytest.raises(WeightProvenanceError, match="SHA-256"):
        _audit(sha256=digest)


def test_commercial_use_must_be_explicitly_true() -> None:
    with pytest.raises(WeightProvenanceError, match="commercial"):
        _audit(commercial_use=False)
    with pytest.raises(WeightProvenanceError, match="commercial"):
        _audit(commercial_use="true")


def test_the_pinned_digest_verifies_the_weight_bytes() -> None:
    data = b"detector weights"
    provenance = _audit(sha256=hashlib.sha256(data).hexdigest())
    assert provenance.matches_digest(data) is True
    assert provenance.matches_digest(data + b"tampered") is False
