"""The digest-pinned python:3.12-slim base must be refreshed when it goes stale (#16305).

The Trivy blocking gate (``docker-security-scan.yml``, table step, ``exit-code: 1``
with ``ignore-unfixed: true``) failed on run 47618791363 with 420 actionable
findings — the ffmpeg/CVE-2026-1252xx batch published to ``trixie-security`` as
``7:7.1.6-0+deb13u1`` — because the pinned digest predates the security upload
and BuildKit reused the old apt layer. A pin older than the Debian security
feed therefore turns every Docker-touching PR red, so the expected digest is
recorded here and every Dockerfile must agree with it.

Refresh procedure: read ``Docker-Content-Digest`` from
``GET https://registry-1.docker.io/v2/library/python/manifests/3.12-slim``
(``Accept: application/vnd.oci.image.index.v1+json``), update the constant and
the five ``FROM`` lines together.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = ("Dockerfile", "Dockerfile.modular", "Dockerfile.heavy_test")
BASE_TAG = "python:3.12-slim"
EXPECTED_DIGEST = (
    "sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
)
_FROM = re.compile(
    rf"^FROM {re.escape(BASE_TAG)}@(sha256:[0-9a-f]{{64}})", re.MULTILINE
)


def _digests() -> dict[str, set[str]]:
    return {
        name: set(_FROM.findall((ROOT / name).read_text(encoding="utf-8")))
        for name in DOCKERFILES
    }


def test_every_dockerfile_pins_the_current_base_digest() -> None:
    found = _digests()
    assert all(found.values()), f"each Dockerfile must pin {BASE_TAG}@sha256: {found}"
    stale = {name: d for name, d in found.items() if d != {EXPECTED_DIGEST}}
    assert not stale, (
        f"{list(stale)} pin a stale {BASE_TAG} digest; the Trivy "
        "ignore-unfixed gate fails while the pin predates trixie-security uploads"
    )


def test_all_dockerfiles_share_one_base_digest() -> None:
    every = {d for digests in _digests().values() for d in digests}
    assert len(every) == 1, f"base digest drift across Dockerfiles: {every}"
