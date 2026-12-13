"""Fail-closed weight provenance for the markerless mocap pipeline (#16390).

Every detector, lifter or tracker weight the preview and coaching paths load
must clear one gate: a permissive licence that allows commercial use, an
HTTPS source, a pinned SHA-256, and no provenance in a forbidden model family
(SMPL/SMPL-X derivatives, GVHMR, WHAM, H36M or AMASS).  The gate is
deliberately fail-closed: an unknown licence, an unpinned digest, a plain-HTTP
URL or a forbidden family raises :class:`WeightProvenanceError` instead of
warning, so a weight cannot enter the pipeline by accident.

Auditing metadata is only half the check; :meth:`WeightProvenance.matches_digest`
verifies the downloaded bytes against the pinned digest.
"""

from __future__ import annotations

import hashlib
import re

from dataclasses import dataclass
from urllib.parse import urlsplit

FORBIDDEN_WEIGHT_FAMILIES: tuple[str, ...] = (
    "smpl",
    "gvhmr",
    "wham",
    "h36m",
    "amass",
)

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "mpl-2.0",
        "cc0-1.0",
        "unlicense",
    }
)

_LICENSE_ALIASES: dict[str, str] = {
    "apache 2.0": "apache-2.0",
    "apache license 2.0": "apache-2.0",
    "mit license": "mit",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class WeightProvenanceError(ValueError):
    """A weight source failed the licence or provenance gate."""


def _normalize_license(value: str) -> str:
    """Canonicalize a licence label so known spellings compare equal."""
    key = " ".join(value.strip().lower().replace("_", "-").split())
    return _LICENSE_ALIASES.get(key, key)


def _require_https_url(url: str) -> None:
    """Reject anything that is not an absolute HTTPS URL with a host."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        raise WeightProvenanceError(
            f"weight source must be an HTTPS URL with a host, got {url!r}"
        )


def _require_allowed_family(name: str, url: str) -> None:
    """Reject a weight whose name or source names a non-permissive family."""
    haystack = f"{name} {url}".lower()
    for family in FORBIDDEN_WEIGHT_FAMILIES:
        if family in haystack:
            raise WeightProvenanceError(
                f"forbidden weight family {family!r} in name or source"
            )


@dataclass(frozen=True)
class WeightProvenance:
    """Audited provenance of one weight file.

    Attributes:
        name: Human-readable weight name.
        url: HTTPS download source.
        license: Normalized licence identifier (a permissive one).
        sha256: Pinned lowercase SHA-256 hex digest of the file.
        commercial_use: Always ``True``; a weight that forbids commercial
            use never reaches this type.
    """

    name: str
    url: str
    license: str
    sha256: str
    commercial_use: bool

    def matches_digest(self, data: bytes) -> bool:
        """Return whether ``data`` hashes to the pinned SHA-256."""
        return hashlib.sha256(data).hexdigest() == self.sha256


def audit_weight_provenance(
    *,
    name: str,
    url: str,
    license: str,
    sha256: str,
    commercial_use: bool,
) -> WeightProvenance:
    """Audit one weight's provenance, raising on any disqualifying fact.

    Preconditions: ``name`` is non-empty, ``url`` is absolute HTTPS,
    ``sha256`` is a pinned lowercase 64-hex digest and ``commercial_use`` is
    the boolean ``True``.  Postcondition: the returned provenance is
    permissive, HTTPS-sourced, digest-pinned and free of a forbidden model
    family.  Any violation raises :class:`WeightProvenanceError`.
    """
    name = name.strip()
    if not name:
        raise WeightProvenanceError("weight name must be non-empty")
    _require_https_url(url)
    _require_allowed_family(name, url)

    normalized = _normalize_license(license)
    if normalized not in PERMISSIVE_LICENSES:
        raise WeightProvenanceError(
            f"weight {name!r} needs a permissive licence, got {license!r}"
        )

    if not _SHA256_RE.match(sha256):
        raise WeightProvenanceError(
            f"weight {name!r} needs a pinned lowercase SHA-256 hex digest"
        )

    if commercial_use is not True:
        raise WeightProvenanceError(
            f"weight {name!r} must explicitly allow commercial use"
        )

    return WeightProvenance(
        name=name,
        url=url,
        license=normalized,
        sha256=sha256,
        commercial_use=True,
    )
