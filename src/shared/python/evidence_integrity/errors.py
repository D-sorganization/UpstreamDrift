"""Fail-closed capture evidence integrity errors (Top-25 Part C #24).

Every violation inherits from :class:`CaptureEvidenceIntegrityError` so a
caller can fail closed on the whole family with one ``except`` clause.  The
subclasses carry the EVID rule ids from the audit panel th_5bd525af6bbb.
"""

from __future__ import annotations

__all__ = [
    "CaptureEvidenceIntegrityError",
    "CaptureManifestSchemaError",
    "EmptyCaptureError",
    "EmptyFileDigestError",
    "EpochZeroFallbackError",
    "MachineLocalWaiverPathError",
    "MissingCaptureEpochError",
]


class CaptureEvidenceIntegrityError(ValueError):
    """Base class for every capture evidence integrity violation."""


class CaptureManifestSchemaError(CaptureEvidenceIntegrityError):
    """EVID-00: strict manifest schema violation (dotted field path in message)."""


class EmptyCaptureError(CaptureEvidenceIntegrityError):
    """EVID-01: zero-byte capture, boolean size, or declared/actual size mismatch."""


class EmptyFileDigestError(CaptureEvidenceIntegrityError):
    """EVID-02: empty-file SHA-256 digest, full or truncated prefix."""


class MachineLocalWaiverPathError(CaptureEvidenceIntegrityError):
    """EVID-03: machine-local, absolute, URI or unanchored waiver/artifact path."""


class MissingCaptureEpochError(CaptureEvidenceIntegrityError):
    """EVID-04A: relative offsets cannot be serialized without a real epoch."""


class EpochZeroFallbackError(CaptureEvidenceIntegrityError):
    """EVID-04B: epoch-zero or pre-floor UTC timestamp."""
