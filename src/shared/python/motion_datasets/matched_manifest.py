"""Content-addressed matched swings (#18021).

Resolve SHA-256 keys only inside the authorized store. This contract checks
metadata consistency. Byte verification, rights and physical qualification
belong to the store and the producers of the referenced receipts.
"""

import re
from ipaddress import IPv6Address
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from .canonical import SCHEMA_VERSION

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_EMAIL_RE = re.compile(r"[^\s@/:\\]+@[^\s@/:\\]+\.[^\s@/:\\]+")
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])"
_IPV4_RE = re.compile(rf"\b(?:{_OCTET}\.){{3}}{_OCTET}\b")
# Preserve relative dataset identifiers such as MultiSenseGolf/session.
_HOST_PATH_RE = re.compile(r"\\|://|//|\b[A-Za-z]:/|(?<!\w)/")
_IPV6_TOKEN_RE = re.compile(r"[0-9a-fA-F:.]+")


def _contains_ipv6(value: str) -> bool:
    """Parse address candidates without treating timestamps as addresses."""
    for match in _IPV6_TOKEN_RE.finditer(value):
        token = match.group().strip(".")
        if token.count(":") < 2:
            continue
        try:
            IPv6Address(token)
        except ValueError:
            continue
        return True
    return False


def _reject_unsafe_text(value: str) -> str:
    """Reject control chars, host paths, emails, and IP literals in Text fields."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError("text must not contain control characters")
    if (
        _HOST_PATH_RE.search(value)
        or _EMAIL_RE.search(value)
        or _IPV4_RE.search(value)
        or _contains_ipv6(value)
    ):
        raise ValueError("text must not contain host paths, emails, or IP literals")
    return value


def _validate_digest(value: str) -> str:
    """Reject placeholder and newline-suffixed digests (``$`` allows trailing ``\\n``)."""
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("digest must be exactly 64 lowercase hex characters")
    if value == EMPTY_SHA256:
        raise ValueError("empty-input SHA-256 is not a valid artifact digest")
    return value


Digest = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{64}$"),
    AfterValidator(_validate_digest),
]
Text = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"\S"),
    AfterValidator(_reject_unsafe_text),
]
# Release tokens may be indistinguishable from IPv4. Restrict the exemption
# to version syntax, which excludes path separators, email, IPv6 and controls.
VersionText = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9.!+_-]*$")
]
_MULTISENSE_GOLF_NAMES = frozenset({"multisensegolf", "multisensegolfraw"})


def _is_multisense_golf_dataset(dataset: str) -> bool:
    """Return True when ``dataset`` identifies a MultiSenseGolf source."""
    base = re.split(r"[:/]", dataset.strip().casefold(), maxsplit=1)[0].strip()
    compact = re.sub(r"[\s_-]+", "", base)
    return compact in _MULTISENSE_GOLF_NAMES


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Source(_Record):
    dataset: Text
    sha256: Digest


class StandardC3D(_Record):
    sha256: Digest
    point_rate_hz: Literal[96]


class InsoleSidecar(_Record):
    sha256: Digest
    rate_hz: Literal[10]
    timestamps: Literal["native"]


class Trajectory(_Record):
    sha256: Digest
    schema_version: Text
    units: Literal["SI"]
    up_axis: Literal["Z"]


class ToolVersion(_Record):
    name: Text
    version: VersionText


class QualityReceipt(_Record):
    gate: Literal["body_ik", "c3d_round_trip", "club_overlay", "fd"]
    passed: bool
    sha256: Digest


class MatchedSwingManifest(_Record):
    """One immutable trial snapshot, including incomplete or rejected fits.

    Eligibility covers the body showcase only. It grants no permission
    to publish, include a club overlay or claim dynamics acceptance.
    """

    schema_version: Literal["matched_swing_v1"]
    golfer_id: Text
    trial_id: Text
    club: Text
    club_observability: Literal["measured", "ESTIMATED"]
    sources: tuple[Source, ...] = Field(min_length=1)
    c3d: StandardC3D
    insole: InsoleSidecar | None
    trajectory: Trajectory
    mujoco_ik_sha256: Digest | None
    mujoco_fd_sha256: Digest | None
    tools: tuple[ToolVersion, ...] = Field(min_length=1)
    receipts: tuple[QualityReceipt, ...]
    showcase_eligible: bool

    @model_validator(mode="after")
    def check_links(self) -> Self:
        """Validate cross-field schema, sidecar, tool, and receipt invariants."""
        if self.trajectory.schema_version != SCHEMA_VERSION:
            raise ValueError("unknown canonical trajectory schema")
        if (
            any(_is_multisense_golf_dataset(s.dataset) for s in self.sources)
            and not self.insole
        ):
            raise ValueError("MultiSenseGolf requires the native insole sidecar")
        if self.insole and self.insole.sha256 == self.c3d.sha256:
            raise ValueError("insole and C3D must reference distinct objects")
        source_pairs = [(s.dataset, s.sha256) for s in self.sources]
        if len(set(source_pairs)) != len(source_pairs):
            raise ValueError("duplicate sources")
        if len({s.sha256 for s in self.sources}) != len(self.sources):
            raise ValueError("duplicate source digests")
        artifact_digests = [
            self.c3d.sha256,
            self.trajectory.sha256,
            *(r.sha256 for r in self.receipts),
        ]
        if self.insole is not None:
            artifact_digests.append(self.insole.sha256)
        for digest in (self.mujoco_ik_sha256, self.mujoco_fd_sha256):
            if digest is not None:
                artifact_digests.append(digest)
        if len(set(artifact_digests)) != len(artifact_digests):
            raise ValueError("artifact digests must be pairwise distinct")
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("ambiguous tool versions")
        if len({r.gate for r in self.receipts}) != len(self.receipts):
            raise ValueError("multiple receipts for the same gate")
        passed = {r.gate for r in self.receipts if r.passed}
        if "fd" in passed and self.mujoco_fd_sha256 is None:
            raise ValueError("fd pass requires MuJoCo FD states")
        if "body_ik" in passed and self.mujoco_ik_sha256 is None:
            raise ValueError("body pass requires MuJoCo IK states")
        if self.showcase_eligible and not {"body_ik", "c3d_round_trip"} <= passed:
            raise ValueError("showcase requires passing body and round-trip receipts")
        return self
