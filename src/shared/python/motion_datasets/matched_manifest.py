"""Content-addressed matched swings (#18021).

Resolve SHA-256 keys only inside the authorized store. This contract checks
metadata consistency. Byte verification, rights and physical qualification
belong to the store and the producers of the referenced receipts.
"""

import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .canonical import SCHEMA_VERSION

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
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
    version: Text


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
