"""Checkpoint provenance manifest and copyleft-import guard (#16719).

Phase 1 ships only commercial-permissive weights: MediaPipe Face Landmarker
(Apache-2.0), OpenCV Zoo SFace (Apache-2.0) and CC0-1.0 MPFB2/MakeHuman basis
assets transferred once out-of-process. GPL-3.0 MPFB2 code is never imported;
:func:`copyleft_imports` backs that acceptance check.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

MANIFEST_PATH = Path(__file__).with_name("face_match_provenance.json")
ALLOWED_SPDX = frozenset({"Apache-2.0", "CC0-1.0", "MIT", "BSD-3-Clause"})
CHECKPOINT_ARTIFACTS = frozenset({"mediapipe_face_landmarker", "opencv_zoo_sface"})
REQUIRED_ARTIFACTS = CHECKPOINT_ARTIFACTS | {"mpfb2_basis"}
REQUIRED_EXCLUSIONS = frozenset(
    ("MICA", "DECA", "EMOCA", "SMIRK", "HRN", "NextFace", "3DDFA-V3", "BFM",
     "nvdiffrast", "restricted ArcFace")
)  # fmt: skip
FORBIDDEN_IMPORT_ROOTS = frozenset({"bpy", "mpfb", "makehuman"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IMPORT_LINE = re.compile(
    r"^\s*(?:import|from)\s+(" + "|".join(sorted(FORBIDDEN_IMPORT_ROOTS)) + r")\b"
)


@dataclass(frozen=True)
class ProvenanceArtifact:
    """One verified checkpoint or asset basis pinned by the manifest."""

    artifact_id: str
    spdx: str
    verified: bool
    source_url: str
    licence_evidence: str
    pin: str
    sha256: str | None = None


@dataclass(frozen=True)
class ProvenanceManifest:
    """Validated Phase 1 provenance record loaded from the package manifest."""

    schema_version: int
    verified_on: str
    artifacts: tuple[ProvenanceArtifact, ...]
    excluded_restricted: frozenset[str]

    @classmethod
    def from_dict(cls, data: object) -> ProvenanceManifest:
        """Validate a decoded manifest; any missing or restricted entry raises.

        Preconditions: ``data`` is a manifest mapping with schema version 1.
        Postconditions: exactly the three required artifacts appear once each
        with allowlisted licences, verified flags and 64-hex checkpoint hashes,
        and every restricted model named by the phase is excluded.
        """
        if not isinstance(data, Mapping) or data.get("schema_version") != 1:
            raise ValueError("provenance manifest must be a schema_version 1 object")
        raw_artifacts, excluded = data.get("artifacts"), data.get("excluded_restricted")
        if not isinstance(raw_artifacts, list):
            raise ValueError("provenance manifest misses an artifacts list")
        if not isinstance(excluded, list) or any(
            not isinstance(x, str) for x in excluded
        ):
            raise ValueError("provenance manifest excluded_restricted must be strings")  # fmt: skip
        artifacts: list[ProvenanceArtifact] = []
        seen: set[str] = set()
        for raw in raw_artifacts:
            artifact = _artifact(raw)
            if artifact.artifact_id in seen:
                raise ValueError(f"duplicate artifact {artifact.artifact_id}")
            seen.add(artifact.artifact_id)
            artifacts.append(artifact)
        if missing := REQUIRED_ARTIFACTS - seen:
            raise ValueError(f"provenance manifest misses artifacts {sorted(missing)}")
        if unknown := seen - REQUIRED_ARTIFACTS:
            raise ValueError(f"unknown artifact ids {sorted(unknown)}")
        if absent := REQUIRED_EXCLUSIONS - set(excluded):
            raise ValueError(f"excluded_restricted misses models {sorted(absent)}")
        verified_on = data.get("verified_on")
        if not isinstance(verified_on, str) or not verified_on:
            raise ValueError("provenance manifest needs a verified_on date")
        return cls(1, verified_on, tuple(artifacts), frozenset(excluded))


def _artifact(raw: object) -> ProvenanceArtifact:
    """Validate one artifact entry against the commercial allowlist."""
    if not isinstance(raw, Mapping):
        raise ValueError("each provenance artifact must be an object")
    fields = ("artifact_id", "spdx", "source_url", "licence_evidence", "pin")
    if any(not isinstance(raw.get(name), str) or not raw[name] for name in fields):
        raise ValueError("provenance artifact misses a required string field")
    artifact_id = raw["artifact_id"]
    if artifact_id not in REQUIRED_ARTIFACTS:
        raise ValueError(f"unknown artifact {artifact_id!r}")
    if raw["spdx"] not in ALLOWED_SPDX:
        raise ValueError(f"artifact {artifact_id} licence is not commercial-permissive")
    if raw.get("verified") is not True:
        raise ValueError(f"artifact {artifact_id} licence is not verified")
    urls = ("source_url", "licence_evidence")
    if any(not raw[name].startswith("https://") for name in urls):
        raise ValueError(f"artifact {artifact_id} URLs must be https")
    sha = raw.get("sha256")
    if artifact_id in CHECKPOINT_ARTIFACTS and sha is None:
        raise ValueError(f"checkpoint artifact {artifact_id} misses its sha256 pin")
    if sha is not None and (not isinstance(sha, str) or not _SHA256.match(sha)):
        raise ValueError(f"artifact {artifact_id} sha256 must be 64 lowercase hex")
    return ProvenanceArtifact(
        artifact_id, raw["spdx"], True, raw["source_url"],
        raw["licence_evidence"], raw["pin"], sha,
    )  # fmt: skip


def load_provenance(path: Path = MANIFEST_PATH) -> ProvenanceManifest:
    """Load and validate the package provenance manifest."""
    return ProvenanceManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def copyleft_imports(root: Path) -> list[tuple[Path, int]]:
    """Every direct ``bpy``/``mpfb``/``makehuman`` import line under ``root``.

    Postcondition: sorted ``(path, line_number)`` pairs; empty means no
    GPL/AGPL MakeHuman/MPFB2 or Blender module is imported in-process.
    """
    files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    found: list[tuple[Path, int]] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if _IMPORT_LINE.match(line):
                found.append((path, number))
    return found
