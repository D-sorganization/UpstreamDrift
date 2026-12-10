"""Unified local-only motion-dataset registry (issue #16461).

One registry for every locally provisioned motion dataset (MultiSenseGolf,
NYCU GolfPose, synthetic fixtures): datasets are located only through a
per-dataset environment variable naming a local directory. Resolution never
fetches from a network -- a URL root, a missing env var, or a subpath that
escapes the root all fail closed. Datasets under a hold (``hold_reason``)
are registered for discovery but refuse resolution unless the caller passes
``allow_held=True`` explicitly. Raw proprietary/binary dumps are kept out of
git by :data:`CI_DENYLIST_EXTENSIONS`, shared with the ArtifactSink and the
CI denylist script (DRY).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

__all__ = [
    "CI_DENYLIST_EXTENSIONS",
    "GOLDEN_SWING_SHA256",
    "ArtifactRecord",
    "ArtifactSink",
    "DatasetNotFoundError",
    "DatasetRegistry",
    "DatasetSpec",
    "DenylistViolationError",
    "HeldDatasetError",
    "LocalOnlyError",
    "UnknownDatasetError",
    "build_default_registry",
    "find_denylist_violations",
    "golden_swing",
    "golden_swing_sha256",
]

#: Extensions that must never land in git as dataset payloads (archives and
#: opaque binary dumps). Checked case-insensitively, suffix-wise.
CI_DENYLIST_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".zip",
        ".7z",
        ".rar",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".npy",
        ".npz",
        ".mat",
        ".h5",
        ".hdf5",
        ".pkl",
        ".pickle",
        ".c3d",
    }
)

_URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class UnknownDatasetError(KeyError):
    """Raised when a dataset id is not in the registry."""


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a local-only dataset root cannot be located."""


class LocalOnlyError(ValueError):
    """Raised when a path would leave the local dataset root or go remote."""


class HeldDatasetError(RuntimeError):
    """Raised when a held dataset is used without explicit override."""


class DenylistViolationError(ValueError):
    """Raised when an artifact name hits the CI denylist."""


def _is_denylisted(path: str) -> bool:
    name = path.replace("\\", "/").lower()
    return name.endswith(tuple(CI_DENYLIST_EXTENSIONS))


def find_denylist_violations(paths: list[str] | tuple[str, ...]) -> list[str]:
    """Return the subset of *paths* violating the CI denylist, in order."""
    return [p for p in paths if _is_denylisted(p)]


@dataclass(frozen=True)
class DatasetSpec:
    """One registered local-only dataset.

    Preconditions: ``dataset_id`` non-blank; ``env_var`` names the environment
    variable holding the local root (no downloads ever); ``relative_subpath``
    must stay inside that root after resolution.
    """

    dataset_id: str
    display_name: str
    env_var: str = ""
    relative_subpath: str = ""
    hold_reason: str = ""
    kind: str = "external_local"

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-blank string")

    @property
    def held(self) -> bool:
        return bool(self.hold_reason)


class DatasetRegistry:
    """Fail-closed registry of :class:`DatasetSpec` by id."""

    def __init__(self) -> None:
        self._specs: dict[str, DatasetSpec] = {}

    def register(self, spec: DatasetSpec) -> None:
        if spec.dataset_id in self._specs:
            raise ValueError(f"duplicate dataset_id: {spec.dataset_id!r}")
        self._specs[spec.dataset_id] = spec

    def get(self, dataset_id: str) -> DatasetSpec:
        try:
            return self._specs[dataset_id]
        except KeyError:
            raise UnknownDatasetError(dataset_id) from None

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def __contains__(self, dataset_id: object) -> bool:
        return dataset_id in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def is_held(self, dataset_id: str) -> bool:
        return self.get(dataset_id).held

    def resolve(self, dataset_id: str, *, allow_held: bool = False) -> Path:
        """Resolve the local root for *dataset_id*; never touches network.

        Postcondition: the result is inside the env-var root (or strictly
        the registered subpath under it).
        """
        spec = self.get(dataset_id)
        if spec.held and not allow_held:
            raise HeldDatasetError(
                f"dataset {dataset_id!r} is held: {spec.hold_reason}"
            )
        if not spec.env_var:
            raise DatasetNotFoundError(
                f"dataset {dataset_id!r} has no local root env var configured"
            )
        raw = os.environ.get(spec.env_var, "")
        if not raw:
            raise DatasetNotFoundError(
                f"env var {spec.env_var} is not set for dataset {dataset_id!r}"
            )
        if _URL_SCHEME.match(raw) or urlparse(raw).scheme in {"http", "https", "ftp"}:
            raise LocalOnlyError(f"dataset root must be local, got URL: {raw!r}")
        root = Path(raw).expanduser().resolve()
        target = (root / spec.relative_subpath).resolve()
        if target != root and root not in target.parents:
            raise LocalOnlyError(
                f"subpath escapes dataset root: {spec.relative_subpath!r}"
            )
        return target


@dataclass(frozen=True)
class ArtifactRecord:
    """One written artifact: sink-relative name, SHA-256 hex, byte size."""

    name: str
    sha256: str
    size: int


class ArtifactSink:
    """Contained, atomic writer for run artifacts under one root.

    Preconditions: *root* is a local directory (created on demand).
    Postconditions: every written file stays under the root, is not
    denylisted, and appears atomically (``*.tmp`` sibling then replace).
    """

    def __init__(self, root: Path) -> None:
        if _URL_SCHEME.match(str(root)):
            raise LocalOnlyError(f"artifact sink root must be local: {root!r}")
        self._root = Path(root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._manifest: dict[str, str] = {}

    @property
    def root(self) -> Path:
        return self._root

    def _contained(self, name: str) -> Path:
        if not name or Path(name).is_absolute() or _URL_SCHEME.match(name):
            raise LocalOnlyError(f"artifact name must be relative and local: {name!r}")
        target = (self._root / name).resolve()
        if target != self._root and self._root not in target.parents:
            raise LocalOnlyError(f"artifact escapes sink root: {name!r}")
        return target

    def write_bytes(self, name: str, data: bytes) -> ArtifactRecord:
        if _is_denylisted(name):
            raise DenylistViolationError(f"denylisted artifact name: {name!r}")
        target = self._contained(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        rel = target.relative_to(self._root).as_posix()
        record = ArtifactRecord(
            name=rel, sha256=hashlib.sha256(data).hexdigest(), size=len(data)
        )
        self._manifest[rel] = record.sha256
        return record

    def manifest(self) -> dict[str, str]:
        return dict(self._manifest)


def golden_swing() -> dict[str, Any]:
    """Deterministic synthetic golden swing (SI, Z-up metres/seconds).

    A tiny pure-Python fixture: pelvis bobbing and a club-head arc over a
    1.2 s backswing-to-finish at 60 Hz. No dataset files, fully reproducible.
    """
    joint_names = ("pelvis", "chest", "left_wrist", "right_wrist", "club_head")
    timestamps = [round(i / 60.0, 6) for i in range(73)]
    joints: dict[str, list[list[float]]] = {name: [] for name in joint_names}
    for t in timestamps:
        phase = 2.0 * math.pi * (t / 1.2)
        pelvis = [0.0, 0.0, 0.95 + 0.02 * math.sin(phase)]
        chest = [0.05 * math.sin(phase), 0.0, pelvis[2] + 0.45]
        wrist_y = -0.25 * (1.0 - math.cos(phase))
        left_wrist = [0.35, wrist_y, chest[2] - 0.15]
        right_wrist = [0.35, wrist_y - 0.06, chest[2] - 0.18]
        club_head = [0.35, wrist_y - 0.55 * (1.0 - math.cos(phase)), 1.05]
        for name, point in zip(
            joint_names,
            (pelvis, chest, left_wrist, right_wrist, club_head),
            strict=True,
        ):
            joints[name].append([round(float(v), 6) for v in point])
    return {
        "dataset_id": "golden_swing_synthetic",
        "units": "SI",
        "frame": "Z-up",
        "sample_rate_hz": 60,
        "timestamps_s": timestamps,
        "joint_names": list(joint_names),
        "joints": joints,
    }


def _canonical_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


GOLDEN_SWING_SHA256: str = _canonical_hash(golden_swing())


def golden_swing_sha256() -> str:
    return _canonical_hash(golden_swing())


def build_default_registry() -> DatasetRegistry:
    """Registry seeded with the #16461 built-ins (epics #16344 / #16430)."""
    registry = DatasetRegistry()
    registry.register(
        DatasetSpec(
            dataset_id="golden_swing_synthetic",
            display_name="Golden Swing (Synthetic)",
            kind="builtin_synthetic",
        )
    )
    registry.register(
        DatasetSpec(
            dataset_id="multisense_golf_raw",
            display_name="MultiSenseGolf Raw (Local Only)",
            env_var="MULTISENSE_GOLF_ROOT",
            hold_reason=(
                "raw MultiSenseGolf dumps held pending license/provenance "
                "review (#16344, #16461)"
            ),
        )
    )
    registry.register(
        DatasetSpec(
            dataset_id="golfpose_nycu_local",
            display_name="NYCU GolfPose 17+5 (Local Only)",
            env_var="GOLFPOSE_ROOT",
        )
    )
    return registry
