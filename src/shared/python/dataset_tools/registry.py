"""Unified local-only motion-dataset registry (#16461).

Datasets resolve only via an env var naming a local directory; URLs,
missing env vars, escaping subpaths, and held datasets fail closed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlparse

__all__ = [
    "CI_DENYLIST_EXTENSIONS",
    "CI_DENYLIST_FILENAMES",
    "GOLFPOSE_NYCU_DATASET_ID",
    "GOLDEN_SWING_SHA256",
    "HELD_CONTENT_INVENTORY",
    "HELD_CONTENT_PREFIXES",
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
    "find_held_content_violations",
    "find_hold_inventory_drift",
    "golden_swing",
    "golden_swing_sha256",
]

#: Extensions that must never land in git as dataset payloads (case-insensitive).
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
#: Filenames that are editor metadata, never distributable dataset content.
CI_DENYLIST_FILENAMES: frozenset[str] = frozenset({".MATLABDriveTag"})

#: Dataset id of the permission-only local NYCU GolfPose capture.
GOLFPOSE_NYCU_DATASET_ID: Final = "golfpose_nycu_local"

#: Repository-relative prefixes whose payloads are held pending license
#: disposition. They may stay in git history but must never enter a wheel or
#: sdist. Keyed by prefix, valued by the reason recorded in the legal ledger.
HELD_CONTENT_PREFIXES: dict[str, str] = {
    "src/engines/physics_engines/pinocchio/data/club_swing_dataset/": (
        "Pinocchio club-swing MATLAB dataset held pending owner license "
        "disposition; git history is preserved"
    ),
}

#: Exact payload inventory for each :data:`HELD_CONTENT_PREFIXES` entry, as
#: prefix-relative POSIX paths. It makes the ledger hold executable: a new
#: payload under a held prefix is drift, and a partial move to the private
#: capture repository is drift until this inventory and ``docs/legal/licenses.md``
#: are updated together.
HELD_CONTENT_INVENTORY: dict[str, tuple[str, ...]] = {
    "src/engines/physics_engines/pinocchio/data/club_swing_dataset/": (
        ".MATLABDriveTag",
        "GW_ProV1.mat",
        "GW_ProV1_targetKinematics.mat",
        "GW_wiffle.mat",
        "GW_wiffle_targetKinematics.mat",
        "Old Revs/.MATLABDriveTag",
        "Old Revs/GW_ProV1.mat",
        "Old Revs/GW_ProV1_data.mat",
        "Old Revs/GW_wiffle.mat",
        "Old Revs/GW_wiffle_data.mat",
        "Old Revs/TW_ProV1.mat",
        "Old Revs/TW_ProV1_data.mat",
        "Old Revs/TW_wiffle.mat",
        "Old Revs/TW_wiffle_data.mat",
        "TW_ProV1.mat",
        "TW_ProV1_targetKinematics.mat",
        "TW_wiffle.mat",
        "TW_wiffle_targetKinematics.mat",
    ),
}

_URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class UnknownDatasetError(KeyError):
    pass


class DatasetNotFoundError(FileNotFoundError):
    pass


class LocalOnlyError(ValueError):
    pass


class HeldDatasetError(RuntimeError):
    pass


class DenylistViolationError(ValueError):
    pass


def _is_denylisted(path: str) -> bool:
    return path.replace("\\", "/").lower().endswith(tuple(CI_DENYLIST_EXTENSIONS))


def find_denylist_violations(paths: list[str] | tuple[str, ...]) -> list[str]:
    """Return the subset of ``paths`` whose extension is denylisted."""
    return [p for p in paths if _is_denylisted(p)]


def _held_prefix(path: str) -> str | None:
    """Return the held-content prefix containing ``path``, if any.

    Matching is on whole path segments, so an sdist member such as
    ``upstream_drift-2.1.3/src/engines/...`` still matches its repository-
    relative prefix while a lookalike directory name does not.
    """
    normalized = "/" + path.replace("\\", "/").lstrip("/")
    for prefix in HELD_CONTENT_PREFIXES:
        if "/" + prefix in normalized:
            return prefix
    return None


def find_held_content_violations(
    paths: list[str] | tuple[str, ...],
) -> list[str]:
    """Return distributable artifacts carrying held content.

    A path violates when it sits under a :data:`HELD_CONTENT_PREFIXES` entry
    and is a dataset payload (a :data:`CI_DENYLIST_EXTENSIONS` extension or a
    :data:`CI_DENYLIST_FILENAMES` metadata file). Source files such as ``.m``
    or ``__init__.py`` in the same directory are not payloads.
    """
    violations: list[str] = []
    for path in paths:
        if _held_prefix(path) is None:
            continue
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        if name in CI_DENYLIST_FILENAMES or _is_denylisted(name):
            violations.append(path)
    return violations


def _contained_inventory_path(prefix: str, entry: str) -> str:
    """Return ``entry`` as a normalized, prefix-contained POSIX path.

    Raises:
        ValueError: ``entry`` is absolute, empty, or escapes ``prefix``.
    """
    candidate = entry.replace("\\", "/")
    parts = [part for part in candidate.split("/") if part not in ("", ".")]
    absolute = candidate.startswith("/") or (len(candidate) > 1 and candidate[1] == ":")
    if absolute or not parts or ".." in parts:
        msg = (
            f"inventory entry for {prefix!r} must be contained and relative: {entry!r}"
        )
        raise ValueError(msg)
    return "/".join(parts)


def find_hold_inventory_drift(root: str | Path) -> list[str]:
    """Return drift between the tree at ``root`` and HELD_CONTENT_INVENTORY.

    Only denylisted payloads (a :data:`CI_DENYLIST_EXTENSIONS` extension or a
    :data:`CI_DENYLIST_FILENAMES` metadata file) count, so MATLAB sources and
    ``__init__.py`` beside the held captures never appear as drift.

    Raises:
        ValueError: ``root`` is not an existing directory, an inventory key is
            not a :data:`HELD_CONTENT_PREFIXES` entry, or an entry is not a
            contained relative path or repeats.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        msg = f"root must be an existing directory: {root_path}"
        raise ValueError(msg)

    drift: list[str] = []
    for prefix, entries in HELD_CONTENT_INVENTORY.items():
        if prefix not in HELD_CONTENT_PREFIXES:
            msg = f"inventory prefix must be a HELD_CONTENT_PREFIXES entry: {prefix!r}"
            raise ValueError(msg)
        expected = {_contained_inventory_path(prefix, entry) for entry in entries}
        if len(expected) != len(entries):
            msg = f"inventory entries for {prefix!r} must be unique"
            raise ValueError(msg)

        prefix_root = root_path / prefix
        actual = (
            {
                path.relative_to(prefix_root).as_posix()
                for path in prefix_root.rglob("*")
                if path.is_file()
                and (path.name in CI_DENYLIST_FILENAMES or _is_denylisted(path.name))
            }
            if prefix_root.is_dir()
            else set()
        )
        drift.extend(
            f"unexpected held payload: {prefix}{path}"
            for path in sorted(actual - expected)
        )
        drift.extend(
            f"missing held file: {prefix}{path}" for path in sorted(expected - actual)
        )
    return drift


@dataclass(frozen=True)
class DatasetSpec:
    # Precondition: non-blank dataset_id.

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
        """True when this spec is held pending review."""
        return bool(self.hold_reason)


def _reject_url(value: str | Path, label: str) -> None:
    """Fail closed when ``value`` carries a URL scheme (even after Path normalization)."""
    text = str(value)
    scheme = urlparse(text).scheme
    if _URL_SCHEME.match(text) or len(scheme) > 1:
        raise LocalOnlyError(f"{label} must be local, got URL: {value!r}")


class DatasetRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, DatasetSpec] = {}

    def register(self, spec: DatasetSpec) -> None:
        """Register ``spec``; raise ValueError on a duplicate id."""
        if spec.dataset_id in self._specs:
            raise ValueError(f"duplicate dataset_id: {spec.dataset_id!r}")
        self._specs[spec.dataset_id] = spec

    def get(self, dataset_id: str) -> DatasetSpec:
        """Return the spec for ``dataset_id`` or raise UnknownDatasetError."""
        try:
            return self._specs[dataset_id]
        except KeyError:
            raise UnknownDatasetError(dataset_id) from None

    def ids(self) -> tuple[str, ...]:
        """Return registered dataset ids in sorted order."""
        return tuple(sorted(self._specs))

    def is_held(self, dataset_id: str) -> bool:
        """True when ``dataset_id`` is registered and held."""
        return self.get(dataset_id).held

    def resolve(self, dataset_id: str, *, allow_held: bool = False) -> Path:
        """Resolve ``dataset_id`` to a local path under its env-var root."""
        spec = self.get(dataset_id)
        if spec.held and not allow_held:
            raise HeldDatasetError(
                f"dataset {dataset_id!r} is held: {spec.hold_reason}"
            )
        if not spec.env_var:
            raise DatasetNotFoundError(
                f"dataset {dataset_id!r} has no local root env var"
            )
        raw = os.environ.get(spec.env_var, "")
        if not raw:
            raise DatasetNotFoundError(
                f"env var {spec.env_var} is not set for dataset {dataset_id!r}"
            )
        _reject_url(raw, "dataset root")
        root = Path(raw).expanduser().resolve()
        target = (root / spec.relative_subpath).resolve()
        if target != root and root not in target.parents:
            raise LocalOnlyError(
                f"subpath escapes dataset root: {spec.relative_subpath!r}"
            )
        return target


@dataclass(frozen=True)
class ArtifactRecord:
    name: str
    sha256: str
    size: int


class ArtifactSink:
    def __init__(self, root: Path) -> None:
        _reject_url(root, "artifact sink root")
        self._root = Path(root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._manifest: dict[str, str] = {}

    def _contained(self, name: str) -> Path:
        if not name or Path(name).is_absolute():
            raise LocalOnlyError(f"artifact name must be relative and local: {name!r}")
        _reject_url(name, "artifact name")
        target = (self._root / name).resolve()
        if self._root not in target.parents:
            raise LocalOnlyError(f"artifact escapes sink root: {name!r}")
        return target

    def write_bytes(self, name: str, data: bytes) -> ArtifactRecord:
        """Atomically write ``data`` under the sink root and record its hash."""
        if _is_denylisted(name):
            raise DenylistViolationError(f"denylisted artifact name: {name!r}")
        target = self._contained(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        rel = target.relative_to(self._root).as_posix()
        record = ArtifactRecord(rel, hashlib.sha256(data).hexdigest(), len(data))
        self._manifest[rel] = record.sha256
        return record

    def manifest(self) -> dict[str, str]:
        """Return a copy of the name-to-sha256 manifest."""
        return dict(self._manifest)


def golden_swing() -> dict[str, Any]:
    """Return the deterministic synthetic golden-swing fixture."""
    # Deterministic synthetic golden swing (SI, Z-up, 60 Hz, 1.2 s).
    names = ("pelvis", "chest", "left_wrist", "right_wrist", "club_head")
    timestamps = [round(i / 60.0, 6) for i in range(73)]
    joints: dict[str, list[list[float]]] = {n: [] for n in names}
    for t in timestamps:
        phase = 2.0 * math.pi * (t / 1.2)
        z = 0.95 + 0.02 * math.sin(phase)
        chest_z = z + 0.45
        wrist_y = -0.25 * (1.0 - math.cos(phase))
        points = (
            [0.0, 0.0, z],
            [0.05 * math.sin(phase), 0.0, chest_z],
            [0.35, wrist_y, chest_z - 0.15],
            [0.35, wrist_y - 0.06, chest_z - 0.18],
            [0.35, wrist_y - 0.55 * (1.0 - math.cos(phase)), 1.05],
        )
        for name, point in zip(names, points, strict=True):
            joints[name].append([round(float(v), 6) for v in point])
    return {
        "dataset_id": "golden_swing_synthetic",
        "units": "SI",
        "frame": "Z-up",
        "sample_rate_hz": 60,
        "timestamps_s": timestamps,
        "joint_names": list(names),
        "joints": joints,
    }


def _canonical_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


GOLDEN_SWING_SHA256: str = (
    "92cd2fea19db817e513af5b99ca45087099104f534f7a35e889a2803315f74f7"
)


def golden_swing_sha256() -> str:
    """Return the canonical SHA-256 of :func:`golden_swing`."""
    return _canonical_hash(golden_swing())


def build_default_registry() -> DatasetRegistry:
    """Build the default registry with the built-in #16461 datasets."""
    # Built-ins for #16461 (epics #16344 MultiSenseGolf, #16430 GolfPose).
    registry = DatasetRegistry()
    registry.register(
        DatasetSpec(
            "golden_swing_synthetic",
            "Golden Swing (Synthetic)",
            kind="builtin_synthetic",
        )
    )
    registry.register(
        DatasetSpec(
            "multisense_golf_raw",
            "MultiSenseGolf Raw (Local Only)",
            env_var="MULTISENSE_GOLF_ROOT",
        )
    )
    registry.register(
        DatasetSpec(
            GOLFPOSE_NYCU_DATASET_ID,
            "NYCU GolfPose 17+5 (Local Only)",
            env_var="GOLFPOSE_ROOT",
            hold_reason=(
                "NYCU GolfPose is permission-only: redistribution is not "
                "granted without written permission (#16430, #16461)"
            ),
        )
    )
    return registry
