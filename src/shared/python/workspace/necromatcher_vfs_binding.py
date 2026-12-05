"""Bind stored visual packages to an unchanged canonical MuJoCo plant."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from src.shared.python.motion_matching.pipeline.plant import (
    MatchingPlant,
    get_plant,
)
from src.shared.python.motion_matching.pipeline.plants import mujoco_plant
from .necromatcher_vfs import _MAX_FILE, _MAX_TOTAL, read_native_package

if TYPE_CHECKING:
    from .necromatcher import NecromatcherLibrary

_MAX_PACKAGE = _MAX_TOTAL + 2 * _MAX_FILE + 1_000_000


@dataclass(frozen=True)
class NativeVfsPackageBinding:
    """Verified visual model and its independent canonical physical plant.

    Visual geoms may shift MuJoCo geom IDs; physical consumers should use names.
    """

    package_id: str
    package_hash: str
    definition_bytes: bytes
    model_xml: str
    visual_assets: Mapping[str, bytes]
    visual_model: Any
    physical_plant: MatchingPlant
    coordinate_order: tuple[str, ...]
    coordinate_units: tuple[str, ...]


def _read_asset(library: NecromatcherLibrary, path: str) -> bytes:
    """Open a package below the library using directory-relative no-follow I/O."""
    if (
        not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
        or not os.O_NOFOLLOW
        or os.open not in os.supports_dir_fd
    ):
        raise ValueError("Platform lacks safe package path primitives")
    root = library.root.resolve(strict=True)
    stored = Path(path)
    if not stored.is_absolute():
        raise ValueError("Package path is outside library root")
    absolute = Path(os.path.abspath(stored))
    try:
        relative = absolute.relative_to(root)
    except ValueError as exc:
        raise ValueError("Package path is outside library root") from exc
    if not relative.parts or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Invalid safe package path")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptors = []
    try:
        current = os.open(root, directory_flags)
        descriptors.append(current)
        for part in relative.parts[:-1]:
            current = os.open(part, directory_flags, dir_fd=current)
            descriptors.append(current)
        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(relative.parts[-1], flags, dir_fd=current)
        descriptors.append(descriptor)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Package asset is not a regular file")
        with os.fdopen(os.dup(descriptor), "rb") as handle:
            data = handle.read(_MAX_PACKAGE + 1)
        if len(data) > _MAX_PACKAGE:
            raise ValueError("Package asset exceeds size limit")
        return data
    except OSError as exc:
        raise ValueError("Package path is not a safe regular file") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _joint_signature(model: Any, names: tuple[str, ...]):
    """Return named scalar-joint type and address triples in declared order."""
    import mujoco

    if model.njnt != len(names):
        raise ValueError("Compiled package has unexpected joints")
    result = []
    for name in names:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            raise ValueError("Compiled package joint names differ from registration")
        result.append(
            (model.jnt_type[joint], model.jnt_qposadr[joint], model.jnt_dofadr[joint])
        )
    return tuple(result)


def _check_physics(visual: Any, physical: Any) -> None:
    """Reject compiled visuals that alter body inertias, frames or joint properties."""
    fields = (
        "body_parentid",
        "body_pos",
        "body_quat",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "jnt_qposadr",
        "jnt_dofadr",
        "jnt_bodyid",
        "jnt_limited",
        "jnt_axis",
        "jnt_pos",
        "jnt_stiffness",
        "jnt_range",
        "jnt_solref",
        "jnt_solimp",
        "dof_damping",
        "dof_armature",
        "dof_frictionloss",
    )
    for name in fields:
        if not np.array_equal(getattr(visual, name), getattr(physical, name)):
            raise ValueError(
                "Compiled package changes physical body or joint properties"
            )
    _check_geometries(visual, physical)


def _check_geometries(visual: Any, physical: Any) -> None:
    """Match physical geoms by name and require all package-only geoms noncolliding."""
    import mujoco

    originals = {
        mujoco.mj_id2name(physical, mujoco.mjtObj.mjOBJ_GEOM, index): index
        for index in range(physical.ngeom)
    }
    if any(not name for name in originals):
        raise ValueError("Canonical physical geoms require stable names")
    seen = set()
    fields = (
        "geom_bodyid",
        "geom_type",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
    )
    for index in range(visual.ngeom):
        name = mujoco.mj_id2name(visual, mujoco.mjtObj.mjOBJ_GEOM, index)
        original = originals.get(name)
        if original is None:
            if visual.geom_contype[index] or visual.geom_conaffinity[index]:
                raise ValueError("Visual package geoms may not participate in contact")
            continue
        seen.add(name)
        if any(
            not np.array_equal(
                getattr(visual, field)[index], getattr(physical, field)[original]
            )
            for field in fields
        ):
            raise ValueError("Compiled package changes physical geometry properties")
    if seen != set(originals):
        raise ValueError("Compiled package is missing canonical physical geoms")


def _registered_package(library: NecromatcherLibrary, package_id: str):
    """Return the dataset asset backing a supported VFS model package."""
    try:
        asset = library._store.load_project().datasets[package_id]
    except KeyError as exc:
        raise KeyError(f"Unknown native VFS package: {package_id}") from exc
    metadata = asset.metadata
    if (
        asset.kind != "native_model_package"
        or metadata.get("schema") != "necromatcher/mujoco-vfs/1"
        or metadata.get("engine") != "mujoco"
        or metadata.get("qualification") != "unqualified_candidate"
    ):
        raise ValueError("Registered asset is not a supported VFS model package")
    return asset


def bind_verified_native_vfs_package_bytes(
    library: NecromatcherLibrary, package_id: str, raw: bytes
) -> NativeVfsPackageBinding:
    """Bind package bytes the caller already holds.

    Applies the same manifest, coordinate and physics verification as
    :func:`load_native_vfs_package_binding` and still requires ``raw`` to match the
    registered digest, but performs no filesystem access of its own.
    """
    import mujoco

    metadata = _registered_package(library, package_id).metadata
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    if digest != metadata.get("hash"):
        raise ValueError("Registered package hash does not match read bytes")
    definition, xml, assets = read_native_package(raw)
    try:
        spec = json.loads(definition)
        order = tuple(spec["coordinate_order"])
        declared_order = tuple(metadata["dofs"])
        declared_units = tuple(metadata["coordinate_units"])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Registered package lacks a coordinate contract") from exc
    if (
        not order
        or len(order) != len(set(order))
        or order != declared_order
        or len(declared_units) != len(order)
    ):
        raise ValueError("Registered package coordinate order is invalid")
    physical = get_plant("mujoco", definition)
    if not isinstance(physical, mujoco_plant.MujocoMatchingPlant):
        raise ValueError("Canonical model is not a MuJoCo matching plant")
    if (
        tuple(physical.coordinate_order) != order
        or physical.coordinate_units != declared_units
    ):
        raise ValueError("Registered coordinates or units differ from canonical model")
    visual = mujoco.MjModel.from_xml_string(xml, assets=assets)
    canonical = physical.adapter.model
    if visual.nq != canonical.nq or visual.nv != canonical.nv:
        raise ValueError("Compiled package coordinate dimensions differ")
    if _joint_signature(visual, order) != _joint_signature(canonical, order):
        raise ValueError("Compiled package joint order or addresses differ")
    _check_physics(visual, canonical)
    return NativeVfsPackageBinding(
        package_id,
        digest,
        definition,
        xml,
        MappingProxyType(dict(assets)),
        visual,
        physical,
        order,
        declared_units,
    )


def load_native_vfs_package_binding(
    library: NecromatcherLibrary, package_id: str
) -> NativeVfsPackageBinding:
    """Verify bytes, coordinates and physics before exposing visuals.

    Reads the registered package through directory-relative no-follow I/O and defers
    every content check to :func:`bind_verified_native_vfs_package_bytes`. Unknown
    IDs raise ``KeyError``.
    """
    asset = _registered_package(library, package_id)
    return bind_verified_native_vfs_package_bytes(
        library, package_id, _read_asset(library, asset.path)
    )
