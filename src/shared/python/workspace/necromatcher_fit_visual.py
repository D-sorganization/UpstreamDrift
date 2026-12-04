"""Explicit optional visual-package selection for native fit previews.

UpstreamDrift #16042. :func:`load_native_vfs_package_binding` binds a hash-verified
VFS model package, but the fit preview path never consulted it: stills and clips
always drew the model-conditioned proxy appearance. This module turns that package
into an *opt-in visual source* for a preview without letting it touch physics.

A selected package is strictly visual. It must carry the exact same canonical
physical definition, the same ordered joints and the same coordinate units as the
fit's own native model, and the fit's already-bound plant stays authoritative for
pose, fitting, forces and replay. Any mismatch, tampering or unsupported visual
declaration fails closed before a preview is published.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from src.shared.python.workspace.necromatcher_native import NativeFitBinding
from src.shared.python.workspace.necromatcher_vfs_binding import (
    NativeVfsPackageBinding,
    load_native_vfs_package_binding,
)

VISUAL_PACKAGE_SCHEMA = "necromatcher/fit-visual-package/1"
PACKAGE_APPEARANCE_SOURCE = "verified_vfs_visual_package"
PROXY_APPEARANCE_SOURCE = "proxy_constant"
PHYSICAL_AUTHORITY = "native_fit_plant"


def _geom_names(model: Any) -> dict[str, int]:
    """Map every named geom of ``model`` to its MuJoCo index."""
    import mujoco

    return {
        name: index
        for index in range(model.ngeom)
        if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index))
    }


def _body_of(model: Any, index: int) -> str:
    import mujoco

    body_id = int(model.geom_bodyid[index])
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""


def _bgr(rgba: Sequence[float]) -> tuple[int, int, int]:
    """Convert an MuJoCo ``rgba`` triple to the BGR order the preview draws in."""
    red, green, blue = (int(round(float(value) * 255.0)) for value in rgba[:3])
    return blue, green, red


def _package_only_geoms(visual: Any, canonical: Any) -> tuple[tuple[str, int], ...]:
    """Return named geoms the package declares beyond the fit's canonical plant.

    Comparison is against the *canonical physical* plant, so on an appearance-styled
    fit these also include the model's own visual geoms: that is exactly the visual
    layer the package is allowed to drive, and none of it reaches physics.
    """
    physical_names = set(_geom_names(canonical))
    return tuple(
        (name, index)
        for name, index in sorted(_geom_names(visual).items())
        if name not in physical_names
    )


def _appearance(
    visual: Any, package_geoms: tuple[tuple[str, int], ...]
) -> dict[str, tuple[int, int, int]]:
    """Derive the per-body colour that a package's own visual geoms declare."""
    colors: dict[str, tuple[int, int, int]] = {}
    for _, index in package_geoms:
        body = _body_of(visual, index)
        if body and body not in colors:
            colors[body] = _bgr(visual.geom_rgba[index])
    return colors


@dataclass(frozen=True)
class FitVisualPackage:
    """A verified VFS package selected as one fit preview's visual source."""

    package_id: str
    package_sha256: str
    definition_bytes: bytes
    coordinate_order: tuple[str, ...]
    coordinate_units: tuple[str, ...]
    fit_model_hash: str
    colors: Mapping[str, tuple[int, int, int]] = field(default_factory=dict)
    textures: Mapping[str, str] = field(default_factory=dict)
    visual_geoms: tuple[str, ...] = ()

    @property
    def definition_sha256(self) -> str:
        """Digest of the canonical physical definition the package was built on."""
        return hashlib.sha256(self.definition_bytes).hexdigest()

    def provenance(self) -> dict[str, Any]:
        """Return the manifest record describing this visual selection."""
        return {
            "schema": VISUAL_PACKAGE_SCHEMA,
            "package_id": self.package_id,
            "package_sha256": self.package_sha256,
            "definition_sha256": self.definition_sha256,
            "coordinate_order": list(self.coordinate_order),
            "coordinate_units": list(self.coordinate_units),
            "visual_geoms": list(self.visual_geoms),
            "textures": dict(self.textures),
            "fit_model_hash": self.fit_model_hash,
            "physical_authority": PHYSICAL_AUTHORITY,
            "appearance_source": PACKAGE_APPEARANCE_SOURCE,
        }


def _texture_digests(assets: Mapping[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}


def bind_fit_visual_package(
    binding: NativeFitBinding, package: NativeVfsPackageBinding
) -> FitVisualPackage:
    """Select ``package`` as ``binding``'s preview appearance, or refuse it.

    The package must be byte-identical in its canonical physical definition and
    agree on ordered joints and units. Preconditions are checked here so callers
    never have to trust a package that was registered elsewhere.
    """
    if not isinstance(binding, NativeFitBinding):
        raise TypeError("binding must be a NativeFitBinding")
    if not isinstance(package, NativeVfsPackageBinding):
        raise TypeError("package must be a NativeVfsPackageBinding")
    if package.definition_bytes != binding.definition_bytes:
        raise ValueError(
            "Visual package physical definition differs from the fit's native model"
        )
    order = tuple(binding.plant.coordinate_order)
    if tuple(package.coordinate_order) != order:
        raise ValueError("Visual package joint order differs from the fit's model")
    if tuple(package.coordinate_units) != tuple(binding.coordinate_units):
        raise ValueError("Visual package coordinate units differ from the fit's model")
    from src.shared.python.motion_matching.pipeline.plants.mujoco_plant import (
        MujocoMatchingPlant,
    )

    plant = binding.plant
    if not isinstance(plant, MujocoMatchingPlant):
        raise ValueError("Visual package selection requires a MuJoCo native plant")
    visual = package.visual_model
    canonical = plant.adapter.model
    if visual.nq != canonical.nq or visual.nv != canonical.nv:
        raise ValueError("Visual package coordinate dimensions differ from the fit")
    package_geoms = _package_only_geoms(visual, canonical)
    colors = _appearance(visual, package_geoms)
    if not package_geoms or not colors:
        raise ValueError("Visual package declares no drawable appearance for this fit")
    return FitVisualPackage(
        package_id=package.package_id,
        package_sha256=package.package_hash,
        definition_bytes=package.definition_bytes,
        coordinate_order=order,
        coordinate_units=tuple(package.coordinate_units),
        fit_model_hash=binding.model_hash,
        colors=MappingProxyType(colors),
        textures=MappingProxyType(_texture_digests(package.visual_assets)),
        visual_geoms=tuple(name for name, _ in package_geoms),
    )


def resolve_fit_visual_package(
    binding: NativeFitBinding, package: FitVisualPackage | None
) -> FitVisualPackage | None:
    """Re-check a selected package against the binding actually being exported.

    A preview reloads its fit from the library, so a selection handed to an exporter
    has to be proven against *that* binding instead of trusted because
    :func:`bind_fit_visual_package` once accepted it. ``None`` means "no package" and
    keeps today's proxy appearance.
    """
    if package is None:
        return None
    if not isinstance(package, FitVisualPackage):
        raise TypeError("visual_package must be a FitVisualPackage or None")
    if package.definition_bytes != binding.definition_bytes:
        raise ValueError(
            "Visual package physical definition differs from the exported fit's model"
        )
    if package.fit_model_hash != binding.model_hash:
        raise ValueError("Visual package was bound to a different native model")
    if package.coordinate_order != tuple(binding.plant.coordinate_order):
        raise ValueError(
            "Visual package joint order differs from the exported fit's model"
        )
    if package.coordinate_units != tuple(binding.coordinate_units):
        raise ValueError(
            "Visual package coordinate units differ from the exported fit's model"
        )
    return package


def load_fit_visual_package(
    library: Any, binding: NativeFitBinding, package_id: str
) -> FitVisualPackage:
    """Read and select a registered package; see :func:`bind_fit_visual_package`."""
    return bind_fit_visual_package(
        binding, load_native_vfs_package_binding(library, package_id)
    )
