"""CC0 head mesh behind the shared ``model_appearance.head`` slot (R7, #12687).

``head.build_head_parts`` hands over to :func:`build_mesh_parts` when
``HeadSettings.model == "cc0_mesh"``, so every engine (MuJoCo today; Drake,
Pinocchio, OpenSim and Simscape through the shared OBJ export) gets the same
realistic head without any per-engine code (DRY, Law of Demeter).

The asset (``assets/head_cc0/head_cc0.npz``) is a derivative of the MakeHuman
base mesh, released CC0 by its authors; ``assets/head_cc0/PROVENANCE.json``
records source URL, author, licence text, download date and sha256 values.
The loader fails closed: a missing or mismatching provenance record, a bad
array layout, a non-closed shell or a head outside its size envelope raises
``ValueError`` and no mesh is returned.

Frame contract: the stored vertices are integer multiples of ``quantum`` head
lengths in the canonical head frame of :mod:`head` (origin at the neck plane,
x forward, y left, z up; the skin vertex is exactly one head length up).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance import head_cap, head_features, head_hair
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.head_detail import HeadDetail, apply_detail
from src.shared.python.model_appearance.head_morph import HeadMorph
from src.shared.python.model_appearance.schema import HeadSettings

REPO_ROOT = Path(__file__).resolve().parents[4]
ASSET_DIR = REPO_ROOT / "assets" / "head_cc0"
ASSET_PATH = ASSET_DIR / "head_cc0.npz"
PROVENANCE_PATH = ASSET_DIR / "PROVENANCE.json"
LICENCE_ID = "CC0-1.0"
MESH_PARTS = ("skin", "hair")
# Envelope (head lengths) a valid asset must respect; guards a corrupted file.
_MAX_HALF_WIDTH, _MAX_DEPTH = 0.75, 1.1
_MAX_FACES = 12_000


@dataclass(frozen=True)
class HeadAsset:
    """The validated head asset in unit head-length coordinates."""

    skin: Mesh
    hair: Mesh
    path: str
    sha256: str


def _closed(faces: NDArray[np.int64]) -> bool:
    """True when every directed edge has exactly one opposite edge."""
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    ).astype(np.int64)
    n = int(edges.max()) + 1
    fwd = np.sort(edges[:, 0] * n + edges[:, 1])
    rev = np.sort(edges[:, 1] * n + edges[:, 0])
    return len(np.unique(fwd)) == len(fwd) and np.array_equal(fwd, rev)


def _check_mesh(name: str, mesh: Mesh) -> None:
    """Reject malformed, open, inward-facing, or oversized head parts."""
    v, f = mesh.vertices, mesh.faces
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or len(f) == 0:
        raise ValueError(f"head mesh {name!r}: bad vertex or face arrays")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"head mesh {name!r}: face index outside the vertices")
    if len(f) > _MAX_FACES:
        raise ValueError(f"head mesh {name!r}: {len(f)} faces exceed the budget")
    if not _closed(f):
        raise ValueError(f"head mesh {name!r} is not a closed manifold")
    if mesh.volume() <= 0:
        raise ValueError(f"head mesh {name!r} is not outward oriented")
    if (
        np.abs(v[:, 1]).max() > _MAX_HALF_WIDTH
        or v[:, 0].max() > _MAX_DEPTH
        or v[:, 0].min() < -_MAX_DEPTH
        or v[:, 2].min() < -0.05
        or v[:, 2].max() > 1.3
    ):
        raise ValueError(f"head mesh {name!r} lies outside the head envelope")


def _load(asset: Path, provenance: Path) -> HeadAsset:
    """Load a hash-pinned CC0 asset and validate each mesh part."""
    if not provenance.is_file():
        raise ValueError(f"head provenance record missing: {provenance}")
    record = json.loads(provenance.read_text(encoding="utf-8"))
    if record.get("licence") != LICENCE_ID:
        raise ValueError(f"head asset licence must be {LICENCE_ID}")
    raw = asset.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record.get("asset_sha256"):
        raise ValueError(f"head asset sha256 {digest} does not match its provenance")
    with np.load(asset, allow_pickle=False) as data:
        quantum = float(record["quantum_head_lengths"])
        meshes = {}
        for name in MESH_PARTS:
            vertices = data[f"{name}_vertices"].astype(np.float64) * quantum
            faces = data[f"{name}_faces"].astype(np.int64)
            meshes[name] = Mesh(vertices, faces)
    for name, mesh in meshes.items():
        _check_mesh(name, mesh)
    return HeadAsset(meshes["skin"], meshes["hair"], str(asset), digest)


def load_head_asset(
    asset: Path = ASSET_PATH, provenance: Path = PROVENANCE_PATH
) -> HeadAsset:
    """Load and validate the CC0 head (postcondition: closed, outward, in bounds)."""
    return _load(Path(asset), Path(provenance))


@lru_cache(maxsize=1)
def _default_asset() -> HeadAsset:
    """Return the validated repository head asset from the cache."""
    return _load(ASSET_PATH, PROVENANCE_PATH)


@dataclass(frozen=True)
class HeadLandmarkSettings:
    """Where the size landmarks are read off the skin, in head lengths."""

    midline_half_band: float = 0.02  # |y| of the mid-sagittal profile
    chin_min_forward: float = 0.40  # the chin is ahead of this; the throat is not
    skull_band: tuple[float, float] = (0.60, 0.75)  # heights above the ears
    glabella_band: tuple[float, float] = (0.58, 0.64)  # heights between the brows


@dataclass(frozen=True)
class HeadProportions:
    """Sizes of the asset in head lengths (neck joint to vertex is 1)."""

    menton_to_vertex: float  # chin underside to the top of the skull
    breadth: float  # widest skull above the ears
    length: float  # glabella to the back of the skull


def head_proportions(
    asset: HeadAsset | None = None, settings: HeadLandmarkSettings | None = None
) -> HeadProportions:
    """Measure the head on the skin mesh (#15299); nothing here is a literal.

    The asset's unit is its neck joint to its vertex, which is no standard
    anthropometric length; menton to vertex is, so the drawn head is sized by
    it. Postconditions: every size is positive and at most one head length.
    """
    cfg = settings or HeadLandmarkSettings()
    v = (asset or _default_asset()).skin.vertices
    mid = v[np.abs(v[:, 1]) <= cfg.midline_half_band]
    chin = mid[mid[:, 0] >= cfg.chin_min_forward]
    skull = v[(v[:, 2] >= cfg.skull_band[0]) & (v[:, 2] <= cfg.skull_band[1])]
    brow = mid[
        (mid[:, 2] >= cfg.glabella_band[0]) & (mid[:, 2] <= cfg.glabella_band[1])
    ]
    if min(len(chin), len(skull), len(brow)) == 0:
        raise ValueError("head mesh has no chin, skull or brow vertices to measure")
    out = HeadProportions(
        float(v[:, 2].max() - chin[:, 2].min()),
        float(np.ptp(skull[:, 1])),
        float(brow[:, 0].max() - v[:, 0].min()),
    )
    if not all(0.0 < x <= 1.0 for x in (out.menton_to_vertex, out.breadth, out.length)):
        raise ValueError(f"head mesh proportions are out of range: {out}")
    return out


def _feature_mesh_parts(
    skin: Mesh, length_m: float, settings: HeadSettings
) -> list[tuple[str, Mesh, str]]:
    """Build face-feature meshes from the scaled skin and authored settings."""
    marks = head_features.load_face_landmarks()
    if settings.morph.brow:
        amount = settings.morph.brow
        marks = replace(
            marks,
            brow_tilt=marks.brow_tilt - 0.6 * amount,
            brow_arch=marks.brow_arch - 0.3 * amount,
            brow_half=(
                marks.brow_half[0],
                marks.brow_half[1] * (1 - 0.3 * amount),
                marks.brow_half[2] * (1 + 0.5 * amount),
            ),
        )
    return [
        (name, Mesh(mesh.vertices * length_m, mesh.faces), role)
        for name, mesh, role in head_features.face_parts(skin, marks)
    ]


def _warp_parts(
    parts: list[tuple[str, Mesh, str]], length_m: float, morph: HeadMorph
) -> list[tuple[str, Mesh, str]]:
    """Apply one shared unit-head deformation while preserving part order."""
    from src.shared.python.model_appearance.head_morph import warp_vertices

    if morph == HeadMorph():
        return parts
    warped = []
    for name, mesh, role in parts:
        vertices = warp_vertices(mesh.vertices / length_m, morph) * length_m
        warped.append((name, Mesh(vertices, mesh.faces), role))
    return warped


def _cap_crop(settings: HeadSettings | None) -> head_cap.CapCrop:
    """Select cap geometry and hair clearance for the requested style."""
    if settings is None:
        return head_cap.CapCrop()
    straw = settings.cap_style == "straw_hat"
    structured = settings.cap_style == "baseball_cap_structured"
    flat = settings.cap_style in ("flat_cap", "newsboy_cap")
    return (
        head_cap.straw_hat_crop()
        if straw
        else head_cap.newsboy_cap_crop()
        if settings.cap_style == "newsboy_cap"
        else head_cap.flat_cap_crop()
        if flat
        else head_cap.structured_baseball_cap_crop()
        if structured
        else head_cap.CapCrop()
    )


def _cap_mesh_parts(
    skin: Mesh, length_m: float, settings: HeadSettings | None
) -> list[tuple[str, Mesh, str]]:
    """Build scaled cap components selected by the optional head settings."""
    if settings is None or settings.cap_style == "none":
        return []
    straw = settings.cap_style == "straw_hat"
    flat = settings.cap_style in ("flat_cap", "newsboy_cap")
    capped = (
        straw
        or flat
        or settings.cap_style
        in (
            "baseball_cap",
            "baseball_cap_structured",
        )
    )
    if not capped:
        return []
    crop = _cap_crop(settings)
    parts = (
        head_cap.build_straw_hat(skin)
        if straw
        else head_cap.build_period_cap(skin, settings.cap_brim, crop)
        if flat
        else head_cap.build_cap(skin, settings.cap_brim, crop)
    )
    return [
        (
            name,
            Mesh(mesh.vertices * length_m, mesh.faces),
            "hat_band_dark" if name == "straw_band" else "cap",
        )
        for name, mesh in parts
    ]


def _configured_asset(settings: HeadSettings | None) -> HeadAsset:
    """Select the base or locally detailed skin without altering the cached asset."""
    asset = _default_asset()
    if settings is not None and settings.detail != HeadDetail():
        return replace(asset, skin=apply_detail(asset.skin, settings.detail))
    return asset


def build_mesh_parts(
    length_m: float, headwear: str, settings: HeadSettings | None = None
) -> list[tuple[str, Mesh, str]]:
    """``(name, mesh, material role)`` of the mesh head scaled to ``length_m``.

    With ``settings`` the head also gets eyes, lids, brows and a mouth seam
    from :mod:`head_features`, and ``hair_style="short_crop"`` swaps the
    asset's thin scalp shell for the haircut of :mod:`head_hair`; without
    them (the legacy call) the asset's own parts are returned unchanged.

    Preconditions: positive finite length; ``headwear`` is ``"none"`` or
    ``"hair"`` (the asset has short hair only, a cap would not fit). The skin
    vertex lands exactly ``length_m`` above the neck point.
    """
    if not math.isfinite(length_m) or length_m <= 0:
        raise ValueError("Head length must be a positive finite number")
    if headwear not in ("none", "hair"):
        raise ValueError(
            f"the CC0 mesh head supports headwear 'none' or 'hair', not {headwear!r}"
            " (a cap needs the parametric head)"
        )
    asset = _configured_asset(settings)
    out = [
        ("skin_mesh", Mesh(asset.skin.vertices * length_m, asset.skin.faces), "skin")
    ]
    if settings is not None:
        out += _feature_mesh_parts(asset.skin, length_m, settings)
    capped = settings is not None and settings.cap_style in (
        "straw_hat",
        "flat_cap",
        "newsboy_cap",
        "baseball_cap",
        "baseball_cap_structured",
    )
    cap_crop = _cap_crop(settings)
    if headwear == "hair":
        crop = settings is not None and settings.hair_style == "short_crop"
        unit = asset.hair
        if settings is not None and (crop or capped):
            # Under a cap the hair is cut flatter than the crown stands off.
            under = cap_crop.hair_under if capped else None
            unit = head_hair.build_short_crop(asset.skin, settings.hair_part, under)
        elif settings is not None and settings.hair_style != "dome":
            from src.shared.python.model_appearance.head_hair_styles import (
                build_hair_style,
            )

            unit = build_hair_style(asset.skin, settings.hair_part, settings.hair_style)
        out.append(
            ("hair_mesh", Mesh(unit.vertices * length_m, unit.faces), "headwear")
        )
    out += _cap_mesh_parts(asset.skin, length_m, settings)
    if settings is not None:
        if settings.age_detail:
            out += [
                (name, Mesh(m.vertices * length_m, m.faces), role)
                for name, m, role in head_features.age_detail_parts(
                    asset.skin, settings.age_detail
                )
            ]
        if settings.facial_hair == "moustache":
            out += [
                (name, Mesh(m.vertices * length_m, m.faces), role)
                for name, m, role in head_features.moustache_parts(asset.skin)
            ]
        elif settings.facial_hair == "short_beard":
            out += [
                (name, Mesh(m.vertices * length_m, m.faces), role)
                for name, m, role in head_features.short_beard_parts(asset.skin)
            ]
        elif settings.facial_hair == "dense_short_beard":
            out += [
                (name, Mesh(m.vertices * length_m, m.faces), role)
                for name, m, role in head_features.dense_short_beard_parts(asset.skin)
            ]
        out = _warp_parts(out, length_m, settings.morph)
    return out


def mesh_reference() -> tuple[str, str, str]:
    """``(repo-relative path, licence, provenance path)`` of the asset."""
    rel = ASSET_PATH.relative_to(REPO_ROOT).as_posix()
    return rel, LICENCE_ID, PROVENANCE_PATH.relative_to(REPO_ROOT).as_posix()
