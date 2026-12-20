"""Wave A/B/C watertight mesh and Z-up SI-meter geometry hygiene gate.

Pure-Python/NumPy visual geometry gate preserving ``full_body_skinned_flex_v2``
``nq == 52`` MuJoCo physics invariance. Refs #16432.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeGuard

import numpy as np

from src.shared.python.contracts import (
    PostconditionError,
    PreconditionError,
    ensure,
    require,
)

ASSET_KINDS: Final[frozenset[str]] = frozenset({"head", "hair", "headwear"})
WAVE_TAGS: Final[frozenset[str]] = frozenset({"A", "B", "C"})


@dataclass(frozen=True, slots=True)
class WatertightGeometryPolicy:
    """Policy bounds for Wave A/B/C watertight visual mesh validation."""

    min_triangle_area_m2: float = 1e-12
    min_signed_volume_m3: float = 1e-9
    max_triangles: int = 12_000
    z_min_floor_m: float = -0.05
    z_max_ceiling_m: float = 0.45
    head_extent_bounds_m: tuple[tuple[float, float], ...] = (
        (0.14, 0.26),
        (0.12, 0.22),
        (0.17, 0.30),
    )
    hair_extent_bounds_m: tuple[tuple[float, float], ...] = (
        (0.05, 0.36),
        (0.05, 0.34),
        (0.02, 0.36),
    )
    headwear_extent_bounds_m: tuple[tuple[float, float], ...] = (
        (0.14, 0.42),
        (0.12, 0.42),
        (0.03, 0.26),
    )


@dataclass(frozen=True, slots=True)
class WatertightMeshInput:
    """Immutable input payload describing a candidate Wave A/B/C visual mesh."""

    asset_id: str
    wave: str
    asset_kind: str
    coordinate_frame: str
    units: str
    vertices_m: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True, slots=True)
class WatertightMeshReport:
    """Immutable geometry hygiene report returned by ``validate_watertight_mesh``."""

    asset_id: str
    wave: str
    asset_kind: str
    vertex_count: int
    face_count: int
    boundary_edge_count: int
    nonmanifold_edge_count: int
    inconsistent_winding_edges: int
    signed_volume_m3: float
    min_triangle_area_m2: float
    aabb_min_m: tuple[float, float, float]
    aabb_max_m: tuple[float, float, float]
    extents_m: tuple[float, float, float]
    passed: bool


def _check_pre(condition: bool, message: str, value: Any = None) -> None:
    """Enforce precondition via contracts and remain active under ``python -O``."""
    require(condition, message, value)
    if not condition:
        raise PreconditionError(message, value)


def _check_post(condition: bool, message: str, value: Any = None) -> None:
    """Enforce postcondition via contracts and remain active under ``python -O``."""
    ensure(condition, message, value)
    if not condition:
        raise PostconditionError(message, value)


def _is_finite_real_scalar(value: object) -> bool:
    """Return True iff ``value`` is a non-boolean finite int or float scalar."""
    if isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _is_non_string_sequence(value: object) -> TypeGuard[Sequence[Any]]:
    """Return True iff ``value`` is a non-text Sequence (not str/bytes/bytearray)."""
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _validate_extent_bounds(name: str, bounds: object) -> None:
    """Validate one 3-axis SI extent envelope as 3 finite, non-bool ordered pairs."""
    if not _is_non_string_sequence(bounds) or len(bounds) != 3:
        _check_pre(
            False,
            f"{name} must be a sequence of exactly 3 (lo, hi) axis pairs",
            bounds,
        )
        return
    for axis_idx, pair in enumerate(bounds):
        if not _is_non_string_sequence(pair) or len(pair) != 2:
            _check_pre(
                False,
                f"{name}[{axis_idx}] must be a (lo, hi) pair",
                pair,
            )
            return
        lo, hi = pair[0], pair[1]
        _check_pre(
            _is_finite_real_scalar(lo) and _is_finite_real_scalar(hi),
            f"{name}[{axis_idx}] bounds must be finite non-bool real scalars",
            pair,
        )
        lo_f, hi_f = float(lo), float(hi)
        _check_pre(
            0.0 <= lo_f <= hi_f and hi_f > 0.0,
            f"{name}[{axis_idx}] must satisfy 0 <= lo <= hi with hi > 0",
            pair,
        )


def _validate_policy(policy: WatertightGeometryPolicy) -> None:
    """Validate all policy scalars and extent envelopes pre-coercion."""
    _check_pre(
        isinstance(policy, WatertightGeometryPolicy),
        "policy must be a WatertightGeometryPolicy instance",
        type(policy).__name__,
    )
    _check_pre(
        not isinstance(policy.max_triangles, (bool, np.bool_))
        and isinstance(policy.max_triangles, (int, np.integer))
        and int(policy.max_triangles) >= 4,
        "max_triangles must be a non-bool integer >= 4",
        policy.max_triangles,
    )
    for name in (
        "min_triangle_area_m2",
        "min_signed_volume_m3",
        "z_min_floor_m",
        "z_max_ceiling_m",
    ):
        val = getattr(policy, name)
        _check_pre(
            _is_finite_real_scalar(val), f"{name} must be a finite real scalar", val
        )
    _check_pre(
        float(policy.min_triangle_area_m2) > 0.0,
        "min_triangle_area_m2 must be > 0",
        policy.min_triangle_area_m2,
    )
    _check_pre(
        float(policy.min_signed_volume_m3) > 0.0,
        "min_signed_volume_m3 must be > 0",
        policy.min_signed_volume_m3,
    )
    _check_pre(
        float(policy.z_min_floor_m) < float(policy.z_max_ceiling_m),
        "z_min_floor_m must be < z_max_ceiling_m",
        (policy.z_min_floor_m, policy.z_max_ceiling_m),
    )
    for bounds_name in (
        "head_extent_bounds_m",
        "hair_extent_bounds_m",
        "headwear_extent_bounds_m",
    ):
        _validate_extent_bounds(bounds_name, getattr(policy, bounds_name))


def _require_mesh_arrays(
    mesh: WatertightMeshInput, policy: WatertightGeometryPolicy
) -> tuple[np.ndarray, np.ndarray]:
    """Validate metadata, dtypes, shapes, finiteness, and face index bounds."""
    _check_pre(
        isinstance(mesh, WatertightMeshInput),
        "mesh must be a WatertightMeshInput",
        type(mesh).__name__,
    )
    _check_pre(
        isinstance(mesh.asset_id, str) and bool(mesh.asset_id.strip()),
        "asset_id must be a non-empty string",
        mesh.asset_id,
    )
    _check_pre(
        isinstance(mesh.wave, str) and mesh.wave in WAVE_TAGS,
        "wave must be in {'A', 'B', 'C'}",
        mesh.wave,
    )
    _check_pre(
        isinstance(mesh.asset_kind, str) and mesh.asset_kind in ASSET_KINDS,
        "asset_kind must be in {'head', 'hair', 'headwear'}",
        mesh.asset_kind,
    )
    _check_pre(
        isinstance(mesh.coordinate_frame, str) and mesh.coordinate_frame == "z_up_rh",
        "coordinate_frame must be 'z_up_rh'",
        mesh.coordinate_frame,
    )
    _check_pre(
        isinstance(mesh.units, str) and mesh.units == "SI_meters",
        "units must be 'SI_meters'",
        mesh.units,
    )
    v_raw, f_raw = mesh.vertices_m, mesh.faces
    _check_pre(
        isinstance(v_raw, np.ndarray)
        and not isinstance(v_raw, np.ma.MaskedArray)
        and v_raw.dtype.kind in {"f", "i", "u"},
        "vertices_m must be a numeric (non-bool, non-object) ndarray",
        getattr(v_raw, "dtype", type(v_raw).__name__),
    )
    _check_pre(
        v_raw.ndim == 2 and v_raw.shape[1] == 3 and v_raw.shape[0] >= 4,
        "vertices_m must have shape (V, 3) with V >= 4",
        v_raw.shape,
    )
    verts = np.array(v_raw, dtype=np.float64, copy=True)
    _check_pre(
        bool(np.all(np.isfinite(verts))),
        "vertices_m must contain only finite values (no NaN or Inf)",
    )
    _check_pre(
        isinstance(f_raw, np.ndarray)
        and not isinstance(f_raw, np.ma.MaskedArray)
        and f_raw.dtype.kind in {"i", "u"},
        "faces must be an integer (non-bool, non-object) ndarray",
        getattr(f_raw, "dtype", type(f_raw).__name__),
    )
    _check_pre(
        f_raw.ndim == 2
        and f_raw.shape[1] == 3
        and 4 <= f_raw.shape[0] <= int(policy.max_triangles),
        "faces must have shape (F, 3) with 4 <= F <= max_triangles",
        f_raw.shape,
    )
    faces = np.array(f_raw, dtype=np.int64, copy=True)
    v_count = verts.shape[0]
    _check_pre(
        bool(np.all((faces >= 0) & (faces < v_count))),
        "faces indices must satisfy 0 <= idx < V",
    )
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    _check_pre(
        bool(np.all(distinct)),
        "each face must reference 3 distinct vertex indices (degenerate face)",
    )
    referenced = np.zeros(v_count, dtype=np.bool_)
    referenced[faces] = True
    _check_pre(
        bool(np.all(referenced)),
        "vertices_m must not contain unreferenced orphan vertices",
        int(np.count_nonzero(~referenced)),
    )
    return verts, faces


def _analyze_edge_manifold_and_winding(faces: np.ndarray) -> tuple[int, int, int]:
    """Verify watertight degree-2 edge manifold topology and consistent winding."""
    undirected: Counter[tuple[int, int]] = Counter()
    directed: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(u, v) if u < v else (v, u)] += 1

    boundary_edges = sum(1 for deg in undirected.values() if deg == 1)
    nonmanifold_edges = sum(1 for deg in undirected.values() if deg >= 3)
    inconsistent_winding = sum(
        1
        for (u, v), deg in undirected.items()
        if deg == 2 and (directed[(u, v)] != 1 or directed[(v, u)] != 1)
    )
    _check_pre(
        nonmanifold_edges == 0,
        "mesh has non-manifold edges with degree != 2",
        nonmanifold_edges,
    )
    _check_pre(
        boundary_edges == 0,
        "mesh is not watertight; open boundary edges detected",
        boundary_edges,
    )
    _check_pre(
        inconsistent_winding == 0,
        "mesh has inconsistent face winding orientation across shared edges",
        inconsistent_winding,
    )
    return boundary_edges, nonmanifold_edges, inconsistent_winding


def _compute_areas_and_signed_volume(
    verts: np.ndarray, faces: np.ndarray, policy: WatertightGeometryPolicy
) -> tuple[float, float]:
    """Compute minimum triangle area and signed volume, failing on degeneracy/inversion."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    min_area = float(np.min(areas))
    _check_pre(
        math.isfinite(min_area) and min_area > float(policy.min_triangle_area_m2),
        "degenerate triangle area at or below minimum floor",
        min_area,
    )
    signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)
    _check_pre(
        math.isfinite(signed_volume)
        and signed_volume >= float(policy.min_signed_volume_m3),
        "mesh signed volume must be positive outward shell above floor",
        signed_volume,
    )
    return signed_volume, min_area


def _check_z_up_envelope(
    verts: np.ndarray, asset_kind: str, policy: WatertightGeometryPolicy
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Verify Z-up SI-meter Z-bounds and per-kind AABB extent envelopes."""
    aabb_min = np.min(verts, axis=0)
    aabb_max = np.max(verts, axis=0)
    extents = aabb_max - aabb_min
    z_min, z_max = float(aabb_min[2]), float(aabb_max[2])
    _check_pre(
        z_min >= float(policy.z_min_floor_m) and z_max <= float(policy.z_max_ceiling_m),
        "mesh Z-bounds violate Z-up SI-meter envelope",
        (z_min, z_max),
    )
    bounds_map = {
        "head": policy.head_extent_bounds_m,
        "hair": policy.hair_extent_bounds_m,
        "headwear": policy.headwear_extent_bounds_m,
    }
    bounds = bounds_map[asset_kind]
    for axis_idx, (lo, hi) in enumerate(bounds):
        ext = float(extents[axis_idx])
        lo_f, hi_f = float(lo), float(hi)
        _check_pre(
            lo_f <= ext <= hi_f,
            f"mesh extent on axis {axis_idx} outside {asset_kind} SI envelope",
            (ext, lo_f, hi_f),
        )
    return (
        (float(aabb_min[0]), float(aabb_min[1]), float(aabb_min[2])),
        (float(aabb_max[0]), float(aabb_max[1]), float(aabb_max[2])),
        (float(extents[0]), float(extents[1]), float(extents[2])),
    )


def validate_watertight_mesh(
    mesh: WatertightMeshInput,
    policy: WatertightGeometryPolicy = WatertightGeometryPolicy(),
) -> WatertightMeshReport:
    """Validate a single Wave A/B/C visual mesh for watertightness and Z-up SI hygiene."""
    _validate_policy(policy)
    verts, faces = _require_mesh_arrays(mesh, policy)
    boundary, nonmanifold, inconsistent = _analyze_edge_manifold_and_winding(faces)
    aabb_min, aabb_max, extents = _check_z_up_envelope(verts, mesh.asset_kind, policy)
    signed_volume, min_area = _compute_areas_and_signed_volume(verts, faces, policy)

    report = WatertightMeshReport(
        asset_id=mesh.asset_id,
        wave=mesh.wave,
        asset_kind=mesh.asset_kind,
        vertex_count=int(verts.shape[0]),
        face_count=int(faces.shape[0]),
        boundary_edge_count=boundary,
        nonmanifold_edge_count=nonmanifold,
        inconsistent_winding_edges=inconsistent,
        signed_volume_m3=signed_volume,
        min_triangle_area_m2=min_area,
        aabb_min_m=aabb_min,
        aabb_max_m=aabb_max,
        extents_m=extents,
        passed=True,
    )
    _check_post(
        report.passed
        and report.boundary_edge_count == 0
        and report.nonmanifold_edge_count == 0
        and report.inconsistent_winding_edges == 0
        and math.isfinite(report.signed_volume_m3)
        and report.signed_volume_m3 > 0.0,
        "postcondition violated for WatertightMeshReport",
        report,
    )
    return report


def validate_wave_mesh_batch(
    meshes: Sequence[WatertightMeshInput],
    policy: WatertightGeometryPolicy = WatertightGeometryPolicy(),
) -> dict[str, WatertightMeshReport]:
    """Validate a non-empty batch of Wave A/B/C meshes with unique ``asset_id`` keys."""
    _validate_policy(policy)
    _check_pre(
        _is_non_string_sequence(meshes),
        "meshes must be a sequence of WatertightMeshInput",
        type(meshes).__name__,
    )
    _check_pre(len(meshes) > 0, "mesh batch must not be empty", len(meshes))
    reports: dict[str, WatertightMeshReport] = {}
    for mesh in meshes:
        _check_pre(
            isinstance(mesh, WatertightMeshInput),
            "batch element must be WatertightMeshInput",
            type(mesh).__name__,
        )
        _check_pre(
            isinstance(mesh.asset_id, str) and bool(mesh.asset_id.strip()),
            "asset_id must be a non-empty string",
            mesh.asset_id,
        )
        _check_pre(
            mesh.asset_id not in reports,
            "duplicate asset_id in wave mesh batch",
            mesh.asset_id,
        )
        reports[mesh.asset_id] = validate_watertight_mesh(mesh, policy=policy)

    _check_post(
        len(reports) == len(meshes) and all(r.passed for r in reports.values()),
        "batch postcondition violated",
        len(reports),
    )
    return reports
