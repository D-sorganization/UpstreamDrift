"""The tapered grip's render mesh, from the definition the solver closes on (#15185).

``posing`` closes the hands on a tapered profile with a flared butt cap and
``preview`` draws it; this is the mesh generator the shared renderer (#15154) needs —
positions, outward unit normals, ``int32`` indices — and the gate recomputing every
surface vertex against the solver's own distance function, so the two cannot drift
into two grips. Frame: that function's (``+z`` from the butt crown toward the head,
origin ``below_butt_m`` below it). SI metres; visual, never collision or inertia.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .posing import tapered_grip_obstacle
from .tapered_grip import (
    TaperedGripProfile,
    build_tapered_grip_mesh,
    hand_frame_anchor,
    tapered_grip_gradient,
    tapered_grip_radius,
)

Array: TypeAlias = NDArray[np.float64]
CONFIG_DIR = Path(__file__).resolve().parents[5] / "scripts" / "config"
_PARITY_SLACK = 1.0e-9
_MIN_RADIAL_SEGMENTS = 8
_MIN_AXIAL_SEGMENTS = 2
_REAL_TYPES = (int, float, np.floating)
_WHOLE_TYPES = (int, np.integer)


def _require_finite(value: object, name: str) -> float:
    """A finite real distance in m, rejecting bool and non-reals before casting."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, _REAL_TYPES):
        raise TypeError(f"{name} must be a real m, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite (m)")
    return number


def _require_whole(value: object, name: str, minimum: int) -> int:
    """A whole segment count of at least ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, _WHOLE_TYPES):
        raise TypeError(f"{name} must be a whole count, got {type(value).__name__}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum} segments")
    return int(value)


def _setting(document: Mapping[str, Any], key: str) -> Any:
    """One settings entry, naming the key the file omits."""
    if not isinstance(document, Mapping) or key not in document:
        raise ValueError(f"settings are missing {key!r}")
    return document[key]


def _read_settings(name: str) -> Any:
    """A ``scripts/config`` document, refusing a missing file by name."""
    path = CONFIG_DIR / name
    if not path.is_file():
        raise ValueError(f"missing grip settings: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _grip_tessellation(document: Mapping[str, Any]) -> tuple[int, int]:
    """``(radial, axial)`` segment counts the settings ask the drawn grip for.

    The bounds are the mesh's own (a ring needs enough sides to read round and
    a tube needs two stations), stated here once and enforced by
    :class:`GripRenderMeshConfig`; an unusable value names the settings key.
    """
    return (
        _require_whole(
            _setting(document, "grip_radial_segments"),
            "grip_radial_segments",
            _MIN_RADIAL_SEGMENTS,
        ),
        _require_whole(
            _setting(document, "grip_axial_segments"),
            "grip_axial_segments",
            _MIN_AXIAL_SEGMENTS,
        ),
    )


@dataclass(frozen=True)
class GripRenderMeshConfig:
    """How finely to draw the grip, and where the hand holds it.

    Neither count carries a default: :func:`load_grip_render_mesh_config` takes
    both from ``hand_visual_quality.json`` (#15185) and a caller that builds one
    by hand has to say what it drew. A default here would be a second grip
    definition the settings could not switch.
    """

    grip_radius_m: float
    below_butt_m: float
    radial_segments: int
    axial_segments: int

    def __post_init__(self) -> None:
        """Fail closed on an unusable dimension or tessellation."""
        if _require_finite(self.grip_radius_m, "grip_radius_m") <= 0.0:
            raise ValueError("grip_radius_m must be a positive radius (m)")
        if _require_finite(self.below_butt_m, "below_butt_m") < 0.0:
            raise ValueError("below_butt_m is a station (m) below the grip crown")
        _require_whole(self.radial_segments, "radial_segments", _MIN_RADIAL_SEGMENTS)
        _require_whole(self.axial_segments, "axial_segments", _MIN_AXIAL_SEGMENTS)


def load_grip_render_mesh_config(
    below_butt_m: float,
    grip_radius_m: float | None = None,
    *,
    quality: Mapping[str, Any] | None = None,
) -> GripRenderMeshConfig:
    """The grip of ``scripts/config``, drawn at the tessellation it asks for.

    The radius comes from ``grip_radius_m`` in ``hand_visual_quality.json``, the
    taper and butt cap from the ``golf_grip.json`` profile, and how finely to
    draw it from ``grip_radial_segments`` and ``grip_axial_segments`` beside the
    radius, so no drawn dimension is a source literal. A missing or unusable
    tessellation key is refused by name before a mesh is built.
    ``grip_radius_m`` covers a club under a hand solved on another radius.
    """
    quality_doc = quality
    if quality_doc is None:
        quality_doc = _read_settings("hand_visual_quality.json")
    radial_segments, axial_segments = _grip_tessellation(quality_doc)
    radius_m = grip_radius_m
    if radius_m is None:
        radius_m = _setting(quality_doc, "grip_radius_m")
    return GripRenderMeshConfig(
        grip_radius_m=radius_m,
        below_butt_m=below_butt_m,
        radial_segments=radial_segments,
        axial_segments=axial_segments,
    )


@dataclass(frozen=True)
class GripRenderMesh:
    """A closed grip in one hand's build frame, ready for the renderer."""

    vertices_m: Array  # (V, 3) float64, hand frame
    vertex_normals: Array  # (V, 3) unit, outward from the grip axis
    triangle_indices: NDArray[np.int32]  # (F, 3) outward-wound
    radius_offset_m: float  # anchor that put grip_radius_m at the origin
    cap_edge_m: float  # where the cap's edge sits below the hand origin
    mouth_radius_m: float  # the grip's radius where the shaft starts


def analytical_grip_sdf(
    profile: TaperedGripProfile, cfg: GripRenderMeshConfig
) -> Callable[[Array], Array]:
    """The solver's distance function for ``cfg``: ``posing``, never a second grip."""
    return tapered_grip_obstacle(profile, cfg.grip_radius_m, cfg.below_butt_m)


def _outward_vertex_normals(
    verts: Array, profile: TaperedGripProfile, cap_edge_m: float
) -> Array:
    """Unit normals of the shared surface, axial on the two closure discs.

    :func:`tapered_grip_gradient` is the gradient of the obstacle's own surface, so
    the renderer shades the grip the skin was pressed against. It is defined in the
    profile frame, so ``verts`` (hand frame) are mirrored into it and the normal's
    axial component mirrored back. It points nowhere on the two axis vertices,
    which close the mouth and crown flat.
    """
    ring = np.hypot(verts[:, 0], verts[:, 1]) > 0.0
    if int(np.count_nonzero(~ring)) != 2:
        raise ValueError("the grip mesh must close at both ends of the axis")
    normals = np.zeros_like(verts)
    station = verts[ring].copy()
    station[:, 2] = -station[:, 2] - cap_edge_m
    normals[ring] = tapered_grip_gradient(station, profile)
    normals[ring, 2] *= -1.0
    centre_m = float(verts[:, 2].mean())
    for row in np.flatnonzero(~ring):
        normals[row] = (0.0, 0.0, math.copysign(1.0, verts[row, 2] - centre_m))
    return normals


def build_tapered_grip_render_mesh(
    profile: TaperedGripProfile, cfg: GripRenderMeshConfig
) -> GripRenderMesh:
    """The mesh of ``profile``'s grip, in the hand's build frame.

    Reuses :func:`build_tapered_grip_mesh`, whose vertices ``posing`` measures
    penetration against, so the renderer gains normals and an ``int32`` index buffer
    without gaining a second grip. Precondition: ``cfg`` valid, its station on it.
    """
    cap_edge_m, offset_m = hand_frame_anchor(
        profile, cfg.grip_radius_m, cfg.below_butt_m
    )
    verts, faces = build_tapered_grip_mesh(
        profile,
        radial_segments=cfg.radial_segments,
        axial_segments=cfg.axial_segments,
        radius_offset_m=offset_m,
    )
    if not np.isfinite(verts).all():
        raise ValueError("the shared grip builder returned a non-finite vertex")
    # The profile runs toward the head in -z and the hand frame in +z. Mirroring
    # the axis turns the winding, so the faces are reversed to stay outward.
    handed = np.array(verts, dtype=np.float64, copy=True)
    handed[:, 2] = -handed[:, 2] - cap_edge_m
    mouth_m = float(tapered_grip_radius(-profile.length_m, profile)) + offset_m
    return GripRenderMesh(
        vertices_m=handed,
        vertex_normals=_outward_vertex_normals(handed, profile, cap_edge_m),
        triangle_indices=np.ascontiguousarray(faces[:, ::-1], dtype=np.int32),
        radius_offset_m=float(offset_m),
        cap_edge_m=float(cap_edge_m),
        mouth_radius_m=mouth_m,
    )


def verify_mesh_sdf_parity(
    mesh: GripRenderMesh,
    profile: TaperedGripProfile,
    cfg: GripRenderMeshConfig,
    *,
    tol_m: float | None = None,
) -> float:
    """Worst distance of a surface vertex from the grip the solver closes on.

    Recomputes from ``mesh`` and :func:`analytical_grip_sdf`, so a recorded verdict
    cannot stand in for the measurement, and scales its default tolerance to 1e-9 of
    the drawn height instead of a fixed micrometre. Postcondition: the residual is
    within ``tol_m`` and the shell is watertight, outward and manifold — else
    ``ValueError`` names the gate that caught the mesh.
    """
    verts = mesh.vertices_m
    if not np.isfinite(verts).all():
        raise ValueError("the mesh has a non-finite vertex")
    ring = np.hypot(verts[:, 0], verts[:, 1]) > 0.0
    if not ring.any() or int(np.count_nonzero(~ring)) != 2:
        raise ValueError("the mesh needs surface vertices and two closures")
    phi = np.asarray(analytical_grip_sdf(profile, cfg)(verts), dtype=np.float64)
    limit_m = _PARITY_SLACK * float(verts[:, 2].max() - verts[:, 2].min())
    if tol_m is not None:
        limit_m = _require_finite(tol_m, "tol_m")
        if limit_m <= 0.0:
            raise ValueError("tol_m must be a positive distance (m)")

    half = np.asarray(mesh.triangle_indices, dtype=np.int64)
    half = np.concatenate([half[:, [0, 1]], half[:, [1, 2]], half[:, [2, 0]]])
    keys = half[:, 0] * len(verts) + half[:, 1]
    twins = half[:, 1] * len(verts) + half[:, 0]
    untwinned = int(np.count_nonzero(~np.isin(keys, twins)))
    edges = int(len(np.unique(np.sort(half, axis=1), axis=0)))
    chi = len(verts) - edges + len(mesh.triangle_indices)
    tri = verts[mesh.triangle_indices]
    side = np.cross(tri[:, 1], tri[:, 2])
    volume = float(np.einsum("ij,ij->i", tri[:, 0], side).sum() / 6.0)
    worst_m = float(np.abs(phi[ring]).max())
    # The obstacle distance is radial only, so it reads any on-axis point as
    # inside; the closures are bounded by their stations along the axis instead.
    cap_edge_m, _ = hand_frame_anchor(profile, cfg.grip_radius_m, cfg.below_butt_m)
    stations_m = np.array([-cfg.below_butt_m, profile.length_m - cap_edge_m])
    closure_m = float(np.abs(np.sort(verts[~ring, 2]) - stations_m).max())
    off_shape = worst_m > limit_m or closure_m > limit_m or untwinned or chi != 2
    if off_shape or volume <= 0.0:
        raise ValueError(
            f"the drawn grip is not the grip the solver closes on: worst surface "
            f"{worst_m:.3e} m of {limit_m:.3e} m allowed, closure {closure_m:.3e} m off station, "
            f"{untwinned} untwinned half-edges, Euler characteristic {chi}, "
            f"volume {volume:.3e} m3"
        )
    return worst_m
