"""Shape-basis transfer onto the canonical head landmarks (#16719).

NecroMatcher Phase 1 fits on UpstreamDrift's own head topology, but the CC0
MPFB2/MakeHuman shape and expression targets are written against another mesh.
This module carries such targets across once: every canonical landmark binds to
the closest point of the source's neutral surface, reads each target's
displacement there by barycentric interpolation, and is scaled by the boundary
authority of :func:`face_weights`. The result is an ordinary
:class:`~face_fit.FaceBasis`, so the multi-view fit needs no change.

Inputs are plain arrays exported out-of-process; no GPL/AGPL code, target file
or photograph is read here. The source neutral must already be aligned to the
canonical head-length frame of :mod:`head`. A landmark with authority further
than ``max_gap`` from the source surface is refused, which catches a wrong unit
or pose, but the closest point ignores surface normals: a landmark in a thin
fold (the lip line, a lid margin) can bind to its other side, so the caller
picks landmarks clear of those folds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.face_fit import (
    FaceBasis,
    _landmark_index,
    _matrix,
)
from src.shared.python.model_appearance.geometry import Array, Mesh
from src.shared.python.model_appearance.head_identity import (
    DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    IdentityBoundary,
    face_weights,
)

# About 5 mm on a 0.243 m head: a chosen alignment bound, not a measured one.
DEFAULT_MAX_GAP_HEAD_LENGTHS = 0.02


@dataclass(frozen=True)
class SurfaceBinding:
    """Closest source-surface point of each query, as one weighted triangle.

    ``vertices`` holds the (N, 3) source vertex indices, ``weights`` their
    barycentric weights (non-negative, summing to one) and ``gaps`` the distance
    from each query to its bound point.
    """

    vertices: NDArray[np.int64]
    weights: Array
    gaps: Array

    def interpolate(self, field: Array) -> Array:
        """A per-source-vertex (V, 3, K) field read at the bound points."""
        return np.einsum("nc,ncak->nak", self.weights, field[self.vertices])


def _edge_weights(tri: Array, point: Array, start: int) -> Array:
    """Weights of the closest point on each triangle's edge ``start``."""
    end = (start + 1) % 3
    edge = tri[:, end] - tri[:, start]
    length = np.einsum("ij,ij->i", edge, edge)
    along = np.einsum("ij,ij->i", point - tri[:, start], edge)
    # A collapsed edge has no direction; its start corner is the closest point.
    t = np.clip(along / np.where(length > 0.0, length, 1.0), 0.0, 1.0)
    out = np.zeros((len(tri), 3))
    out[:, start], out[:, end] = 1.0 - t, t
    return out


def _interior_weights(tri: Array, point: Array) -> Array:
    """Weights of the plane projection; NaN where it leaves the triangle."""
    u, v, w = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], point - tri[:, 0]
    normal = np.cross(u, v)
    area = np.einsum("ij,ij->i", normal, normal)
    safe = np.where(area > 0.0, area, 1.0)
    second = np.einsum("ij,ij->i", np.cross(w, v), normal) / safe
    third = np.einsum("ij,ij->i", np.cross(u, w), normal) / safe
    out = np.stack([1.0 - second - third, second, third], axis=1)
    out[(area <= 0.0) | (out < 0.0).any(axis=1)] = np.nan
    return out


def bind_to_surface(source: Mesh, points: object) -> SurfaceBinding:
    """Bind each (N, 3) point to the closest point of ``source``.

    Preconditions: finite vertices and points, at least one face, every face
    index in range. Postcondition: one finite binding per point, the lowest
    face index winning a tie, so the result is repeatable.
    """
    vertices = _matrix("source vertices", source.vertices, (-1, 3))
    queries = _matrix("query points", points, (-1, 3))
    faces = np.asarray(source.faces)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("source faces must be a non-empty in-range (F, 3) index")
    tri = vertices[faces]
    chosen = np.zeros((len(queries), 3), dtype=np.int64)
    weights = np.zeros((len(queries), 3))
    gaps = np.zeros(len(queries))
    for row in range(len(queries)):
        # Iterating an array of unknown rank yields scalars in the numpy stubs.
        point: Array = queries[row]
        options = np.stack(
            [_interior_weights(tri, point)]
            + [_edge_weights(tri, point, start) for start in range(3)],
            axis=1,
        )
        nearest = np.einsum("foc,fca->foa", options, tri)
        distance = np.linalg.norm(nearest - point, axis=2)
        face, option = np.unravel_index(np.nanargmin(distance), distance.shape)
        chosen[row] = faces[face]
        weights[row] = options[face, option]
        gaps[row] = distance[face, option]
    return SurfaceBinding(chosen, weights, gaps)


def transfer_face_basis(
    source: Mesh,
    identity_targets: object,
    expression_targets: object,
    bind: object,
    vertex_indices: object,
    *,
    boundary: IdentityBoundary = IdentityBoundary(),
    max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    max_gap: float = DEFAULT_MAX_GAP_HEAD_LENGTHS,
) -> FaceBasis:
    """Source shape targets as a masked fit basis on the canonical landmarks.

    ``source`` is the neutral source mesh in the canonical frame; the targets
    are (V, 3, K) displacements from it, one column per full slider, in head
    lengths. Preconditions: finite targets matching the source vertex count and
    every landmark with authority within ``max_gap`` of the source surface.
    Postcondition: a valid :class:`FaceBasis` whose sealed rows are zero; a
    column past ``max_shift`` is refused there, never silently rescaled.
    """
    if not math.isfinite(max_gap) or max_gap <= 0.0:
        raise ValueError("max_gap must be positive and finite")
    shape = (len(source.vertices), 3, -1)
    identity = _matrix("identity targets", identity_targets, shape)
    expression = _matrix("expression targets", expression_targets, shape)
    points = _matrix("head bind positions", bind, (-1, 3))
    index = _landmark_index(len(points), vertex_indices)
    weights = face_weights(points, boundary)[index]
    binding = bind_to_surface(source, points[index])
    worst = float(binding.gaps[weights > 0.0].max(initial=0.0))
    if worst > max_gap:
        raise ValueError(
            f"the source is not aligned to the canonical head: a landmark lies "
            f"{worst:.4f} head lengths off its surface (bound {max_gap})"
        )
    authority = weights[:, None, None]
    return FaceBasis(
        points,
        index,
        binding.interpolate(identity) * authority,
        binding.interpolate(expression) * authority,
        boundary,
        max_shift,
    )
