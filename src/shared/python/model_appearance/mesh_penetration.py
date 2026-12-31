"""Triangle-surface distances for appearance diagnostics, in mesh length units.

Negative distances denote the interior of a closed, consistently wound surface.
Containment uses the absolute solid-angle winding number; distance uses the
nearest triangle face or edge, never the nearest vertex or a convex hull.
This diagnoses visual meshes, not the separate physical contact capsules.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.geometry import Mesh

# Points handled together; bounds the (points, triangles) work arrays.
_BATCH = 64
# Slack, in proportion, that keeps rounding from dropping the nearest triangle.
_NEAR_SLACK = 1e-9


def signed_mesh_distances(
    points: NDArray[np.float64], mesh: Mesh
) -> NDArray[np.float64]:
    """Return one signed distance per finite point; refuse open/degenerate meshes.

    Work is bounded to ``_BATCH`` points against the triangles at a time, and
    exact distances are measured only to the triangles that can be nearest. A
    global reversal of all faces preserves the result. Mixed face winding is
    refused.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be a finite (N, 3) array")
    vertices, faces = (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces),
    )
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("mesh must contain finite vertices and indexed triangles")
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    ordered = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(
        ordered, axis=0, return_inverse=True, return_counts=True
    )
    balance = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    if np.any(counts != 2) or np.any(balance):
        raise ValueError("mesh must be closed with consistent triangle winding")
    triangles = vertices[faces]
    ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normal = np.asarray(np.cross(ab, ac), dtype=np.float64)
    norm2 = np.einsum("ij,ij->i", normal, normal)
    if np.any(norm2 <= 0):
        raise ValueError("mesh must not contain degenerate triangles")
    centre = triangles.mean(axis=1)
    radius = np.linalg.norm(triangles - centre[:, None], axis=2).max(axis=1)
    result = np.empty(len(points))
    for first in range(0, len(points), _BATCH):
        batch = points[first : first + _BATCH]
        corner = np.linalg.norm(batch[:, None] - vertices, axis=2)[:, faces]
        inside = _inside(batch, corner, triangles, normal)
        # A triangle is no nearer than its bounding sphere, and the surface is
        # no farther than its nearest corner.
        nearest = np.linalg.norm(batch[:, None] - centre, axis=2) - radius
        reach = corner.min(axis=(1, 2)) + _NEAR_SLACK * (
            radius.max() + corner.max(axis=(1, 2))
        )
        # Every point keeps a pair: the triangle with its nearest corner.
        point, near = np.nonzero(nearest <= reach[:, None])
        distance2 = _triangle_distances2(
            batch[point], triangles[near], normal[near], norm2[near]
        )
        starts = np.searchsorted(point, np.arange(len(batch)))
        distance = np.sqrt(np.minimum.reduceat(distance2, starts))
        result[first : first + _BATCH] = np.where(inside, -distance, distance)
    return result


def _inside(
    points: NDArray[np.float64],
    corner: NDArray[np.float64],
    triangles: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Whether the triangles wind round each point, by their solid angles.

    ``corner`` holds each point's distances to each triangle's corners. With
    ``a, b, c`` the corners from the point, ``a . (b x c)`` is ``a . normal``
    and ``2 a . b`` is ``|a|^2 + |b|^2 - |a - b|^2``.
    """
    numerator = np.einsum("ij,ij->i", triangles[:, 0], normal) - points @ normal.T
    square = corner * corner
    denominator = corner.prod(axis=2)
    for i, j, other in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        edge = triangles[:, i] - triangles[:, j]
        edge2 = np.einsum("ij,ij->i", edge, edge)
        dot = 0.5 * (square[:, :, i] + square[:, :, j] - edge2)
        denominator += dot * corner[:, :, other]
    angle = 2.0 * np.arctan2(numerator, denominator).sum(axis=1)
    return np.asarray(np.abs(angle) > 2.0 * np.pi)


def _triangle_distances2(
    points: NDArray[np.float64],
    triangles: NDArray[np.float64],
    normal: NDArray[np.float64],
    norm2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the squared distance from each point to the triangle in its row."""
    relative = points - triangles[:, 0]
    height = np.einsum("ij,ij->i", relative, normal)
    projected = points - normal * (height / norm2)[:, None]
    on_face = np.ones(len(triangles), dtype=bool)
    edge_distance2 = np.full(len(triangles), np.inf)
    for start_index, end_index in ((0, 1), (1, 2), (2, 0)):
        start, end = triangles[:, start_index], triangles[:, end_index]
        edge = end - start
        side = np.einsum("ij,ij->i", np.cross(edge, projected - start), normal)
        on_face &= side >= 0
        fraction = np.clip(
            np.einsum("ij,ij->i", points - start, edge)
            / np.einsum("ij,ij->i", edge, edge),
            0,
            1,
        )
        delta = points - (start + fraction[:, None] * edge)
        edge_distance2 = np.minimum(edge_distance2, np.einsum("ij,ij->i", delta, delta))
    return np.where(on_face, height * height / norm2, edge_distance2)
