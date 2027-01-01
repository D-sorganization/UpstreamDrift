"""Canonical projection and vertex-normal math shared by rendering paths (#16692)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from src.shared.python.core.vector_math import row_euclidean_norm

DEGENERATE_NORMAL_NORM = 1.0e-12


def _finite_positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


def perspective_projection(
    fov_y_deg: float,
    aspect: float,
    near_plane: float,
    far_plane: float,
) -> np.ndarray:
    """Return the right-handed OpenGL-style ``(4, 4)`` float64 perspective matrix.

    ``@pre``: ``0 < fov_y_deg < 180``, ``aspect > 0`` and
    ``0 < near_plane < far_plane``, all finite. ``@post``: finite matrix.
    """
    fov = _finite_positive(fov_y_deg, "fov_y_deg")
    if fov >= 180.0:
        raise ValueError(f"fov_y_deg must be in (0, 180), got {fov_y_deg!r}")
    aspect_value = _finite_positive(aspect, "aspect")
    near = _finite_positive(near_plane, "near_plane")
    far = _finite_positive(far_plane, "far_plane")
    if near >= far:
        raise ValueError(
            f"planes require 0 < near_plane < far_plane, got {near!r}, {far!r}"
        )
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    matrix: np.ndarray = np.zeros((4, 4), dtype=np.float64)
    matrix[0, 0] = f / aspect_value
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = 2.0 * far * near / (near - far)
    matrix[3, 2] = -1.0
    if not np.all(np.isfinite(matrix)):
        raise ValueError("perspective projection produced non-finite entries")
    return matrix


def area_weighted_vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    degenerate_fallback: Sequence[float] | None = None,
) -> np.ndarray:
    """Return ``(N, 3)`` float64 area-weighted unit vertex normals.

    Vertices with accumulated norm below :data:`DEGENERATE_NORMAL_NORM` receive
    ``degenerate_fallback`` (default zero), never NaN/Inf. Callers validate shapes.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    face_index = np.asarray(faces, dtype=np.int64)
    triangles = verts[face_index]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros((verts.shape[0], 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, face_index[:, corner], face_normals)
    lengths = row_euclidean_norm(normals)
    valid = lengths >= DEGENERATE_NORMAL_NORM
    normals[valid] /= lengths[valid, None]
    fallback = (
        0.0
        if degenerate_fallback is None
        else np.asarray(degenerate_fallback, dtype=np.float64)
    )
    normals[~valid] = fallback
    return normals
