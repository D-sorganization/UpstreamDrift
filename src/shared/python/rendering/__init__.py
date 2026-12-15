"""Headless vs interactive viewport rendering parity contracts (#16692).

Public façade for the rendering seam: camera frustum parity and NaN-free mesh
vertex-normal sanitisation live in :mod:`viewport_parity`; canonical projection
and vertex-normal math lives in :mod:`geometry`.
"""

from __future__ import annotations

from src.shared.python.rendering.viewport_parity import (
    CameraFrustumSpec,
    RenderingParityError,
    sanitize_mesh_vertex_normals,
    verify_camera_frustum_parity,
)

__all__ = [
    "CameraFrustumSpec",
    "RenderingParityError",
    "sanitize_mesh_vertex_normals",
    "verify_camera_frustum_parity",
]
