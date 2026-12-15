"""Viewport parity contracts for headless-offscreen vs interactive rendering (#16692).

Slice 1 of the Graphics, Shapes & Rendering audit plan: camera frustum/aspect
parity and mesh vertex-normal sanitisation. ``python -O``-safe DbC guards.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.rendering.geometry import (
    area_weighted_vertex_normals,
    perspective_projection,
)

MIN_VIEWPORT_DIM_PX = 64
MIN_ASPECT = 0.1
MAX_ASPECT = 10.0
MAX_FAR_NEAR_RATIO = 1.0e6
_FALLBACK_NORMAL = (0.0, 0.0, 1.0)


class RenderingParityError(ValueError):
    """A headless/interactive rendering-parity contract was violated."""


def _reject_bool(value: Any, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a bool")


def _require_int(value: Any, name: str) -> int:
    _reject_bool(value, name)
    if not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_finite_float(value: Any, name: str) -> float:
    _reject_bool(value, name)
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RenderingParityError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class CameraFrustumSpec:
    """Pinhole perspective frustum shared by headless and interactive viewports.

    ``@pre``: dims non-bool ints >= 64; ``fov_y_deg`` in (0, 180); finite
    ``0 < near_plane < far_plane`` with ratio <= 1e6; aspect in [0.1, 10.0].
    """

    width_px: int
    height_px: int
    fov_y_deg: float
    near_plane: float
    far_plane: float

    def __post_init__(self) -> None:
        for name in ("width_px", "height_px"):
            dim = _require_int(getattr(self, name), name)
            if dim < MIN_VIEWPORT_DIM_PX:
                raise RenderingParityError(f"{name} < {MIN_VIEWPORT_DIM_PX}: {dim}")
            object.__setattr__(self, name, dim)
        fov = _require_finite_float(self.fov_y_deg, "fov_y_deg")
        near = _require_finite_float(self.near_plane, "near_plane")
        far = _require_finite_float(self.far_plane, "far_plane")
        try:  # FOV/plane preconditions are owned by the canonical helper (DRY).
            perspective_projection(fov, self.aspect, near, far)
        except ValueError as exc:
            raise RenderingParityError(str(exc)) from exc
        if far / near > MAX_FAR_NEAR_RATIO:
            raise RenderingParityError(
                f"far/near {far / near:.3e} exceeds {MAX_FAR_NEAR_RATIO:g}"
            )
        if not MIN_ASPECT <= self.aspect <= MAX_ASPECT:
            raise RenderingParityError(
                f"aspect must be in [{MIN_ASPECT}, {MAX_ASPECT}], got {self.aspect:.4f}"
            )

    @property
    def aspect(self) -> float:
        """Horizontal over vertical extent, ``width_px / height_px``."""
        return self.width_px / self.height_px

    @property
    def fov_x_rad(self) -> float:
        """Horizontal field of view in radians for the stored aspect ratio."""
        half_y = math.tan(math.radians(self.fov_y_deg) / 2.0)
        return 2.0 * math.atan(half_y * self.aspect)

    @property
    def projection_matrix(self) -> np.ndarray:
        """Right-handed OpenGL-style (4, 4) float64 perspective matrix."""
        return perspective_projection(
            self.fov_y_deg, self.aspect, self.near_plane, self.far_plane
        )


def verify_camera_frustum_parity(
    headless: CameraFrustumSpec,
    interactive: CameraFrustumSpec,
    *,
    rel_tol: float = 1.0e-6,
) -> None:
    """Fail closed unless both viewport paths agree on frustum and projection.

    ``@pre``: specs are :class:`CameraFrustumSpec`; ``rel_tol`` finite positive
    real. ``@post``: pixel extents match or aspect agrees within ``rel_tol``;
    FOV/planes within ``rel_tol``; matrices element-wise within ``10 * rel_tol``.
    """
    for name, spec in (("headless", headless), ("interactive", interactive)):
        if not isinstance(spec, CameraFrustumSpec):
            raise TypeError(f"{name} must be CameraFrustumSpec: {type(spec).__name__}")
    _reject_bool(rel_tol, "rel_tol")
    if not isinstance(rel_tol, numbers.Real):
        raise TypeError(f"rel_tol must be a real number, got {type(rel_tol).__name__}")
    tol = float(rel_tol)
    if not math.isfinite(tol) or tol <= 0.0:
        raise RenderingParityError(f"rel_tol must be finite > 0, got {rel_tol!r}")

    if (headless.width_px, headless.height_px) != (
        interactive.width_px,
        interactive.height_px,
    ) and not math.isclose(
        headless.aspect, interactive.aspect, rel_tol=tol, abs_tol=0.0
    ):
        raise RenderingParityError(
            f"viewport aspect mismatch: headless {headless.width_px}x"
            f"{headless.height_px} vs interactive {interactive.width_px}x"
            f"{interactive.height_px}"
        )
    for field_name in ("fov_y_deg", "near_plane", "far_plane"):
        h_value = float(getattr(headless, field_name))
        i_value = float(getattr(interactive, field_name))
        if not math.isclose(h_value, i_value, rel_tol=tol, abs_tol=0.0):
            raise RenderingParityError(f"{field_name}: {h_value!r} vs {i_value!r}")
    h_matrix = headless.projection_matrix
    i_matrix = interactive.projection_matrix
    if not np.allclose(h_matrix, i_matrix, rtol=10.0 * tol, atol=0.0):
        matrix_diff = float(np.max(np.abs(h_matrix - i_matrix)))
        raise RenderingParityError(
            f"projection matrices differ by {matrix_diff:.3e} (rtol {10.0 * tol:.3e})"
        )


def sanitize_mesh_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return unit area-weighted float64 vertex normals, never NaN/Inf.

    ``@pre``: finite ``(N, 3)`` vertices (``N >= 3``), integer ``(M, 3)`` faces
    (``M >= 1``, in range). ``@post``: finite unit ``(N, 3)`` rows; degenerate
    vertices (norm < 1e-12) get deterministic fallback ``(0.0, 0.0, 1.0)``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise RenderingParityError(f"bad vertices shape {verts.shape}")
    if not np.all(np.isfinite(verts)):
        raise RenderingParityError("vertices contain non-finite entries")

    try:
        face_index = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise RenderingParityError(f"faces must be numeric indices: {exc}") from exc
    if not np.issubdtype(face_index.dtype, np.integer):
        raise RenderingParityError(f"faces need int dtype, got {face_index.dtype}")
    face_index = face_index.astype(np.int64, copy=False)
    if face_index.ndim != 2 or face_index.shape[1] != 3 or face_index.shape[0] < 1:
        raise RenderingParityError(f"bad faces shape {face_index.shape}")
    if face_index.min() < 0 or face_index.max() >= verts.shape[0]:
        raise RenderingParityError("faces contain out-of-range vertex indices")

    normals = area_weighted_vertex_normals(
        verts, face_index, degenerate_fallback=_FALLBACK_NORMAL
    )

    if not np.all(np.isfinite(normals)):
        raise RenderingParityError("vertex normals not finite")
    return normals
