"""Viewport parity contracts for headless-offscreen vs interactive rendering (#16692).

Slice 1 of the Graphics, Shapes & Rendering audit plan: camera frustum/aspect
parity and NaN-free mesh vertex-normal sanitisation. Both rendering paths must
satisfy these contracts before frame comparisons are meaningful; consumers are
the headless offscreen capture tiles and the interactive viewport (Slice 2 adds
the PBR-factor and 5-keyframe gates on top of this module).

All contracts are ``python -O``-safe: explicit ``if ...: raise ...`` guards,
never bare ``assert``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "MAX_ASPECT",
    "MAX_FAR_NEAR_RATIO",
    "MIN_ASPECT",
    "MIN_VIEWPORT_DIM_PX",
    "CameraFrustumSpec",
    "RenderingParityError",
    "sanitize_mesh_vertex_normals",
    "verify_camera_frustum_parity",
]

MIN_VIEWPORT_DIM_PX = 64
MIN_ASPECT = 0.1
MAX_ASPECT = 10.0
MAX_FAR_NEAR_RATIO = 1.0e6
_DEGENERATE_NORMAL_NORM = 1.0e-12
_FALLBACK_NORMAL = (0.0, 0.0, 1.0)


class RenderingParityError(ValueError):
    """A headless/interactive rendering-parity contract was violated."""


def _reject_bool(value: Any, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a bool")


def _require_int(value: Any, name: str) -> int:
    _reject_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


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
    """Pinhole perspective frustum shared by the headless and interactive viewports.

    ``@pre``: ``width_px``/``height_px`` are non-bool ints ``>= 64``;
    ``fov_y_deg`` is finite non-bool in ``(0.0, 180.0)``; ``near_plane`` and
    ``far_plane`` are finite non-bool with ``0 < near_plane < far_plane`` and
    ``far_plane / near_plane <= 1e6``. ``@post``: ``aspect`` lies in
    ``[0.1, 10.0]`` and every derived value is finite.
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
                raise RenderingParityError(
                    f"{name} must be >= {MIN_VIEWPORT_DIM_PX}, got {dim}"
                )
        fov = _require_finite_float(self.fov_y_deg, "fov_y_deg")
        if not 0.0 < fov < 180.0:
            raise RenderingParityError(
                f"fov_y_deg must be in (0.0, 180.0), got {fov!r}"
            )
        near = _require_finite_float(self.near_plane, "near_plane")
        far = _require_finite_float(self.far_plane, "far_plane")
        if not 0.0 < near < far:
            raise RenderingParityError(
                f"planes require 0 < near_plane < far_plane, got {near!r}, {far!r}"
            )
        if far / near > MAX_FAR_NEAR_RATIO:
            raise RenderingParityError(
                f"far_plane/near_plane must be <= {MAX_FAR_NEAR_RATIO:g}, "
                f"got {far / near:.3e}"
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
        f = 1.0 / math.tan(math.radians(self.fov_y_deg) / 2.0)
        near, far = self.near_plane, self.far_plane
        return np.array(
            [
                [f / self.aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [
                    0.0,
                    0.0,
                    (far + near) / (near - far),
                    2.0 * far * near / (near - far),
                ],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )


def verify_camera_frustum_parity(
    headless: CameraFrustumSpec,
    interactive: CameraFrustumSpec,
    *,
    rel_tol: float = 1.0e-6,
) -> None:
    """Fail closed unless both viewport paths agree on frustum and projection.

    ``@pre``: both arguments are :class:`CameraFrustumSpec`; ``rel_tol`` is a
    finite positive float. ``@post``: either the pixel extents match exactly or
    the aspect ratios agree within ``rel_tol``; ``fov_y_deg``, ``near_plane``
    and ``far_plane`` agree within ``rel_tol``; and the projection matrices
    agree element-wise within ``10 * rel_tol``.
    """
    for name, spec in (("headless", headless), ("interactive", interactive)):
        if not isinstance(spec, CameraFrustumSpec):
            raise TypeError(
                f"{name} must be a CameraFrustumSpec, got {type(spec).__name__}"
            )
    _reject_bool(rel_tol, "rel_tol")
    if (
        not isinstance(rel_tol, (int, float))
        or not math.isfinite(rel_tol)
        or rel_tol <= 0.0
    ):
        raise TypeError(f"rel_tol must be a finite positive real, got {rel_tol!r}")

    if (headless.width_px, headless.height_px) != (
        interactive.width_px,
        interactive.height_px,
    ) and abs(headless.aspect - interactive.aspect) > rel_tol:
        raise RenderingParityError(
            f"viewport aspect mismatch: headless {headless.width_px}x"
            f"{headless.height_px} vs interactive {interactive.width_px}x"
            f"{interactive.height_px}"
        )
    for field_name in ("fov_y_deg", "near_plane", "far_plane"):
        h_value = float(getattr(headless, field_name))
        i_value = float(getattr(interactive, field_name))
        if abs(h_value - i_value) > rel_tol:
            raise RenderingParityError(
                f"{field_name} mismatch: headless {h_value!r} vs "
                f"interactive {i_value!r}"
            )
    matrix_diff = float(
        np.max(np.abs(headless.projection_matrix - interactive.projection_matrix))
    )
    if matrix_diff > 10.0 * rel_tol:
        raise RenderingParityError(
            f"projection matrices differ by {matrix_diff:.3e} > {10.0 * rel_tol:.3e}"
        )


def sanitize_mesh_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return unit, area-weighted float64 vertex normals, never NaN/Inf.

    ``@pre``: ``vertices`` is ``(N, 3)`` finite float data with ``N >= 3``;
    ``faces`` is ``(M, 3)`` integer indices with ``M >= 1`` and
    ``0 <= faces < N``. ``@post``: result is ``(N, 3)``, all-finite, every row
    is unit length within ``1e-6``; a vertex whose accumulated normal is
    degenerate (norm ``< 1e-12``, e.g. only referenced by zero-area triangles)
    receives the deterministic fallback ``(0.0, 0.0, 1.0)``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise RenderingParityError(
            f"vertices must be (N, 3) with N >= 3, got shape {verts.shape}"
        )
    if not np.all(np.isfinite(verts)):
        raise RenderingParityError("vertices contain non-finite entries")

    try:
        face_index = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise RenderingParityError(f"faces must be numeric indices: {exc}") from exc
    if not np.issubdtype(face_index.dtype, np.integer):
        raise RenderingParityError(
            f"faces must have an integer dtype, got {face_index.dtype}"
        )
    face_index = face_index.astype(np.int64, copy=False)
    if face_index.ndim != 2 or face_index.shape[1] != 3 or face_index.shape[0] < 1:
        raise RenderingParityError(
            f"faces must be (M, 3) with M >= 1, got shape {face_index.shape}"
        )
    if face_index.min() < 0 or face_index.max() >= verts.shape[0]:
        raise RenderingParityError("faces contain out-of-range vertex indices")

    triangles = verts[face_index]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros((verts.shape[0], 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, face_index[:, corner], face_normals)

    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths >= _DEGENERATE_NORMAL_NORM
    normals[valid] /= lengths[valid, None]
    normals[~valid] = _FALLBACK_NORMAL

    if not np.all(np.isfinite(normals)):
        raise RenderingParityError(
            "vertex normal accumulation produced non-finite values"
        )
    return normals
