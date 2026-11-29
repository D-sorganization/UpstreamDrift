"""Swing-plane geometry as renderer-neutral scene glyphs (#16057).

Turns a fitted swing plane into the primitives the 3D renderers already draw:
a closed quad for the Functional Swing Plane, a flattened ellipsoid for an
Instantaneous Swing Plane, and rails joining successive ISP quads into a
ribbon. Pure geometry — no engine SDK and no plotting backend, so the MuJoCo,
Meshcat and matplotlib renderers all consume the same records.

A plane record is anything exposing ``origin_m``, ``normal``, ``in_plane_x``
and ``in_plane_y`` (e.g. ``biomechanics.swing_planes_quiver.SwingPlaneResult``).
The frame is checked rather than repaired: a plane whose declared axes are not
a right-handed orthonormal triple is refused, never silently mirrored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.shared.python.force_overlay.capacity_glyphs import LineSegmentGlyph
from src.shared.python.force_overlay.glyphs import EllipsoidGlyph

__all__ = [
    "SwingPlaneLook",
    "plane_corners",
    "plane_disc",
    "plane_frame",
    "plane_quad_segments",
    "plane_ribbon",
    "swing_plane_glyphs",
]

_ORTHOGONAL_TOL = 1e-6
Vec3 = tuple[float, float, float]
Rgba = tuple[float, float, float, float]


@dataclass(frozen=True)
class SwingPlaneLook:
    """Sizes and colours of the swing-plane overlays.

    ``quad_half_size_m`` is the half-side of the drawn plane, so a corner sits
    ``quad_half_size_m * sqrt(2)`` from the origin; ``disc_thickness_m`` is the
    semi-axis along the plane normal, which makes the disc a plane, not a ball.
    ``ribbon_stride`` skips ISP states so a dense rollout stays legible.

    Raises ``ValueError`` for a non-positive size, a stride below one or a
    colour that is not four floats in ``[0, 1]``.
    """

    quad_half_size_m: float = 0.45
    disc_radius_m: float = 0.16
    disc_thickness_m: float = 0.004
    line_width_m: float = 0.0025
    ribbon_stride: int = 1
    fsp_rgba: Rgba = (1.0, 0.533, 0.267, 0.95)
    isp_rgba: Rgba = (0.267, 0.533, 1.0, 0.85)
    ribbon_rgba: Rgba = (0.267, 0.533, 1.0, 0.45)

    def __post_init__(self) -> None:
        for name in (
            "quad_half_size_m",
            "disc_radius_m",
            "disc_thickness_m",
            "line_width_m",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not isinstance(self.ribbon_stride, int) or self.ribbon_stride < 1:
            raise ValueError(
                f"ribbon_stride must be an integer >= 1, got {self.ribbon_stride!r}"
            )
        for name in ("fsp_rgba", "isp_rgba", "ribbon_rgba"):
            colour = tuple(getattr(self, name))
            if len(colour) != 4 or not all(
                isinstance(c, (int, float)) and 0.0 <= float(c) <= 1.0 for c in colour
            ):
                raise ValueError(f"{name} must be four numbers in [0, 1]")
            object.__setattr__(self, name, tuple(float(c) for c in colour))


def _vector(value: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a finite 3-vector")
    return arr


def plane_frame(plane: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(origin, axes)`` of ``plane``, ``axes`` holding the three axes as columns.

    Raises ``ValueError`` when the plane's frame is not a right-handed
    orthonormal triple about a finite origin.
    """
    origin = _vector(plane.origin_m, "origin_m")
    axes = np.column_stack(
        [
            _vector(getattr(plane, name), name)
            for name in ("in_plane_x", "in_plane_y", "normal")
        ]
    )
    if not np.allclose(axes.T @ axes, np.eye(3), atol=_ORTHOGONAL_TOL):
        raise ValueError("the plane axes must be an orthonormal triple")
    if float(np.linalg.det(axes)) < 0.0:
        raise ValueError("the plane axes must be right-handed (x cross y == normal)")
    return origin, axes


def plane_corners(plane: Any, half_size_m: float) -> np.ndarray:
    """The plane's four corners in ring order, ``half_size_m`` from each axis."""
    origin, axes = plane_frame(plane)
    signs_u = np.array([1.0, -1.0, -1.0, 1.0])
    signs_v = np.array([1.0, 1.0, -1.0, -1.0])
    return origin + half_size_m * (
        signs_u[:, None] * axes[:, 0] + signs_v[:, None] * axes[:, 1]
    )


def _xyz(values: Any) -> Vec3:
    """A fixed-length float triple, so the glyph records type-check."""
    arr = np.asarray(values, dtype=float)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _rgba(colour: Sequence[float]) -> Rgba:
    """A fixed-length float quad for a glyph colour."""
    arr = np.asarray(colour, dtype=float)
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def _edges(
    corners: np.ndarray, rgba: Rgba, width_m: float
) -> tuple[LineSegmentGlyph, ...]:
    return tuple(
        LineSegmentGlyph(
            start=_xyz(corners[i]),
            end=_xyz(corners[(i + 1) % len(corners)]),
            rgba=rgba,
            width_m=width_m,
        )
        for i in range(len(corners))
    )


def plane_quad_segments(
    plane: Any, rgba: Rgba, look: SwingPlaneLook
) -> tuple[LineSegmentGlyph, ...]:
    """The closed four-edge outline of ``plane``."""
    return _edges(
        plane_corners(plane, look.quad_half_size_m), _rgba(rgba), look.line_width_m
    )


def plane_ribbon(
    planes: Sequence[Any], rgba: Rgba, look: SwingPlaneLook
) -> tuple[LineSegmentGlyph, ...]:
    """Four rails joining the corners of successive ISP quads.

    States are taken every ``ribbon_stride``; a single plane draws no ribbon.
    """
    taken = [p for index, p in enumerate(planes) if index % look.ribbon_stride == 0]
    if len(taken) < 2:
        return ()
    rings = [plane_corners(p, look.quad_half_size_m) for p in taken]
    colour = _rgba(rgba)
    return tuple(
        LineSegmentGlyph(
            start=_xyz(rings[k][corner]),
            end=_xyz(rings[k + 1][corner]),
            rgba=colour,
            width_m=look.line_width_m,
        )
        for k in range(len(rings) - 1)
        for corner in range(4)
    )


def plane_disc(plane: Any, rgba: Rgba, look: SwingPlaneLook) -> EllipsoidGlyph:
    """``plane`` as a flattened ellipsoid: a disc lying in the plane."""
    origin, axes = plane_frame(plane)
    return EllipsoidGlyph(
        centre=_xyz(origin),
        axes=tuple(_xyz(row) for row in axes),
        radii=(look.disc_radius_m, look.disc_radius_m, look.disc_thickness_m),
        rgba=_rgba(rgba),
        label="swing_plane:isp_disc",
    )


def swing_plane_glyphs(
    fsp: Any, isp_planes: Sequence[Any], look: SwingPlaneLook
) -> tuple[tuple[LineSegmentGlyph, ...], tuple[EllipsoidGlyph, ...]]:
    """(``wires``, ``discs``) for one swing: the FSP quad, ISP discs and the ribbon.

    ``wires`` is the FSP outline followed by the ISP rails, so a renderer that
    draws them in order keeps the stable plane visually first.
    """
    wires = (
        *plane_quad_segments(fsp, look.fsp_rgba, look),
        *plane_ribbon(isp_planes, look.ribbon_rgba, look),
    )
    discs = tuple(plane_disc(plane, look.isp_rgba, look) for plane in isp_planes)
    return wires, discs
