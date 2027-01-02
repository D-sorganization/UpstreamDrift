"""Numpy triangle meshes and the one ring transform shared by every view."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .style import RGB, tube_radius

Array = NDArray[np.float64]
TOOTH = 1.15


@dataclass(frozen=True)
class Mesh:
    """World-metre triangles. ``role`` tells a renderer how to draw them."""

    vertices: Array
    faces: NDArray[np.int64]
    color: RGB
    opacity: float = 1.0
    role: str = "ring"


def unit(vector: ArrayLike) -> Array:
    """Normalise a finite, non-zero 3-vector."""
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("direction must be a finite non-zero 3-vector")
    return value / norm


def circle(
    centre: ArrayLike, axis: ArrayLike, radius: float, angles: ArrayLike
) -> Array:
    """Points at ``angles``, counter-clockwise about ``axis`` (right-hand rule)."""
    normal = unit(axis)
    helper = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    first = unit(np.cross(normal, helper))
    second = np.cross(normal, first)
    a = np.asarray(angles, dtype=float)[:, None]
    return np.asarray(centre, dtype=float) + radius * (
        np.cos(a) * first + np.sin(a) * second
    )


def _bands(rows: int, cols: int, closed: bool) -> NDArray[np.int64]:
    faces = []
    for i in range(rows if closed else rows - 1):
        for j in range(cols):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            c = ((i + 1) % rows) * cols + j
            d = ((i + 1) % rows) * cols + (j + 1) % cols
            faces += [(a, c, b), (b, c, d)]
    return np.array(faces, dtype=np.int64)


def tube(
    points: ArrayLike,
    radius: float,
    color: RGB,
    *,
    closed: bool = False,
    opacity: float = 1.0,
    role: str = "line",
    sides: int = 12,
) -> Mesh:
    """Sweep a circle of ``radius`` along a polyline without repeated points."""
    path = np.asarray(points, dtype=float)
    ahead = np.roll(path, -1, axis=0) - path
    behind = path - np.roll(path, 1, axis=0)
    if not closed:
        ahead[-1], behind[0] = 0.0, 0.0
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)[:, None]
    tangents = [unit(t) for t in ahead + behind]
    # Carry one cross-section frame along the path so the surface never twists.
    normal = circle((0, 0, 0), tangents[0], 1.0, [0.0])[0]
    rings = []
    for point, tangent in zip(path, tangents, strict=True):
        normal = unit(normal - tangent * (normal @ tangent))
        second = np.cross(tangent, normal)
        rings.append(
            point + radius * (np.cos(angles) * normal + np.sin(angles) * second)
        )
    return Mesh(
        np.vstack(rings), _bands(len(path), sides, closed), color, opacity, role
    )


_sweep = tube


def cone(
    base: ArrayLike,
    tip: ArrayLike,
    radius: float,
    color: RGB,
    *,
    opacity: float = 1.0,
    role: str = "arrow",
) -> Mesh:
    """Closed arrow head from ``base`` to ``tip``."""
    start, end = np.asarray(base, float), np.asarray(tip, float)
    rim = circle(start, end - start, radius, np.linspace(0, 2 * np.pi, 16, False))
    faces = []
    for i in range(16):
        faces += [(i, (i + 1) % 16, 16), ((i + 1) % 16, i, 17)]
    return Mesh(np.vstack([rim, end, start]), np.array(faces), color, opacity, role)


def arrow(
    start: ArrayLike,
    end: ArrayLike,
    radius: float,
    color: RGB,
    *,
    opacity: float = 1.0,
    role: str = "arrow",
) -> list[Mesh]:
    """Shaft and head; the head is the last mesh and ends exactly at ``end``."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = float(np.linalg.norm(b - a))
    neck = b - unit(b - a) * min(4 * radius, 0.5 * length)
    return [
        tube([a, neck], radius, color, opacity=opacity, role=role),
        cone(neck, b, 2.2 * radius, color, opacity=opacity, role=role),
    ]


def _gear(
    centre: ArrayLike,
    axis: ArrayLike,
    radius: float,
    color: RGB,
    phase: float,
    teeth: int,
    opacity: float,
) -> Mesh:
    angles = phase + np.linspace(0, 2 * np.pi, 4 * teeth, endpoint=False)
    radii = radius * np.where(np.arange(4 * teeth) % 4 < 2, 1.0, TOOTH)
    middle = np.asarray(centre, float)
    half = unit(axis) * max(0.08 * radius, 0.008)
    rim = middle + (circle((0, 0, 0), axis, 1.0, angles) * radii[:, None])
    # A hub hole keeps the axis arrow visible through the disc.
    hub = circle(middle, axis, 0.35 * radius, angles)
    loops = [rim - half, rim + half, hub + half, hub - half]
    return Mesh(np.vstack(loops), _bands(4, len(angles), True), color, opacity, "ring")


def ring_mesh(
    centre: ArrayLike,
    axis: ArrayLike,
    radius: float,
    colour: RGB,
    phase: float,
    *,
    tube: float | None = None,
    teeth: int = 0,
    opacity: float = 1.0,
) -> Mesh:
    """The ring transform for torus, tornado and (``teeth > 0``) gears.

    Raises ``ValueError`` for a zero axis or non-positive radius. Teeth show the
    turning direction only, never meshing or a ratio.
    """
    if not radius > 0:
        raise ValueError("radius must be positive")
    if teeth:
        return _gear(centre, axis, radius, colour, phase, teeth, opacity)
    angles = phase + np.linspace(0, 2 * np.pi, 72, endpoint=False)
    thickness = tube_radius(radius) if tube is None else tube
    return _sweep(
        circle(centre, axis, radius, angles),
        thickness,
        colour,
        closed=True,
        opacity=opacity,
        role="ring",
    )
