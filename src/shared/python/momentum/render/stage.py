"""Neutral-stage golfer renderer (world frame, Z up, metres) on PyVista.

Draws limbs plus any pre-built meshes supplied by the geometry and overlay
packages; it computes no physics and no glyph geometry of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image

from .layout import BACKGROUND, MAIN_WIDTH, VIEW_SIZE

Point = tuple[float, float, float]
_FLOOR = "#2a2f37"


@dataclass(frozen=True)
class Limb:
    """One body segment drawn as a capsule between two joint positions."""

    name: str
    start: Point
    end: Point
    radius_m: float
    colour: str
    opacity: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"opacity must be in [0, 1], got {self.opacity}")
        if not self.radius_m > 0.0:
            raise ValueError("radius_m must be positive")

    def with_opacity(self, opacity: float) -> Limb:
        """Return a copy at ``opacity`` (0 hides the segment)."""
        return replace(self, opacity=opacity)


@dataclass(frozen=True)
class Mesh:
    """A ready-made mesh (ring, arrow, oval, wheel) with its appearance."""

    data: Any
    colour: str | tuple[float, float, float]
    opacity: float = 1.0
    outline: bool = False  # draw back faces only, as a silhouette


@dataclass(frozen=True)
class Stage:
    """Everything drawn in one golfer view."""

    limbs: tuple[Limb, ...] = ()
    meshes: tuple[Mesh, ...] = ()


@dataclass(frozen=True)
class Camera:
    """Fixed framing shared by all views (no hand framing)."""

    focus: Point = (0.0, 0.0, 0.95)
    direction: Point = (1.0, -0.35, 0.18)
    half_height_m: float = 1.35


def _capsule(limb: Limb) -> list[Any]:
    import pyvista as pv  # viz3d extra: drawing only

    start, end = np.asarray(limb.start, float), np.asarray(limb.end, float)
    parts = [pv.Sphere(radius=limb.radius_m, center=p) for p in (start, end)]
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length > 1e-9:
        parts.append(
            pv.Cylinder(
                center=(start + end) / 2,
                direction=axis / length,
                radius=limb.radius_m,
                height=length,
                capping=False,
            )
        )
    return parts


def render_stage(
    stage: Stage,
    *,
    camera: Camera | None = None,
    size: tuple[int, int] = (MAIN_WIDTH, VIEW_SIZE[1]),
) -> Image.Image:
    """Render ``stage`` off screen and return an RGB image of ``size``."""
    import pyvista as pv  # viz3d extra: drawing only

    view = camera or Camera()
    plotter = pv.Plotter(off_screen=True, window_size=list(size))
    try:
        plotter.set_background(BACKGROUND)  # type: ignore[arg-type]
        centre = (view.focus[0], view.focus[1], 0.0)
        floor = pv.Disc(center=centre, inner=0.0, outer=1.6, r_res=1, c_res=96)
        plotter.add_mesh(floor, color=_FLOOR)
        for limb in stage.limbs:
            if limb.opacity == 0.0:
                continue
            body = _capsule(limb)
            merged = body[0].merge(body[1:])
            plotter.add_mesh(
                merged, color=limb.colour, opacity=limb.opacity, smooth_shading=True
            )
        for mesh in stage.meshes:
            plotter.add_mesh(
                mesh.data,
                color=mesh.colour,
                opacity=mesh.opacity,
                smooth_shading=not mesh.outline,
                culling="front" if mesh.outline else False,
                lighting=not mesh.outline,
            )
        focus = np.asarray(view.focus, float)
        offset = np.asarray(view.direction, float)
        offset = 6.0 * offset / np.linalg.norm(offset)
        plotter.camera.position = tuple(focus + offset)
        plotter.camera.focal_point = tuple(focus)
        plotter.camera.up = (0.0, 0.0, 1.0)
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = view.half_height_m
        plotter.enable_anti_aliasing("ssaa")
        pixels = np.asarray(plotter.screenshot(return_img=True))
        return Image.fromarray(pixels)
    finally:
        plotter.close()
