"""Neutral-stage golfer renderer (world frame, Z up, metres) on PyVista.

Draws limbs plus any pre-built meshes supplied by the geometry and overlay
packages; it computes no physics and no glyph geometry of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pyvista as pv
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
    floor: bool = True
    # (alpha, meshes): translucent layers, each exactly alpha over the scene
    veils: tuple[tuple[float, tuple[Mesh, ...]], ...] = ()


@dataclass(frozen=True)
class Camera:
    """Fixed framing shared by all views (no hand framing)."""

    focus: Point = (0.0, 0.0, 0.95)
    direction: Point = (1.0, -0.35, 0.18)
    half_height_m: float = 1.35


def stage_points(*stages: Stage) -> Any:
    """Points (N, 3) bounding every visible limb and mesh of ``stages``."""
    clouds = []
    for stage in stages:
        for limb in stage.limbs:
            if limb.opacity > 0.0:
                ends = np.array([limb.start, limb.end])
                clouds += [ends - limb.radius_m, ends + limb.radius_m]
        veiled = [mesh for _, layer in stage.veils for mesh in layer]
        clouds += [np.asarray(m.data.points) for m in (*stage.meshes, *veiled)]
    return np.concatenate(clouds) if clouds else np.empty((0, 3))


def _capsule(limb: Limb) -> list[Any]:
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
    if stage.veils:
        return _veiled(stage, camera, size)
    view = camera or Camera()
    plotter = pv.Plotter(off_screen=True, window_size=list(size))
    try:
        plotter.set_background(BACKGROUND)  # type: ignore[arg-type]
        centre = (view.focus[0], view.focus[1], 0.0)
        floor = pv.Disc(center=centre, inner=0.0, outer=1.6, r_res=1, c_res=96)
        if stage.floor:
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


def _veiled(stage: Stage, camera: Camera | None, size: tuple[int, int]) -> Image.Image:
    solid = replace(stage, veils=())
    base = np.asarray(render_stage(solid, camera=camera, size=size), np.float32)
    image = base.copy()
    for alpha, layer in stage.veils:
        top = replace(solid, meshes=solid.meshes + layer)
        seen = np.asarray(render_stage(top, camera=camera, size=size), np.float32)
        touched = np.abs(seen - base).max(axis=2) > 2
        image[touched] += alpha * (seen[touched] - image[touched])
    return Image.fromarray(image.round().astype(np.uint8))


def render_dimmed(
    stage: Stage,
    camera: Camera | None = None,
    size: tuple[int, int] = (MAIN_WIDTH, VIEW_SIZE[1]),
) -> Image.Image:
    """Render with dimmed limbs at exactly their opacity.

    A translucent capsule stacks several surfaces and looks nearly solid, so the
    image is blended instead: one pass without the dimmed limbs, one with them
    solid. All dimmed limbs must share one opacity.
    """
    levels = {limb.opacity for limb in stage.limbs if 0.0 < limb.opacity < 1.0}
    if not levels:
        return render_stage(stage, camera=camera, size=size)
    if len(levels) > 1:
        raise ValueError(f"dimmed limbs must share one opacity, got {levels}")
    shown = [limb for limb in stage.limbs if limb.opacity > 0.0]
    solid = replace(stage, limbs=tuple(limb.with_opacity(1.0) for limb in shown))
    kept = replace(stage, limbs=tuple(x for x in shown if x.opacity == 1.0))
    return Image.blend(
        render_stage(kept, camera=camera, size=size),
        render_stage(solid, camera=camera, size=size),
        levels.pop(),
    )


def fit_camera(
    points: Any, direction: Point, size: tuple[int, int], *, fill: float = 0.8
) -> Camera:
    """Frame ``points`` (N, 3) in a ``size`` view, filling ``fill`` of its height.

    The width may fill up to 0.9, leaving the top and bottom clear for labels.
    """
    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        raise ValueError("points must be a finite (N, 3) array")
    if not 0.0 < fill <= 1.0:
        raise ValueError("fill must be in (0, 1]")
    back = np.asarray(direction, dtype=float)
    back = back / np.linalg.norm(back)
    right = np.cross((0.0, 0.0, 1.0), back)
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(back, right), back])
    local = cloud @ basis.T
    low, high = local.min(axis=0), local.max(axis=0)
    width, height = high[:2] - low[:2]
    half = max(height / (2 * fill), width / (2 * 0.9) * size[1] / size[0])
    x, y, z = (float(v) for v in (low + high) / 2 @ basis)
    return Camera((x, y, z), direction, float(half) or 1.0)
