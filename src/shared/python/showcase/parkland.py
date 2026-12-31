"""Reusable MuJoCo parkland, tee shot tracer and grip-load overlays (#17977)."""

from __future__ import annotations

from itertools import pairwise
import math

import mujoco as mj
import numpy as np

from src.shared.python.force_overlay.contracts import (
    ForceTorqueFrame,
    OverlayWrench,
    WrenchKind,
)
from src.shared.python.force_overlay.glyphs import (
    ForceGlyphStyle,
    build_glyphs,
    clamped_tip_shift,
)
from src.shared.python.gui_capabilities import TracerStyle, parse_tracer_style
from src.shared.python.playback.parkland_fairway_scene import (
    build_parkland_fairway_scene,
)

_STYLE = ForceGlyphStyle(torque_scale_m_per_nm=0.025)
_KIND = mj.mjtGeom


def _finite(samples: np.ndarray, shape: tuple[int, ...]) -> None:
    if (
        samples.shape != shape
        or samples.dtype.kind not in "fiu"
        or not np.isfinite(samples).all()
    ):
        raise ValueError(f"Expected finite coordinates with shape {shape}")


def _viewport(width: int, height: int) -> None:
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("Expected positive integer viewport dimensions")


def build_course(width: int, height: int, tee_m: np.ndarray) -> mj.MjModel:
    """Build a Z-up course relative to the ball centre at address (+X downrange)."""
    _viewport(width, height)
    _finite(tee_m, (3,))
    tx, ty, tz = tee_m
    rise = max(0.002, tz - 0.02135)
    course = build_parkland_fairway_scene()
    _, end, _, half = course.fairway_bounds_m
    foliage = []
    for i, tree in enumerate(course.trees + course.trees[:8]):
        x, y, h, w = tree.x_m, tree.y_m, tree.height_m, tree.canopy_radius_m
        if i >= len(course.trees):
            x, y = (i - len(course.trees) + 0.5 - 4) * 5.5, 83 + i % 3 * 4
        foliage.append(
            f'<geom type="cylinder" pos="{x} {y} {h / 4}" size=".26 {h / 4}" rgba=".25 .18 .11 1"/>'
            f'<geom type="ellipsoid" pos="{x} {y} {h * 0.66}" size="{w} {w} {h * 0.38}" rgba=".08 {0.25 + i % 4 * 0.04} .16 1"/>'
        )
    lanes = "".join(
        f'<geom name="mow{i}" type="box" pos="{end / 2} {-half + (i + 0.5) * half / 5} -.048" '
        f'size="{end / 2 + 10} {half / 10} .05" rgba=".33 {0.58 + 0.045 * (i % 2)} .25 1"/>'
        for i in range(10)
    )
    return mj.MjModel.from_xml_string(f"""
    <mujoco><statistic extent="3"/><visual>
      <global offwidth="{width}" offheight="{height}" fovy="32"/>
      <map zfar="180"/><quality shadowsize="1024" offsamples="2"/>
      <headlight ambient=".65 .65 .65" diffuse=".4 .4 .4" specular=".1 .1 .1"/>
    </visual><asset>
      <texture type="skybox" builtin="gradient" rgb1=".28 .58 .85" rgb2=".87 .95 1" width="512" height="512"/>
    </asset><worldbody>
      <light pos="-2 -3 5" dir=".4 .6 -1" diffuse=".55 .55 .52"/>
      <geom name="rough" type="plane" size="0 0 .1" rgba=".29 .54 .21 1"/>
      <geom name="tee" type="cylinder" size=".009 {rise / 2}" pos="{tx} {ty} {rise / 2}" rgba=".95 .88 .71 1"/>
      <body pos="{tx} {ty} 0">
        {lanes}
        <geom name="green" type="cylinder" pos="{end} 0 0" size="{course.config.green_radius_m} .011" rgba=".5 .74 .3 1"/>
        <geom type="cylinder" pos="{end} 0 1.3" size=".023 1.3" rgba="1 1 1 1"/>
        <geom name="flag" type="box" pos="{end} .44 2.31" size=".012 .44 .29" rgba=".95 .12 .05 1"/>
      </body>
      {"".join(foliage)}
    </worldbody></mujoco>""")


def frame_player(
    points: np.ndarray, width: int, height: int, axis: int
) -> mj.MjvCamera:
    """Deterministically frame the player and club for face-on (0) or down-line (1)."""
    _viewport(width, height)
    if (
        points.ndim != 2
        or not len(points)
        or type(axis) is not int
        or axis not in (0, 1)
    ):
        raise ValueError("Expected a point cloud and camera axis 0 or 1")
    _finite(points, (len(points), 3))
    cloud = points.astype(float)
    low, high = cloud.min(0), cloud.max(0)
    camera = mj.MjvCamera()
    camera.lookat[:] = (high + low) / 2
    camera.azimuth, camera.elevation = (90, 0)[axis], -6
    span = high - low
    camera.distance = max(span[2] + 0.65, (span[axis] + 0.43) * height / width) / 0.57
    return camera


def add_solid(
    scene: mj.MjvScene,
    a: np.ndarray,
    b: np.ndarray,
    radius: float,
    color: tuple[float, ...],
    kind: int = mj.mjtGeom.mjGEOM_CAPSULE,
) -> None:
    """Append a world-space connector or a sphere at coincident endpoints."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite radius")
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("Scene geometry capacity exhausted")
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        kind,
        np.full(3, radius),
        (a + b) / 2,
        np.eye(3).ravel(),
        np.asarray(color, dtype=np.float32),
    )
    if np.linalg.norm(b - a) > 1e-8:
        mj.mjv_connector(geom, kind, radius, a, b)
    else:
        geom.type = mj.mjtGeom.mjGEOM_SPHERE
    scene.ngeom += 1


def draw_flight(
    scene: mj.MjvScene, path_m: np.ndarray, style: str = TracerStyle.BROADCAST_SOLID
) -> None:
    """Draw only the observed flight prefix, including its terminal ball in every mode."""
    mode = parse_tracer_style(style)
    if path_m.ndim != 2 or not len(path_m):
        raise ValueError("Flight needs at least the current ball position")
    _finite(path_m, (len(path_m), 3))
    length = np.r_[
        0.0, np.linalg.norm(np.diff(path_m.astype(float), axis=0), axis=1).cumsum()
    ]
    if mode != TracerStyle.OFF and length[-1] > 1e-7:
        n = min(96, max(4, math.ceil(length[-1] / 0.08)))
        d = np.linspace(0, length[-1], n + 1)
        pts = np.column_stack([np.interp(d, length, v) for v in path_m.T])
        ribbon = mode == TracerStyle.TRANSLUCENT_RIBBON
        for i, (a, b) in enumerate(pairwise(pts)):
            if mode == TracerStyle.DASHED_TELEMETRY and i % 2:
                continue
            radius = 0.014 * (1 - 0.7 * i / n)
            color = (1.0, 0.48, 0.12, 0.35 if ribbon else 1.0)
            add_solid(scene, a, b, radius, color, _KIND.mjGEOM_CYLINDER)
            if ribbon:
                strip = scene.geoms[scene.ngeom - 1]
                strip.type = _KIND.mjGEOM_BOX
                strip.size[:2] = (radius * 3, 0.002)
    ball = path_m[-1].astype(float)
    add_solid(scene, ball, ball, 0.02135, (1.0, 1.0, 1.0, 1.0))


def draw_grip(
    scene: mj.MjvScene, grip_m: np.ndarray, wrench: np.ndarray, since_impact_s: float
) -> None:
    """Draw XYZ force and equivalent grip couple in SI. Fade the last modelled load for 120 ms."""
    _finite(grip_m, (3,))
    _finite(wrench, (6,))
    if not math.isfinite(since_impact_s):
        raise ValueError("Expected finite time relative to impact")
    alpha = 1 - max(0.0, since_impact_s) / 0.12
    if alpha <= 0:
        return
    load = OverlayWrench(
        WrenchKind.GRIP,
        "grip:net",
        "club",
        tuple(grip_m),
        tuple(wrench[:3]),
        tuple(wrench[3:]),
        source="showcase_fit",
    )
    glyphs = build_glyphs(ForceTorqueFrame(since_impact_s, "showcase", (load,)), _STYLE)
    teal = (0.07, 0.95, 0.76, alpha)
    for arrow in glyphs.arrows:
        add_solid(
            scene,
            grip_m,
            np.array(arrow.tip_m),
            arrow.shaft_radius_m,
            teal,
            _KIND.mjGEOM_ARROW,
        )
        if arrow.clamped:
            shift = clamped_tip_shift(arrow.tip_m, arrow.head_base_m)
            add_solid(
                scene,
                grip_m,
                np.array(arrow.tip_m) + shift,
                arrow.shaft_radius_m,
                teal,
                _KIND.mjGEOM_ARROW,
            )
    for arc in glyphs.torque_arcs:
        amber = (1.0, 0.62, 0.12, alpha)
        for a, b in pairwise(np.array(arc.polyline_m)):
            add_solid(scene, a, b, 0.008, amber)
        add_solid(
            scene,
            np.array(arc.head_base_m),
            np.array(arc.head_tip_m),
            0.013,
            amber,
            _KIND.mjGEOM_ARROW,
        )
