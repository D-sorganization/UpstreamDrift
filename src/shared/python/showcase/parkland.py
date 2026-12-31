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
from src.shared.python.force_overlay.renderers.mujoco_glyph_layer import (
    ARROW_RENDER_LENGTH_FRACTION,
    composite_occluded_glyphs,
    glyph_mask,
)
from src.shared.python.gui_capabilities import TracerStyle, parse_tracer_style
from src.shared.python.playback.parkland_fairway_scene import (
    build_parkland_fairway_scene,
)

_STYLE = ForceGlyphStyle(torque_scale_m_per_nm=0.025)
_KIND = mj.mjtGeom
_BALL_RADIUS_M = 0.02135
_FADE_S = 0.12
# Showcase pin relative to the tee: far down the hole, and right of the target
# line so the golfer's head does not cover it in the down-the-line view.
_PIN_M = (150.0, -9.0)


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
    rise = max(0.002, tz - _BALL_RADIUS_M)
    pin_x, pin_y = _PIN_M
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
        <geom name="green" type="cylinder" pos="{pin_x} {pin_y} 0" size="{course.config.green_radius_m} .011" rgba=".5 .74 .3 1"/>
        <geom type="cylinder" pos="{pin_x} {pin_y} 1.6" size=".06 1.6" rgba="1 1 1 1"/>
        <geom name="flag" type="box" pos="{pin_x} {pin_y - 0.7} 2.75" size=".012 .7 .45" rgba=".95 .12 .05 1"/>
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
    """Append a world-space connector or a sphere at coincident endpoints.

    Postcondition: the geom spans ``a`` to ``b`` on screen, arrows included.
    """
    _finite(a, (3,))
    _finite(b, (3,))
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
        if kind == _KIND.mjGEOM_ARROW:
            geom.size[2] /= ARROW_RENDER_LENGTH_FRACTION
    else:
        geom.type = mj.mjtGeom.mjGEOM_SPHERE
    scene.ngeom += 1


def _bank_ribbon(geom: mj.MjvGeom, a: np.ndarray, b: np.ndarray, half: float) -> None:
    """Turn the connector a-b into a flat strip banked 45 degrees about it.

    A level or upright strip is edge-on to one of the two cameras.
    """
    length = float(np.linalg.norm(b - a))
    along = (b - a) / length
    side = np.cross(along, (0.0, 0.0, 1.0))
    norm = np.linalg.norm(side)
    side = side / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])
    width = (side + np.cross(side, along)) / math.sqrt(2.0)
    geom.type = _KIND.mjGEOM_BOX
    geom.size[:] = (half, 0.002, length / 2)
    geom.mat[:] = np.column_stack((width, np.cross(along, width), along))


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
                _bank_ribbon(scene.geoms[scene.ngeom - 1], a, b, radius * 3)
    ball = path_m[-1].astype(float)
    add_solid(scene, ball, ball, _BALL_RADIUS_M, (1.0, 1.0, 1.0, 1.0))


def grip_opacity(since_impact_s: float) -> float:
    """Return 1 up to contact, then fade linearly to 0 over 120 ms."""
    if not math.isfinite(since_impact_s):
        raise ValueError("Expected finite time relative to impact")
    return max(0.0, 1.0 - max(0.0, since_impact_s) / _FADE_S)


def _add_grip(
    scene: mj.MjvScene, grip_m: np.ndarray, wrench: np.ndarray, alpha: float
) -> None:
    _finite(grip_m, (3,))
    _finite(wrench, (6,))
    if not alpha:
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
    glyphs = build_glyphs(ForceTorqueFrame(0.0, "showcase", (load,)), _STYLE)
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


def draw_grip(
    scene: mj.MjvScene, grip_m: np.ndarray, wrench: np.ndarray, since_impact_s: float
) -> None:
    """Add XYZ grip force and equivalent couple glyphs (SI) to ``scene``.

    After contact the loads are no longer modelled, so the glyphs fade out.
    """
    _add_grip(scene, grip_m, wrench, grip_opacity(since_impact_s))


def composite_grip(
    renderer: mj.Renderer,
    data: mj.MjData,
    camera: mj.MjvCamera,
    image: np.ndarray,
    grip_m: np.ndarray,
    wrench: np.ndarray,
    since_impact_s: float,
) -> np.ndarray:
    """Return ``image`` with the grip glyphs drawn in front of the golfer.

    The loads act inside the hands and the force usually points up the lead arm,
    so depth testing against the body would hide them. They are rendered as a
    separate 3D layer from the same camera and blended at the fade opacity.

    ``image`` is this renderer's RGB view through ``camera``; it is not mutated.
    """
    if image.shape != (renderer.height, renderer.width, 3):
        raise ValueError("Expected an RGB image of the renderer's size")
    opacity = grip_opacity(since_impact_s)
    renderer.update_scene(data, camera=camera)
    renderer.scene.ngeom = 0
    _add_grip(renderer.scene, grip_m, wrench, 1.0 if opacity else 0.0)
    if not renderer.scene.ngeom:
        return image
    mask = glyph_mask(renderer)
    return composite_occluded_glyphs(image, renderer.render(), mask, opacity)
