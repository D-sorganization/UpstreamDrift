"""Blender data API hooks for matched shaft-fit cameras and signed ribbons.

The host supplies Blender, lighting, background and output settings. All overlay
materials are self-lit. Coordinates are Z-up world metres in both views.
"""

from __future__ import annotations

import math
from contextlib import ExitStack
from typing import Any

from .shaft_visuals import (
    Line,
    RibbonPatch,
    ShaftGeometry,
    Vec,
    _finite,
    _vector,
)

_TAG = "upstreamdrift.shaft_fit.layer"
_COLORS = "Shaft deflection"
# Scene-linear RGB. Silver cyan, steel blue and rose remain distinct from the
# amber/teal sign encoding even against the dark chart background.
_GHOST = (0.56, 0.88, 1.0)
_SHAFT = (0.11, 0.25, 0.46)
_TICK = (1.0, 0.18, 0.52)
_TONES = {"amber": (1.0, 0.43, 0.035), "teal": (0.008, 0.78, 0.58)}
_LENS_MM = 100.0
_SENSOR_MM = 24.0
_STRIP = 0.28
_RADIUS = 0.0065


def _checked_strokes(
    geometry: ShaftGeometry, view: str, target: Vec, distance_m: float
) -> tuple[Line, Line, Line]:
    """Check the complete overlay, including the short back of the closure tick."""
    if view not in ("FO", "DTL") or not _finite(distance_m) or distance_m <= 0:
        raise ValueError("Expected FO or DTL and a positive finite camera distance")
    _vector(target)
    if not isinstance(geometry, ShaftGeometry):
        raise ValueError("Expected shaft geometry in world metres")
    rigid, live, tick = geometry.rigid_m, geometry.live_m, geometry.tick_m
    if len(rigid) != len(live) or len(live) < 2 or len(tick) < 2:
        raise ValueError("Expected matched shaft lines and a face tick")
    if rigid[0] != live[0] or tick[0] != live[-1]:
        raise ValueError(
            "The twin must share the grip and the tick must start at the live tip"
        )
    # The shaft can occlude the forward arm when viewed down the line. Draw
    # a shorter collinear tail without changing the measured tip or direction.
    base, front = tick[0], tick[-1]
    _vector(base)
    _vector(front)
    tail = tuple(a - 0.4 * (b - a) for a, b in zip(base, front, strict=True))
    strokes = rigid, live, (tail, *tick)
    for patch in geometry.ribbons:
        if (
            not isinstance(patch, RibbonPatch)
            or patch.view not in ("FO", "DTL")
            or patch.tone not in _TONES
            or len(patch.corners_m) != 4
            or not _finite(patch.alpha)
            or not 0 <= patch.alpha <= 1
        ):
            raise ValueError("Invalid signed ribbon patch")

    # With VERTICAL sensor fit, the usable half-height scales with each point's
    # depth, independent of pane width. Never auto-track a moving shaft.
    axis = 1 if view == "FO" else 0
    half_height = (1 - _STRIP) * _SENSOR_MM / (2 * _LENS_MM)
    patches = (p.corners_m for p in geometry.ribbons if p.view == view)
    for line in (*strokes, *patches):
        for point in line:
            _vector(point)
            depth = distance_m + point[axis] - target[axis]
            if abs(point[2] - target[2]) + _RADIUS > (depth - _RADIUS) * half_height:
                raise ValueError(
                    "Shaft exceeds the upper 72% of the fixed camera frame"
                )
    return strokes


class _Layer:
    """Allocate a frame with rollback for unfinished data blocks."""

    def __init__(self, data: Any, undo: ExitStack) -> None:
        self.data = data
        self.undo = undo

    def _new(self, pool: Any, name: str, *args: Any) -> Any:
        block = pool.new(name, *args)
        self.undo.callback(pool.remove, block)
        block[_TAG] = True
        return block

    def _material(self, name: str, color: Vec, *, ribbon: bool = False) -> Any:
        material = self._new(self.data.materials, name)
        material.diffuse_color = (*color, 1.0)
        material.use_nodes = True
        tree = material.node_tree
        nodes = tree.nodes
        nodes.clear()
        link = tree.links.new
        glow = nodes.new("ShaderNodeEmission")
        glow.inputs["Color"].default_value = (*color, 1.0)
        shader = glow.outputs[0]
        if ribbon:
            # Drive both the hue and the physical transparency per face. Alpha
            # on a viewport swatch alone has no effect on a Cycles render.
            paint = nodes.new("ShaderNodeVertexColor")
            paint.layer_name = _COLORS
            clear = nodes.new("ShaderNodeBsdfTransparent")
            mix = nodes.new("ShaderNodeMixShader")
            link(paint.outputs["Color"], glow.inputs["Color"])
            link(paint.outputs["Alpha"], mix.inputs[0])
            link(clear.outputs[0], mix.inputs[1])
            link(shader, mix.inputs[2])
            shader = mix.outputs[0]
        output = nodes.new("ShaderNodeOutputMaterial")
        link(shader, output.inputs["Surface"])
        return material

    def stroke(self, name: str, line: Line, radius: float, color: Vec) -> Any:
        """Build a capped tube passing exactly through each supplied sample."""
        curve = self._new(self.data.curves, name, "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = radius
        curve.bevel_resolution = 3
        curve.use_fill_caps = True
        spline = curve.splines.new("POLY")
        spline.points.add(len(line) - 1)
        coords = [c for point in line for c in (*point, 1.0)]
        spline.points.foreach_set("co", coords)
        curve.materials.append(self._material(name, color))
        return self._new(self.data.objects, name, curve)

    def ribbon(self, patches: tuple[RibbonPatch, ...]) -> Any:
        """Batch one view into a mesh with independent RGBA at each corner."""
        name = "Shaft.Ribbon"
        mesh = self._new(self.data.meshes, name)
        vertices = [point for patch in patches for point in patch.corners_m]
        faces = [(i, i + 1, i + 2, i + 3) for i in range(0, len(vertices), 4)]
        mesh.from_pydata(vertices, [], faces)
        attr = mesh.color_attributes.new(
            name=_COLORS, type="FLOAT_COLOR", domain="CORNER"
        )
        colors = [c for p in patches for c in (*_TONES[p.tone], p.alpha) * 4]
        attr.data.foreach_set("color", colors)
        mesh.materials.append(
            self._material(name, _TONES[patches[0].tone], ribbon=True)
        )
        mesh.update()
        return self._new(self.data.objects, name, mesh)

    def camera(self, view: str, target: Vec, distance_m: float) -> Any:
        """Aim along +Y (FO) or +X (DTL) and center the target above the strip."""
        name = f"Shaft.{view}"
        lens = self._new(self.data.cameras, name)
        lens.type = "PERSP"
        lens.lens = _LENS_MM
        lens.sensor_fit = "VERTICAL"
        lens.sensor_height = _SENSOR_MM
        lens.shift_y = -_STRIP / 2
        lens.clip_start = 0.01
        lens.clip_end = max(100.0, distance_m * 2)
        camera = self._new(self.data.objects, name, lens)
        x, y, z = target
        fo = view == "FO"
        camera.location = (x, y - distance_m, z) if fo else (x - distance_m, y, z)
        camera.rotation_euler = (math.pi / 2, 0.0, 0.0 if fo else -math.pi / 2)
        return camera


def _retire(data: Any, links: Any, previous: tuple[Any, ...]) -> None:
    """Unlink only our own objects, retaining anything shared with other users."""
    pools = {"CAMERA": data.cameras, "CURVE": data.curves, "MESH": data.meshes}
    for obj in previous:
        links.unlink(obj)
        if obj.users:
            continue
        block, kind = obj.data, obj.type
        data.objects.remove(obj)
        if block is None or block.users or not block.get(_TAG):
            continue
        materials = tuple(getattr(block, "materials", ()))
        pools[kind].remove(block)
        for material in materials:
            if material is not None and not material.users and material.get(_TAG):
                data.materials.remove(material)


def install_shaft_scene(
    bpy: Any,
    scene: Any,
    geometry: ShaftGeometry,
    *,
    view: str,
    target: Vec = (0.0, 0.0, 0.0),
    distance_m: float = 8.0,
) -> Any:
    """Replace one frame's shaft overlay and return the active 100 mm camera.

    Use the same XYZ target and positive distance in metres for both views and
    every frame. A pose outside the upper 72% raises ValueError before changing
    the scene. The caller controls resolution, render engine and background.
    """
    rigid, live, tick = _checked_strokes(geometry, view, target, distance_m)
    data = bpy.data
    links = scene.collection.objects
    previous = tuple(obj for obj in links if obj.get(_TAG))
    with ExitStack() as undo:
        layer = _Layer(data, undo)
        camera = layer.camera(view, target, distance_m)
        objects = [
            camera,
            layer.stroke("Shaft.Rigid", rigid, 0.0022, _GHOST),
            layer.stroke("Shaft.Live", live, _RADIUS, _SHAFT),
            layer.stroke("Shaft.Closure", tick, 0.0045, _TICK),
        ]
        patches = tuple(p for p in geometry.ribbons if p.view == view)
        if patches:
            objects.append(layer.ribbon(patches))
        for obj in objects:
            links.link(obj)
        scene.camera = camera
        undo.pop_all()
    _retire(data, links, previous)
    return camera
