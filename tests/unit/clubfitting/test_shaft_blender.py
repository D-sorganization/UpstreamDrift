"""Headless Blender API checks for the signed shaft overlay (#17995)."""

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest

from src.shared.python.clubfitting.shaft_blender import install_shaft_scene
from src.shared.python.clubfitting.shaft_visuals import RibbonPatch, ShaftGeometry

pytestmark = pytest.mark.unit

_RIGID = ((0.0, 0.0, 0.55), (0.0, 0.0, 0.0), (0.0, 0.0, -0.55))
_LIVE = (_RIGID[0], (0.02, 0.03, 0.0), (0.12, 0.09, -0.55))
_TICK = (_LIVE[-1], (0.2, 0.15, -0.55))


def _geometry() -> ShaftGeometry:
    patches = []
    channels: tuple[tuple[Literal["FO", "DTL"], Literal["amber", "teal"]], ...] = (
        ("FO", "amber"),
        ("DTL", "teal"),
    )
    for view, tone in channels:
        for i, alpha in enumerate((0.2, 0.7)):
            corners = (_RIGID[i], _RIGID[i + 1], _LIVE[i + 1], _LIVE[i])
            patches.append(
                RibbonPatch(view=view, corners_m=corners, tone=tone, alpha=alpha)
            )
    return ShaftGeometry(
        rigid_m=_RIGID, live_m=_LIVE, tick_m=_TICK, ribbons=tuple(patches)
    )


class _Blocks:
    """Record each allocated data block independently, including its ID properties."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.items: list[Any] = []

    def new(self, name: str, arg: Any = None) -> Any:
        block = MagicMock()
        props: dict[str, Any] = {}
        block.get = props.get
        block.__setitem__.side_effect = props.__setitem__
        block.name = name
        block.users = 0
        block.materials = []
        block.kind = self.kind
        if self.kind == "OBJECT":
            block.data = arg
            block.type = arg.kind
        self.items.append(block)
        return block

    def remove(self, block: Any) -> None:
        self.items.remove(block)


class _Links(list[Any]):
    def link(self, obj: Any) -> None:
        self.append(obj)

    def unlink(self, obj: Any) -> None:
        self.remove(obj)


def _host() -> tuple[Any, Any]:
    data = SimpleNamespace(
        cameras=_Blocks("CAMERA"),
        materials=_Blocks("MATERIAL"),
        meshes=_Blocks("MESH"),
        curves=_Blocks("CURVE"),
        objects=_Blocks("OBJECT"),
    )
    camera = data.objects.new("Camera", data.cameras.new("Camera"))
    collection = SimpleNamespace(objects=_Links([camera]))
    return SimpleNamespace(data=data), SimpleNamespace(
        camera=camera, collection=collection
    )


@pytest.mark.parametrize(
    ("view", "location", "yaw"),
    [("FO", (0.1, -7.8, 0), 0.0), ("DTL", (-7.9, 0.2, 0), -math.pi / 2)],
)
def test_matched_views_keep_target_above_lower_strip(
    view: str, location: tuple[float, float, float], yaw: float
) -> None:
    bpy, scene = _host()
    camera = install_shaft_scene(
        bpy, scene, _geometry(), view=view, target=(0.1, 0.2, 0), distance_m=8.0
    )
    assert scene.camera is camera
    assert camera.location == location
    assert camera.rotation_euler == pytest.approx((math.pi / 2, 0, yaw))
    assert camera.data.lens == 100
    assert camera.data.sensor_fit == "VERTICAL"
    assert camera.data.sensor_height == 24
    assert camera.data.shift_y == pytest.approx(-0.14)


def test_strokes_and_ribbon_use_world_geometry_and_view_specific_colors() -> None:
    bpy, scene = _host()
    geometry = _geometry()
    for view in ("FO", "DTL"):
        install_shaft_scene(bpy, scene, geometry, view=view)
        ghost, shaft, tick = bpy.data.curves.items
        assert 0 < ghost.bevel_depth < shaft.bevel_depth
        assert tick.bevel_depth > 0
        for curve, points in zip(
            (ghost, shaft, tick),
            (_RIGID, _LIVE, ((0.088, 0.066, -0.55), *_TICK)),
            strict=True,
        ):
            spline = curve.splines.new.return_value
            field, coordinates = spline.points.foreach_set.call_args.args
            assert field == "co"
            assert list(coordinates) == pytest.approx(
                [c for pt in points for c in (*pt, 1.0)]
            )
            assert curve.materials[0].use_nodes
        assert sum(ghost.materials[0].diffuse_color[:3]) > sum(
            shaft.materials[0].diffuse_color[:3]
        )
        (mesh,) = bpy.data.meshes.items
        vertices, _, faces = mesh.from_pydata.call_args.args
        assert list(vertices) == [
            v
            for patch in geometry.ribbons
            if patch.view == view
            for v in patch.corners_m
        ]
        assert list(faces) == [(0, 1, 2, 3), (4, 5, 6, 7)]
        attribute = mesh.color_attributes.new.return_value
        field, rgba = attribute.data.foreach_set.call_args.args
        assert field == "color"
        assert list(rgba[3::4]) == pytest.approx([0.2] * 4 + [0.7] * 4)
        red, green, blue = rgba[:3]
        if view == "FO":
            assert red > green > blue
        else:
            assert green > blue > red
        nodes = mesh.materials[0].node_tree.nodes
        assert {
            "ShaderNodeMixShader",
            "ShaderNodeBsdfTransparent",
            "ShaderNodeVertexColor",
        } <= {call.args[0] for call in nodes.new.call_args_list}


def test_closure_tail_cannot_enter_the_chart_strip() -> None:
    bpy, scene = _host()
    geometry = replace(_geometry(), tick_m=(_LIVE[-1], (0.12, 0.09, -0.46)))
    # All measured samples fit. The extra 36 mm tail alone crosses the strip.
    with pytest.raises(ValueError, match="72%"):
        install_shaft_scene(bpy, scene, geometry, view="FO", distance_m=6.5)
    assert not bpy.data.curves.items


def test_refresh_replaces_only_installed_resources() -> None:
    bpy, scene = _host()
    data = bpy.data
    original = scene.camera
    install_shaft_scene(bpy, scene, _geometry(), view="FO")
    prior_camera = scene.camera
    straight = ShaftGeometry(
        rigid_m=_RIGID,
        live_m=_RIGID,
        tick_m=(_RIGID[-1], (0.09, 0.0, -0.55)),
        ribbons=(),
    )
    install_shaft_scene(bpy, scene, straight, view="DTL")
    assert original in scene.collection.objects
    assert prior_camera not in data.objects.items
    assert len(data.cameras.items) == 2
    assert len(data.curves.items) == len(data.materials.items) == 3
    assert not data.meshes.items


@pytest.mark.parametrize(
    "bad",
    [
        {"view": "bad"},
        {"distance_m": 0},
        {"distance_m": True},
        {"target": (0, 0, float("nan"))},
        {"target": (0, 0, 2)},
    ],
)
def test_invalid_camera_does_not_touch_scene(bad: dict[str, Any]) -> None:
    bpy, scene = _host()
    original = scene.camera
    with pytest.raises(ValueError):
        install_shaft_scene(bpy, scene, _geometry(), **{"view": "FO", **bad})
    assert scene.camera is original
    assert bpy.data.objects.items == [original]
    assert not bpy.data.materials.items


def test_invalid_patch_does_not_replace_the_previous_frame() -> None:
    bpy, scene = _host()
    geometry = _geometry()
    camera = install_shaft_scene(bpy, scene, geometry, view="FO")
    bad = replace(geometry.ribbons[0], alpha=float("nan"))
    with pytest.raises(ValueError, match="ribbon"):
        install_shaft_scene(bpy, scene, replace(geometry, ribbons=(bad,)), view="FO")
    assert scene.camera is camera


def test_failed_mesh_allocation_releases_only_new_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bpy, scene = _host()
    geometry = _geometry()
    camera = install_shaft_scene(bpy, scene, geometry, view="FO")
    data = bpy.data
    blocks = vars(data).values()
    previous = [list(pool.items) for pool in blocks]

    def fail(name: str) -> None:
        raise OSError("allocation failed")

    monkeypatch.setattr(data.meshes, "new", fail)
    with pytest.raises(OSError, match="allocation failed"):
        install_shaft_scene(bpy, scene, geometry, view="DTL")
    assert [pool.items for pool in blocks] == previous
    assert scene.camera is camera
