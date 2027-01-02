"""Review fixes for the rendered momentum set (synthetic golfer only)."""

import colorsys
from dataclasses import replace

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from src.shared.python.momentum.geometry import glyphs, style
from src.shared.python.momentum.render import views
from src.shared.python.momentum.render.context import Context, defined_steer
from src.shared.python.momentum.render.pose import synthetic_pose
from src.shared.python.momentum.render.stage import (
    Camera,
    Limb,
    Mesh,
    Stage,
    fit_camera,
    render_dimmed,
    render_stage,
    stage_points,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def context() -> Context:
    return Context.build(synthetic_pose(41))


def test_ring_scale_puts_largest_group_ring_at_half_a_metre(context) -> None:
    for mode in ("group_com", "system_com"):
        scale = context.ring_ref(mode)
        largest = max(
            np.linalg.norm(group.angular[mode].vector)
            for frame in context.payload.frames
            for group in frame.groups.values()
        )
        assert style.ring_radius(largest, scale) == pytest.approx(0.5)
        assert f"{scale:.1f}" in views._ring_note(context, mode)


def test_small_rings_are_drawn_at_the_minimum_visible_radius(context) -> None:
    angular = context.payload.frames[0].groups["legs"].angular["group_com"]
    tiny = replace(angular, vector=(0.0, 0.0, 0.01))
    ring = glyphs.torus_glyph(
        tiny, 10.0, (0.0, 0.0, 0.0), "legs", 0.0, min_radius=0.08
    )[0]
    assert np.linalg.norm(ring.vertices[:, :2], axis=1).max() >= 0.08


@pytest.mark.parametrize("name", ["lower", "upper", "below", "above"])
def test_two_way_split_hues_avoid_green_and_red(name) -> None:
    hue = 360.0 * colorsys.rgb_to_hsv(*style.group_color(name))[0]
    assert 30.0 < hue < 80.0 or 190.0 < hue < 290.0


def test_split_groups_have_distinct_colours() -> None:
    assert style.group_color("lower") != style.group_color("upper")


def test_missing_loads_fall_back_to_the_last_trusted_frame(context) -> None:
    frames = list(context.payload.frames)
    frames[30:] = [replace(frame, interfaces={}) for frame in frames[30:]]
    cut = replace(context, payload=replace(context.payload, frames=tuple(frames)))
    assert cut.load_row(10) == 10
    assert cut.load_row(35) == 29
    gap = cut.pose.time_s[cut.pose.events["impact"]] - cut.pose.time_s[29]
    note = views._load_note(replace(cut), 35)
    assert "last trusted frame" in note
    assert f"{abs(gap):.3f} s" in note


def test_dimmed_limbs_are_blended_at_exactly_their_opacity() -> None:
    selected = Limb("a", (0, -0.5, 0.5), (0, -0.5, 1.5), 0.1, "#ff0000")
    other = Limb("b", (0, 0.5, 0.5), (0, 0.5, 1.5), 0.1, "#00ff00", 0.2)
    camera = Camera(direction=(1.0, 0.0, 0.0))
    size = (300, 300)
    image = np.asarray(render_dimmed(Stage((selected, other)), camera, size), float)
    full = replace(other, opacity=1.0)
    solid = np.asarray(
        render_stage(Stage((selected, full)), camera=camera, size=size), float
    )
    absent = np.asarray(
        render_stage(Stage((selected,)), camera=camera, size=size), float
    )
    np.testing.assert_allclose(image, absent + 0.2 * (solid - absent), atol=1.5)
    assert np.abs(solid - absent).max() > 100


def test_fitted_camera_fills_the_frame_without_clipping() -> None:
    points = np.array([[0.0, -0.3, 0.0], [0.0, 0.3, 1.9], [0.0, 0.0, 2.3]])
    camera = fit_camera(points, (1.0, 0.0, 0.0), (1248, 1080))
    height = 2 * camera.half_height_m
    assert 0.75 < 2.3 / height < 0.9
    top = 0.5 - (2.3 - camera.focus[2]) / height
    bottom = 0.5 - (0.0 - camera.focus[2]) / height
    assert top >= 0.09 and bottom <= 0.91


def test_stills_are_framed_tighter_than_the_fixed_clip_camera(context) -> None:
    row = context.pose.events["impact"]
    still = context.camera_for(row)
    fixed = replace(context, event_framing=False).camera_for(row)
    assert still.half_height_m <= fixed.half_height_m


def test_event_stills_keep_drawn_rings_inside_the_frame(context) -> None:
    row = context.pose.events["impact"]
    ring = Mesh(pv.Sphere(radius=3.0, center=context.camera.focus), "#ffffff")
    drawn = stage_points(Stage(meshes=(ring,)))
    assert context.camera_for(row, drawn=drawn).half_height_m >= 3.0


def test_whole_ring_has_its_own_scale_in_the_stack(context) -> None:
    for mode in ("group_com", "system_com"):
        whole = views._whole_ref(context, mode)
        assert whole >= context.ring_ref(mode)


def test_steer_is_unwrapped_and_blank_where_undefined() -> None:
    steer = np.array([170.0, -175.0, -160.0, 10.0, 175.0, -178.0])
    tilt = np.array([10.0, 10.0, 10.0, 170.0, 10.0, 10.0])
    result = defined_steer(steer, tilt)
    assert np.isnan(result[3])
    assert np.nanmax(np.abs(np.diff(result))) < 40.0
