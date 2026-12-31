"""World-space checks on synthetic tee shots and grip loads (#17977)."""

import inspect

import mujoco as mj
import numpy as np
import pytest

from src.shared.python.force_overlay.renderers.mujoco_glyph_layer import (
    ARROW_RENDER_LENGTH_FRACTION,
)
from src.shared.python.showcase import parkland as park
from src.shared.python.showcase import side_by_side_cli as cli
from src.shared.python.showcase.side_by_side_cli import EXIT_USAGE, main
from src.shared.python.showcase.side_by_side_video import render_showcase

pytestmark = pytest.mark.unit


@pytest.fixture
def scene() -> mj.MjvScene:
    return mj.MjvScene(mj.MjModel.from_xml_string("<mujoco/>"), maxgeom=150)


def _drawn_length(geom: mj.MjvGeom) -> float:
    """On-screen arrow length; MuJoCo draws a fraction of ``size[2]``."""
    return float(geom.size[2]) * ARROW_RENDER_LENGTH_FRACTION


def _renderer(model: mj.MjModel, height: int, width: int) -> mj.Renderer:
    try:
        return mj.Renderer(model, height, width)
    except (mj.FatalError, AttributeError, OSError, RuntimeError) as exc:
        pytest.skip(f"no MuJoCo GL context: {exc}")


def test_course_and_cameras() -> None:
    model = park.build_course(640, 1000, np.array([0.0, -0.7, 0.04]))
    assert model.geom("flag").pos[0] == model.geom("green").pos[0] > 100
    assert model.geom("tee").pos[1] == pytest.approx(-0.7)
    assert model.geom("mow0").rgba[1] != model.geom("rough").rgba[1]
    points = np.array([[0.0, -0.7, 0.0], [0.1, 0.0, 1.9]])
    for axis in (0, 1):
        camera = park.frame_player(points, 640, 1000, axis)
        again = park.frame_player(points[::-1], 640, 1000, axis)
        np.testing.assert_allclose(camera.lookat, points.mean(0))
        assert camera.distance == again.distance > 0
        assert camera.azimuth == (90, 0)[axis]


def test_two_ms_and_taper(scene: mj.MjvScene) -> None:
    path = np.array([[0.0, 0.0, 0.03], [0.096, 0.0, 0.053]])
    park.draw_flight(scene, path)
    assert scene.ngeom > 2
    assert scene.geoms[0].size[0] > scene.geoms[scene.ngeom - 2].size[0]
    assert scene.geoms[scene.ngeom - 1].type == mj.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_allclose(scene.geoms[scene.ngeom - 1].pos, path[-1])


@pytest.mark.parametrize(
    "mode", ["broadcast_solid", "translucent_ribbon", "dashed_telemetry", "off"]
)
def test_tracer_styles(scene: mj.MjvScene, mode: str) -> None:
    path = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.02], [20.0, 0.0, 5.0]])
    park.draw_flight(scene, path, mode)
    assert all(scene.geoms[i].emission == 0 for i in range(scene.ngeom))  # no glow
    if mode == "off":
        assert scene.ngeom == 1
    elif mode == "translucent_ribbon":
        assert scene.geoms[0].type == mj.mjtGeom.mjGEOM_BOX
        assert 0 < scene.geoms[0].rgba[3] < 0.6
    else:
        positions = [scene.geoms[i].pos[0] for i in range(scene.ngeom - 1)]
        assert sum(np.diff(positions)) > 0
        assert (positions[1] - positions[0] > 0.3) == (mode == "dashed_telemetry")


@pytest.mark.parametrize(
    "elapsed,alpha", [(-0.1, 1.0), (0.0, 1.0), (0.06, 0.5), (0.12, 0.0), (0.5, 0.0)]
)
def test_grip_anchor_and_fade(scene: mj.MjvScene, elapsed: float, alpha: float) -> None:
    grip = np.array([1.0, 2.0, 3.0])
    park.draw_grip(scene, grip, np.array([200.0, 0, 0, 0, 0, 10.0]), elapsed)
    if not alpha:
        assert scene.ngeom == 0
        return
    assert scene.ngeom > 3
    arrow = scene.geoms[0]
    np.testing.assert_allclose(arrow.pos, grip)
    np.testing.assert_allclose(
        arrow.pos + arrow.mat[:, 2] * _drawn_length(arrow), grip + [0.2, 0, 0]
    )
    assert scene.geoms[scene.ngeom - 1].type == mj.mjtGeom.mjGEOM_ARROW
    assert all(
        scene.geoms[i].rgba[3] == pytest.approx(alpha) for i in range(scene.ngeom)
    )


def test_invalid_inputs_fail_before_drawing(scene: mj.MjvScene) -> None:
    with pytest.raises(ValueError):
        park.draw_flight(scene, np.array([[0.0, np.nan, 0.0]]))
    with pytest.raises(ValueError):
        park.draw_grip(scene, np.ones(3), np.zeros(5), 0.0)
    assert scene.ngeom == 0
    assert main(["s.c3d", "out.mp4", "--tracer", "neon"]) == EXIT_USAGE


def test_force_length_tracks_light_loads(scene: mj.MjvScene) -> None:
    park.draw_grip(scene, np.zeros(3), np.array([60.0, 0, 0, 0, 0, 0]), 0.0)
    assert scene.ngeom == 1
    assert _drawn_length(scene.geoms[0]) == pytest.approx(0.06)


def test_over_range_load_has_second_arrowhead(scene: mj.MjvScene) -> None:
    park.draw_grip(scene, np.zeros(3), np.array([1000.0, 0, 0, 0, 0, 0]), 0.0)
    assert scene.ngeom == 2
    first, second = (_drawn_length(scene.geoms[i]) for i in (0, 1))
    assert first == pytest.approx(0.6)
    assert 0 < second < first


def test_broadcast_solid_is_the_default_everywhere() -> None:
    args = cli._build_parser().parse_args(["s.c3d", "out.mp4"])
    assert args.tracer == "broadcast_solid"
    for function, name in ((park.draw_flight, "style"), (render_showcase, "tracer")):
        assert inspect.signature(function).parameters[name].default == "broadcast_solid"


@pytest.mark.parametrize("bad", [np.array([0.0, np.nan, 0.0]), np.zeros(2)])
def test_solid_rejects_bad_endpoints(scene: mj.MjvScene, bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        park.add_solid(scene, np.zeros(3), bad, 0.01, (1.0, 1.0, 1.0, 1.0))
    assert scene.ngeom == 0


def _bench() -> tuple[mj.MjModel, mj.MjData, mj.MjvCamera]:
    """A lit, empty world viewed side-on along +Y."""
    model = mj.MjModel.from_xml_string(
        "<mujoco><worldbody><light pos='0 -2 3'/></worldbody></mujoco>"
    )
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.6, 90, 0
    return model, data, camera


def _width_px(image: np.ndarray) -> int:
    columns = np.flatnonzero((image.sum(axis=2) > 60).any(axis=0))
    return int(columns[-1] - columns[0])


@pytest.mark.requires_gl
def test_rendered_force_arrow_matches_a_ruler_of_the_same_length() -> None:
    model, data, camera = _bench()
    end = np.array([0.4, 0.0, 0.0])
    with _renderer(model, 240, 320) as renderer:
        renderer.update_scene(data, camera=camera)
        park.add_solid(
            renderer.scene,
            np.zeros(3),
            end,
            0.012,
            (1.0, 1.0, 1.0, 1.0),
            mj.mjtGeom.mjGEOM_CYLINDER,
        )
        ruler = _width_px(renderer.render())
        renderer.update_scene(data, camera=camera)
        wrench = np.array([400.0, 0, 0, 0, 0, 0])  # 0.4 m at 1 mm/N
        park.draw_grip(renderer.scene, np.zeros(3), wrench, 0.0)
        arrow = _width_px(renderer.render())
    assert arrow == pytest.approx(ruler, rel=0.06)


@pytest.mark.requires_gl
@pytest.mark.parametrize("elapsed,weight", [(0.0, 1.0), (0.06, 0.5), (0.2, 0.0)])
def test_grip_glyphs_stay_visible_in_front_of_the_golfer(
    elapsed: float, weight: float
) -> None:
    model, data, camera = _bench()
    wrench = np.array([300.0, 0, 0, 0, 0, 0])
    with _renderer(model, 240, 320) as renderer:

        def occluder() -> np.ndarray:
            renderer.update_scene(data, camera=camera)
            park.add_solid(  # a "forearm" wider than the arrow, nearer the camera
                renderer.scene,
                np.array([-0.1, -0.1, 0.0]),
                np.array([0.5, -0.1, 0.0]),
                0.06,
                (0.5, 0.2, 0.1, 1.0),
            )
            return renderer.render()

        before = occluder()
        after = park.composite_grip(
            renderer, data, camera, before, np.zeros(3), wrench, elapsed
        )
        opaque = park.composite_grip(
            renderer, data, camera, before, np.zeros(3), wrench, 0.0
        )
    covered = (opaque != before).any(axis=2)
    assert covered.sum() > 100  # the arrow shows through the occluder
    assert covered.mean() < 0.1  # and only the glyph pixels change
    expected = before + weight * (opaque.astype(float) - before)
    np.testing.assert_allclose(after.astype(float), expected, atol=1.0)


@pytest.mark.requires_gl
def test_flag_is_visible_past_the_golfers_head_down_the_line() -> None:
    ball = np.array([0.0, -0.75, 0.04])
    head = np.array([-0.02, -0.13, 1.66])
    cloud = np.array([head, ball, [0.3, 0.05, 0.0], [-0.3, -0.1, 0.0]])
    model = park.build_course(640, 1000, ball)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    camera = park.frame_player(cloud, 640, 1000, 1)
    with _renderer(model, 1000, 640) as renderer:
        renderer.update_scene(data, camera=camera)
        park.add_solid(renderer.scene, head, head, 0.1, (1.0, 1.0, 1.0, 1.0))
        image = renderer.render().astype(int)
    red = (image[:, :, 0] > 140) & (image[:, :, 0] - image[:, :, 1] > 60)
    assert red[:500].sum() >= 40  # a readable flag above the horizon


def test_ribbon_is_banked_to_show_in_both_views(scene: mj.MjvScene) -> None:
    path = np.array([[0.0, 0.0, 0.02], [20.0, 0.0, 5.0]])
    park.draw_flight(scene, path, "translucent_ribbon")
    along = (path[1] - path[0]) / np.linalg.norm(path[1] - path[0])
    for index in range(scene.ngeom - 1):
        width_axis, _, length_axis = scene.geoms[index].mat.T
        np.testing.assert_allclose(length_axis, along, atol=1e-6)
        assert width_axis @ along == pytest.approx(0.0, abs=1e-6)
        assert abs(width_axis[1]) > 0.5  # seen from behind (down the line)
        assert abs(width_axis[2]) > 0.5  # seen from the side (face on)


def test_ribbon_survives_a_vertical_segment(scene: mj.MjvScene) -> None:
    park.draw_flight(
        scene, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), "translucent_ribbon"
    )
    assert np.isfinite(scene.geoms[0].mat).all()
    assert abs(np.linalg.det(scene.geoms[0].mat) - 1.0) < 1e-6


@pytest.mark.requires_gl
def test_grip_layer_rejects_an_image_of_another_size() -> None:
    model, data, camera = _bench()
    with _renderer(model, 240, 320) as renderer, pytest.raises(ValueError):
        park.composite_grip(
            renderer,
            data,
            camera,
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.zeros(3),
            np.array([300.0, 0, 0, 0, 0, 0]),
            0.0,
        )
