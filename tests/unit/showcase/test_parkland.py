"""World-space checks on synthetic tee shots and grip loads (#17977)."""

import mujoco as mj
import numpy as np
import pytest

from src.shared.python.showcase import parkland as park
from src.shared.python.showcase.side_by_side_cli import EXIT_USAGE, main

pytestmark = pytest.mark.unit


@pytest.fixture
def scene() -> mj.MjvScene:
    return mj.MjvScene(mj.MjModel.from_xml_string("<mujoco/>"), maxgeom=150)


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
        arrow.pos + arrow.mat[:, 2] * arrow.size[2], grip + [0.2, 0, 0]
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
    assert scene.geoms[0].size[2] == pytest.approx(0.06)


def test_over_range_load_has_second_arrowhead(scene: mj.MjvScene) -> None:
    park.draw_grip(scene, np.zeros(3), np.array([1000.0, 0, 0, 0, 0, 0]), 0.0)
    assert scene.ngeom == 2
    assert 0 < scene.geoms[1].size[2] < scene.geoms[0].size[2] < 1
