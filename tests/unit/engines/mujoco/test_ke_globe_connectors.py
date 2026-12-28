"""Check native connector slots without requiring an OpenGL context (#17570)."""

import mujoco
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.ke_globe_scene import (
    GrfPlateOutline,
    add_com_rgb_axes_to_scene,
    add_grf_plate_outlines_to_scene,
)

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]


@pytest.mark.parametrize("overlay", ["axes", "plate"])
@pytest.mark.parametrize("capacity", [2, 5])
def test_connectors_reset_reused_scene_slots(overlay: str, capacity: int) -> None:
    """Old mesh and material IDs must never reach the renderer on an arrow."""
    scene = mujoco.MjvScene(
        mujoco.MjModel.from_xml_string("<mujoco/>"), maxgeom=capacity
    )
    scene.ngeom = 1
    for geom in scene.geoms:
        geom.matid = 7
        geom.dataid = 11

    if overlay == "axes":
        drawn = add_com_rgb_axes_to_scene(scene, (0.0, 0.0, 0.0), np.eye(3))
        colors = [(1.0, 0.2, 0.2, 0.95), (0.2, 0.9, 0.2, 0.95), (0.2, 0.4, 1.0, 0.95)]
        width, length = 0.004, 0.18
    else:
        plate = GrfPlateOutline(
            corners_m=(
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
            )
        )
        drawn = add_grf_plate_outlines_to_scene(scene, [plate])
        colors = [plate.rgba] * 4
        width, length = 0.003, 1.0

    assert drawn == min(capacity - 1, len(colors))
    assert scene.ngeom == drawn + 1
    assert scene.geoms[0].matid == 7
    for index in range(drawn):
        geom = scene.geoms[index + 1]
        assert (geom.matid, geom.dataid) == (-1, -1)
        assert geom.type == mujoco.mjtGeom.mjGEOM_ARROW
        assert geom.size[0] == pytest.approx(width)
        assert geom.size[2] == pytest.approx(length)
        np.testing.assert_allclose(geom.rgba, colors[index])
