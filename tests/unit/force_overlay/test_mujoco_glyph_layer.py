"""The glyph layer's mask must not depend on what a reused geom slot held."""

import numpy as np
import pytest

from src.shared.python.force_overlay.renderers.mujoco_glyph_layer import glyph_mask

mujoco = pytest.importorskip("mujoco")

pytestmark = pytest.mark.unit


@pytest.mark.requires_gl
def test_mask_ignores_a_stale_segmentation_id() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(model)
    try:
        renderer = mujoco.Renderer(model, 120, 160)
    except (mujoco.FatalError, AttributeError, OSError, RuntimeError) as exc:
        pytest.skip(f"no MuJoCo GL context: {exc}")
    with renderer:
        renderer.update_scene(data)
        geom = renderer.scene.geoms[0]
        geom.segid = 1_000_000  # mjv_initGeom leaves whatever the slot held
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.ones(4, dtype=np.float32),
        )
        renderer.scene.ngeom = 1
        mask = glyph_mask(renderer)
    assert 0 < mask.mean() < 0.5
