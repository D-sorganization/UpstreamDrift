"""add_panels_to_scene draws PanelGlyphs as thin oriented box geoms (#16057)."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.force_glyphs import (
    add_panels_to_scene,
)
from src.shared.python.force_overlay.glyphs import GlyphSet, LegendSpec, PanelGlyph

BOX = int(mujoco.mjtGeom.mjGEOM_BOX)


def _panel(**over):
    kw = {
        "centre": (0.1, 0.2, 0.5),
        "axes": np.eye(3),
        "half_extent_m": (0.9, 0.7),
        "rgba": (0.2, 0.6, 0.9, 0.4),
        "label": "plane:kwon_fsp",
    }
    kw.update(over)
    return PanelGlyph(**kw)


def _scene(maxgeom: int = 10):
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    return model, mujoco.MjvScene(model, maxgeom=maxgeom)


def test_panel_is_written_as_an_oriented_thin_box() -> None:
    _model, scene = _scene()
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    receipt = add_panels_to_scene(scene, [_panel(axes=rot)])
    assert (receipt.added, receipt.dropped) == (1, 0)
    geom = scene.geoms[0]
    assert int(geom.type) == BOX
    assert np.asarray(geom.pos) == pytest.approx((0.1, 0.2, 0.5))
    assert np.asarray(geom.size)[0] == pytest.approx(0.9)
    assert np.asarray(geom.size)[1] == pytest.approx(0.7)
    assert 0.0 < np.asarray(geom.size)[2] < 0.01
    assert np.asarray(geom.mat).reshape(3, 3) == pytest.approx(rot)


def test_scene_capacity_is_counted_and_not_written() -> None:
    _model, scene = _scene(maxgeom=1)
    add_panels_to_scene(scene, [_panel(), _panel()])
    receipt = add_panels_to_scene(scene, [_panel()])
    assert scene.ngeom == 1
    assert receipt.dropped == 1


def test_glyph_set_panels_reach_the_scene() -> None:
    _model, scene = _scene()
    add_panels_to_scene(scene, GlyphSet(0.0, (), (), LegendSpec()).panels)
    assert scene.ngeom == 0
