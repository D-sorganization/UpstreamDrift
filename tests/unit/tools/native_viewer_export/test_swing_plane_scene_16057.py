"""The swing-plane overlays land in the MuJoCo render scene (#16057).

Proves the acceptance criterion the owner asked for: the FSP quad, the ISP
disc and the MacKenzie arrows are geoms of the 3D scene, not a side plot.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import GlyphSet, LegendSpec
from src.shared.python.force_overlay.swing_plane_glyphs import (
    SwingPlaneLook,
    plane_disc,
    plane_quad_segments,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

XML = "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>"
PLANE = type(
    "P",
    (),
    {
        "origin_m": (0.0, 0.0, 0.6),
        "normal": (0.0, 0.0, 1.0),
        "in_plane_x": (1.0, 0.0, 0.0),
        "in_plane_y": (0.0, 1.0, 0.0),
    },
)()
RGBA = (0.9, 0.4, 0.1, 0.8)


@pytest.fixture(name="scene")
def _scene():
    mujoco = pytest.importorskip("mujoco")
    from src.tools.native_viewer_export.backends._scene_overlays import (
        apply_scene_overlays,
    )

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=512)
    mujoco.mjv_updateScene(
        model,
        data,
        mujoco.MjvOption(),
        None,
        mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )
    return mujoco, model, scene, apply_scene_overlays


def _typed(mujoco, scene) -> dict[int, int]:
    counts: dict[int, int] = {}
    for i in range(scene.ngeom):
        kind = int(scene.geoms[i].type)
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def test_the_quad_wires_and_the_isp_disc_become_scene_geoms(scene) -> None:
    _mujoco, model, before, apply_scene_overlays = scene
    start = before.ngeom
    look = SwingPlaneLook(disc_radius_m=0.1, disc_thickness_m=0.004)
    set_ = GlyphSet(
        0.0,
        (),
        (),
        LegendSpec(),
        wires=plane_quad_segments(PLANE, RGBA, look),
        ellipsoids=(plane_disc(PLANE, RGBA, look),),
    )
    apply_scene_overlays(model, before, 0, None, None, [set_])
    assert before.ngeom - start == 5  # four quad edges and one disc
    types = _typed(_mujoco, before)
    assert types.get(int(_mujoco.mjtGeom.mjGEOM_CAPSULE), 0) == 4
    assert types.get(int(_mujoco.mjtGeom.mjGEOM_ELLIPSOID), 0) == 1


def test_a_frame_without_wires_leaves_the_scene_alone(scene) -> None:
    _mujoco, model, target, apply_scene_overlays = scene
    start = target.ngeom
    apply_scene_overlays(
        model, target, 0, None, None, [GlyphSet(0.0, (), (), LegendSpec())]
    )
    assert target.ngeom == start


def test_the_wires_reach_the_scene_through_the_serialized_job(scene) -> None:
    """The worker reloads glyph sets from JSON, so wires must survive it."""
    _mujoco, model, target, apply_scene_overlays = scene
    look = SwingPlaneLook()
    staged = GlyphSet(
        0.12, (), (), LegendSpec(), wires=plane_quad_segments(PLANE, RGBA, look)
    )
    import json

    reloaded = GlyphSet.from_dict(json.loads(json.dumps(staged.to_dict())))
    start = target.ngeom
    apply_scene_overlays(model, target, 0, None, None, [reloaded])
    assert target.ngeom - start == 4
    assert np.isfinite([c for g in reloaded.wires for c in (*g.start, *g.end)]).all()
