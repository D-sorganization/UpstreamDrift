"""Occluded force/torque glyphs must not blink out behind the body (#16054).

The overlay data on ``driver_v2_bundle.npz`` is smooth after #16061 and #16294,
yet the rendered clip still blinks: the arrows and torque arcs are ordinary
depth-tested scene geoms, so a forearm or thigh sweeping across one hides it for
a frame or three and it pops back. On the default 1x face-on export the
``joint_actuator`` arc at the lead hip reads 20 px, 0, 0, 0, 18 px across frames
31-35 while the lead forearm passes in front of it. The worker now re-renders the
glyphs alone and blends them over the frame, so a hidden glyph shows through as a
ghost instead of vanishing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.force_overlay import contracts as fc
from src.shared.python.force_overlay import glyphs as fg
from src.tools.native_viewer_export import arrow_style
from src.tools.qc_gates.pixel_flicker_gate import GlyphKey, audit_decoded_roi_flicker

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
BUNDLE_PATH = (
    REPO_ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
CONTACT_RGBA = (0.0, 158 / 255, 115 / 255, 1.0)


def _keyed_px(frame: np.ndarray, kind: str) -> int:
    key = GlyphKey.for_kind(kind)
    diff = np.abs(frame.astype(int) - np.asarray(key.rgb)).max(axis=-1)
    return int((diff <= key.tolerance).sum())


# --- pure compositing -------------------------------------------------------


def test_composite_blends_only_inside_the_glyph_mask() -> None:
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        composite_occluded_glyphs,
    )

    frame = np.full((4, 4, 3), 200, np.uint8)
    glyph = np.zeros((4, 4, 3), np.uint8)
    glyph[1, 1] = (0, 100, 50)
    mask = np.zeros((4, 4), bool)
    mask[1, 1] = True

    out = composite_occluded_glyphs(frame, glyph, mask, 0.75)

    assert out.dtype == np.uint8 and out.shape == frame.shape
    assert tuple(out[1, 1]) == (50, 125, 88)
    assert np.array_equal(out[~mask], frame[~mask])
    assert np.array_equal(frame, np.full((4, 4, 3), 200, np.uint8)), "input mutated"


def test_composite_with_zero_alpha_is_identity() -> None:
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        composite_occluded_glyphs,
    )

    frame = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    out = composite_occluded_glyphs(
        frame, np.zeros_like(frame), np.ones((4, 4), bool), 0.0
    )
    assert np.array_equal(out, frame)


@pytest.mark.parametrize("alpha", [-0.1, 1.5, float("nan")])
def test_composite_rejects_alpha_outside_unit_interval(alpha: float) -> None:
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        composite_occluded_glyphs,
    )

    frame = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(ValueError, match="alpha"):
        composite_occluded_glyphs(frame, frame, np.ones((2, 2), bool), alpha)


def test_composite_rejects_mismatched_shapes() -> None:
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        composite_occluded_glyphs,
    )

    frame = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(ValueError, match="shape"):
        composite_occluded_glyphs(frame, np.zeros((3, 2, 3), np.uint8), None, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        composite_occluded_glyphs(frame, frame, np.ones((2, 3), bool), 0.5)


# --- the setting ------------------------------------------------------------


def test_occluded_glyph_alpha_is_a_unit_interval_setting() -> None:
    alpha = arrow_style.occluded_glyph_alpha()
    assert 0.0 < alpha <= 1.0


@pytest.mark.parametrize("value", [-0.5, 1.2, "0.7", None])
def test_occluded_glyph_alpha_rejects_bad_settings(
    tmp_path: Path, value: object
) -> None:
    doc = json.loads(arrow_style.ARROW_STYLE_PATH.read_text(encoding="utf-8"))
    doc["occluded_glyph_alpha"] = value
    path = tmp_path / "arrow_style_settings.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="occluded_glyph_alpha"):
        arrow_style.occluded_glyph_alpha(path)


# --- real MuJoCo rendering ----------------------------------------------------

_OCCLUDER_XML = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <light pos="0 -1 3" dir="0 0.3 -1"/>
    <camera name="front" pos="0 -2 0.5" xyaxes="1 0 0 0 0 1"/>
    <geom name="occluder" type="box" size="0.2 0.05 0.3" pos="0 -0.6 0.5"
          rgba="0.95 0.8 0.7 1"/>
  </worldbody>
</mujoco>
"""


def _arrow(x: float) -> fg.ArrowGlyph:
    return fg.ArrowGlyph(
        label="contact:grf_net",
        kind=fc.WrenchKind.CONTACT,
        tail_m=(x, 0.0, 0.3),
        tip_m=(x, 0.0, 0.7),
        head_base_m=(x, 0.0, 0.62),
        shaft_radius_m=0.02,
        head_radius_m=0.04,
        rgba=CONTACT_RGBA,
        magnitude=600.0,
        units="N",
        clamped=False,
    )


def _render_pair(x: float) -> tuple[np.ndarray, np.ndarray]:
    """``(depth-tested frame, ghosted frame)`` of one contact arrow at ``x``."""
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.force_glyphs import (
        add_glyphs_to_scene,
    )
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        ghost_occluded_glyphs,
    )

    model = mujoco.MjModel.from_xml_string(_OCCLUDER_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    glyphs = fg.GlyphSet(0.0, (_arrow(x),), (), ())  # type: ignore[arg-type]
    renderer = mujoco.Renderer(model, 240, 320)
    try:
        renderer.update_scene(data, camera="front")
        add_glyphs_to_scene(
            renderer.scene,
            glyphs,
            arrow_head_shaft_radii=arrow_style.head_span_shaft_radii(),
        )
        plain = renderer.render().copy()
        ghosted = ghost_occluded_glyphs(renderer, plain, glyphs, 0.7)
    finally:
        renderer.close()
    return plain, ghosted


def test_arrow_hidden_behind_geometry_shows_through_as_a_ghost() -> None:
    plain, ghosted = _render_pair(0.0)
    assert _keyed_px(plain, "contact") == 0, "precondition: the box hides the arrow"
    assert _keyed_px(ghosted, "contact") > 50


def test_visible_arrow_is_left_as_rendered() -> None:
    plain, ghosted = _render_pair(0.6)
    assert _keyed_px(plain, "contact") > 50, "precondition: the arrow is in view"
    assert _keyed_px(ghosted, "contact") >= _keyed_px(plain, "contact")
    assert int(np.abs(ghosted.astype(int) - plain.astype(int)).max()) <= 40


def test_ghost_pass_is_skipped_without_glyphs_or_alpha() -> None:
    from src.tools.native_viewer_export.backends._glyph_ghost import (
        ghost_occluded_glyphs,
    )

    frame = np.zeros((2, 2, 3), np.uint8)
    empty = fg.GlyphSet(0.0, (), (), ())  # type: ignore[arg-type]
    # No renderer call is made, so a sentinel object stands in for it.
    assert ghost_occluded_glyphs(object(), frame, empty, 0.7) is frame
    one = fg.GlyphSet(0.0, (_arrow(0.0),), (), ())  # type: ignore[arg-type]
    assert ghost_occluded_glyphs(object(), frame, one, 0.0) is frame


# --- real bundle, real worker -------------------------------------------------


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_driver_v2_face_on_hip_torque_arc_does_not_blink_behind_forearm() -> None:
    """Frames 28-37 of the default 1x face-on export through the real worker.

    Before the ghost pass the lead-hip ``joint_actuator`` arc is keyed at 20 px
    on frame 31, 0 px on frames 32-34 while the lead forearm crosses it, and
    18 px on frame 35; the calibrated pixel gate reports that dropout.
    """
    pytest.importorskip("mujoco")
    if not BUNDLE_PATH.exists():
        pytest.fail(f"Missing real bundle fixture: {BUNDLE_PATH}")
    from dataclasses import replace

    from src.shared.python.motion_matching.same_input import InputBundle
    from src.tools.native_viewer_export.backends.mujoco_native import (
        MuJoCoRendererBackend,
    )
    from src.tools.native_viewer_export.core import (
        ClipPlan,
        ExportSettings,
        SwingInput,
        _resampled,
    )
    from src.tools.native_viewer_export.overlay import build_overlay_feed

    bundle = InputBundle.load(BUNDLE_PATH)
    swing = SwingInput(
        bundle,
        bundle.reference_q,
        "driver_v2",
        "driver",
        bundle.reference_engine,
        v=bundle.reference_v,
    )
    feed, _ = build_overlay_feed(swing, "mujoco")
    settings = ExportSettings(fps=60, speeds=(1.0,))
    plan = ClipPlan(speed=1.0, suffix="1x", window=None)
    shown, shown_feed = _resampled(swing, feed, settings, plan)
    settings = replace(settings, views=("face_on",), multiview=False)
    frames = [
        tiles["face_on"]
        for tiles in MuJoCoRendererBackend().render(
            shown, settings, list(range(28, 38)), shown_feed
        )
    ]
    assert len(frames) == 10

    key = GlyphKey.for_kind("joint_actuator")
    result = audit_decoded_roi_flicker(
        np.stack(frames), {"lead_hip": (560, 320, 720, 420)}, glyph=key
    )
    counts = [_keyed_px(f[320:420, 560:720], "joint_actuator") for f in frames]
    assert min(counts) > 0, f"hip torque arc blinked out: {counts}"
    assert result.status == "pass", result.summary
