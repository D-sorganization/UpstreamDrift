"""Tests for versioned RenderRigSettings schema and calibrated lighting (#15448)."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import render_rig_settings as rig
from src.engines.physics_engines.mujoco.python import scene_lighting as lighting

pytestmark = pytest.mark.unit


def _raw_settings() -> dict[str, Any]:
    """Read the default render_rig_settings.json payload."""
    return json.loads(rig.SETTINGS_PATH.read_text(encoding="utf-8"))


def test_load_default_render_rig_settings_and_immutability() -> None:
    """Default schema loads with provenance, units, bounds, and frozen types."""
    s = rig.load_render_rig_settings()
    assert s.schema_version == rig.SCHEMA_VERSION
    assert s.provenance.reference_fixture_id
    assert s.units["length"] == "m" and s.units["luminance"] == "srgb_luma_0_255"
    assert s.camera.zfar_m / s.camera.znear_m <= s.camera.max_depth_ratio
    assert s.shadow.shadowsize_texels & (s.shadow.shadowsize_texels - 1) == 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.schema_version = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("schema_version",), "render-rig-v0", "schema_version"),
        (("units", "length"), "cm", "units"),
        (("camera", "znear_m"), 0.0, "znear_m"),
        (("camera", "zfar_m"), 0.01, "zfar_m"),
        (("camera", "max_depth_ratio"), 100.0, "depth ratio"),
        (("camera", "fovy_deg"), 90.0, "fovy_deg"),
        (("camera", "default_distance_m"), 25.0, "distance_m"),
        (("lighting_ratios", "key_to_fill_ratio"), 9.0, "key_to_fill_ratio"),
        (("lighting_ratios", "key_to_rim_ratio"), 0.5, "key_to_rim_ratio"),
        (("shadow", "shadowsize_texels"), 3000, "power of two"),
        (("shadow", "offsamples"), -1, "offsamples"),
        (("reference_calibration", "max_clipped_share"), 1.5, "max_clipped_share"),
        (
            ("reference_calibration", "min_skin_luma_fraction_of_reference"),
            0.0,
            "min_skin_luma",
        ),
        (
            ("reference_calibration", "min_contrast_fraction_of_reference"),
            1.5,
            "min_contrast",
        ),
    ],
)
def test_invalid_render_rig_settings_are_rejected(
    tmp_path: Path, path: tuple[str, ...], value: Any, match: str
) -> None:
    """Fail closed with ValueError on schema, unit, ratio, or calibration violations."""
    raw = _raw_settings()
    node: dict[str, Any] = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    target = tmp_path / "render_rig_settings.json"
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        rig.load_render_rig_settings(target)


def test_from_scene_lighting_bridges_existing_settings() -> None:
    """Bridge helper extracts MuJoCo SceneLighting values without duplication."""
    sl = lighting.load_scene_lighting()
    b = rig.from_scene_lighting(sl)
    assert b.camera.znear_m == pytest.approx(sl.znear)
    assert b.camera.zfar_m == pytest.approx(sl.zfar)
    assert b.shadow.shadowsize_texels == sl.shadowsize
    assert b.shadow.shadowclip_extents == pytest.approx(sl.shadowclip)
    assert b.shadow.offsamples == sl.offsamples
    declared = rig.load_render_rig_settings().lighting_ratios
    assert b.lighting_ratios.key_to_fill_ratio == pytest.approx(
        declared.key_to_fill_ratio, abs=5e-4
    )
    assert b.lighting_ratios.key_to_rim_ratio == pytest.approx(
        declared.key_to_rim_ratio, abs=5e-4
    )
    want_clip = sl.acceptance["max_clipped_share"]
    assert b.reference_calibration.max_clipped_share == pytest.approx(want_clip)

    bad = copy.deepcopy(list(sl.studio))
    bad[1] = dataclasses.replace(bad[1], diffuse=(0.01, 0.01, 0.01))
    with pytest.raises(ValueError, match="key_to_fill_ratio"):
        rig.from_scene_lighting(dataclasses.replace(sl, studio=tuple(bad)), base=b)


def test_qualify_rendered_frame_passes_calibrated_skin() -> None:
    """Calibrated skin patch within luma, contrast, and clip bounds passes."""
    s = rig.load_render_rig_settings()
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    img[8:24, 8:24, :] = np.linspace(120, 220, 16, dtype=np.uint8)[:, None, None]
    mask[8:24, 8:24] = True
    v = rig.qualify_rendered_frame(img, mask, s)
    ref = s.reference_calibration
    want_luma = ref.reference_skin_target_luma * ref.min_skin_luma_fraction_of_reference
    want_ctr = ref.reference_contrast_spread * ref.min_contrast_fraction_of_reference
    assert (
        v.passed is True and v.reasons == () and v.clipped_share == pytest.approx(0.0)
    )
    assert v.calibrated_min_luma == pytest.approx(want_luma)
    assert v.calibrated_min_contrast == pytest.approx(want_ctr)
    assert v.mean_skin_luma >= want_luma and v.contrast_spread >= want_ctr


def test_qualify_rendered_frame_flags_clipped_dark_and_flat_frames() -> None:
    """Qualification rejects over-clipped, under-lit, and low-contrast frames."""
    s, mask = rig.load_render_rig_settings(), np.ones((16, 16), dtype=bool)
    clip_img = np.full((16, 16, 3), 252, dtype=np.uint8)
    v_clip = rig.qualify_rendered_frame(clip_img, mask, s)
    assert not v_clip.passed and any("clipped" in r for r in v_clip.reasons)
    dark = np.full((16, 16, 3), 30, dtype=np.uint8)
    dark[:8] = 70
    v_dark = rig.qualify_rendered_frame(dark, mask, s)
    assert not v_dark.passed and any("luma" in r for r in v_dark.reasons)
    flat_img = np.full((16, 16, 3), 170, dtype=np.uint8)
    v_flat = rig.qualify_rendered_frame(flat_img, mask, s)
    assert not v_flat.passed and any("contrast" in r for r in v_flat.reasons)


def test_qualify_rendered_frame_fail_closed_on_invalid_inputs() -> None:
    """Empty skin mask, mask shape mismatch, and non-RGB frames raise ValueError."""
    s = rig.load_render_rig_settings()
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="skin_mask"):
        rig.qualify_rendered_frame(img, np.zeros((16, 16), dtype=bool), s)
    with pytest.raises(ValueError, match="shape"):
        rig.qualify_rendered_frame(img, np.ones((8, 8), dtype=bool), s)
    bad_rgb = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB"):
        rig.qualify_rendered_frame(bad_rgb, np.ones((16, 16), dtype=bool), s)
