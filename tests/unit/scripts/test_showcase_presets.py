"""Render presets are data only, with one default pointer."""

from __future__ import annotations

import copy

import pytest

from scripts.showcase_render import presets

pytestmark = pytest.mark.unit


def test_default_pointer_is_legacy_and_all_presets_exist() -> None:
    data = presets.load()
    assert data["default"] == "legacy"
    assert set(data["presets"]) == {"legacy", "studio", "dressed", "mannequin"}
    assert presets.resolve(data).name == "legacy"


def test_legacy_stays_the_unchanged_main_renderer() -> None:
    legacy = presets.resolve(presets.load(), "legacy")
    assert legacy.renderer == "legacy"
    assert legacy.lighting is None
    assert not legacy.grid and not legacy.joint_axes


def test_grid_and_joint_axes_toggle_independently() -> None:
    data = presets.load()
    base = presets.resolve(data, "mannequin")
    flipped = presets.resolve(data, "mannequin", grid=not base.grid)
    assert flipped.grid is not base.grid
    assert flipped.joint_axes is base.joint_axes
    only_axes = presets.resolve(data, "studio", joint_axes=True)
    assert only_axes.joint_axes
    assert only_axes.grid is presets.resolve(data, "studio").grid


def test_studio_uses_agx_with_key_and_rim_lights() -> None:
    lighting = presets.resolve(presets.load(), "studio").lighting
    assert lighting is not None
    assert lighting["view_transform"] == "AgX"
    assert {"key", "rim"} <= {light["role"] for light in lighting["lights"]}
    assert lighting["contact_shadows"]


def test_mannequin_material_is_matte_without_subsurface() -> None:
    material = presets.resolve(presets.load(), "mannequin").material
    assert material["roughness"] == pytest.approx(0.6)
    assert material["subsurface"] == 0
    assert material["side_tint"] == pytest.approx(0.15)


def test_unknown_preset_and_dangling_default_are_rejected() -> None:
    data = presets.load()
    with pytest.raises(ValueError, match="unknown preset"):
        presets.resolve(data, "nope")
    broken = copy.deepcopy(data)
    broken["default"] = "nope"
    with pytest.raises(ValueError, match="default"):
        presets.validate(broken)
