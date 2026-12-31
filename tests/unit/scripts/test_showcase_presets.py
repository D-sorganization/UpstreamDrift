"""Render presets are data only, with one default pointer."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.showcase_render import presets

pytestmark = pytest.mark.unit


def test_default_is_the_unchanged_legacy_renderer_and_all_presets_exist() -> None:
    data = presets.load()
    assert data["default"] == "legacy"
    assert set(data["presets"]) == {"legacy", "studio", "dressed", "mannequin"}
    legacy = presets.resolve(data)
    assert legacy == presets.resolve(data, "legacy")
    assert legacy.name == legacy.renderer == "legacy"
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


@pytest.mark.parametrize("name", ["nope", "", 1, ["legacy"]])
def test_unknown_preset_is_rejected(name: Any) -> None:
    with pytest.raises(ValueError, match="unknown preset"):
        presets.resolve(presets.load(), name)


@pytest.mark.parametrize("bad", ["yes", 1, 0.0])
@pytest.mark.parametrize("toggle", ["grid", "joint_axes"])
def test_non_bool_toggle_is_rejected(toggle: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=toggle):
        presets.resolve(presets.load(), **{toggle: bad})


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("default",), "nope"),
        (("lighting",), None),
        (("materials",), []),
        (("presets", "studio"), {}),
        (("presets", "studio", "gird"), True),
        (("presets", "studio", "grid"), 1),
        (("presets", "studio", "renderer"), None),
        (("presets", "studio", "lighting"), "nope"),
        (("materials", "matte_grey", "grey"), float("nan")),
    ],
)
def test_malformed_data_is_rejected(path: tuple[str, ...], bad: Any) -> None:
    data = target = presets.load()
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(ValueError):
        presets.resolve(data)
