"""Render presets are data only, with one default pointer."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from scripts.showcase_render import presets

pytestmark = pytest.mark.unit


def test_default_is_the_unchanged_legacy_renderer_and_all_presets_exist() -> None:
    data = presets.load()
    assert data["default"] == "legacy"
    assert set(data["presets"]) == {"legacy", "studio", "dressed", "mannequin"}
    expected = presets.Preset("legacy", "legacy", "rigid", None, None, False, False)
    assert presets.resolve(data) == presets.resolve(data, "legacy") == expected


def test_grid_and_joint_axes_toggle_independently() -> None:
    data = presets.load()
    base = presets.resolve(data, "mannequin")
    for key in ("grid", "joint_axes"):
        flip = {key: not getattr(base, key)}
        assert presets.resolve(data, "mannequin", **flip) == replace(base, **flip)


def test_mannequin_preset_has_studio_lighting_and_a_matte_material() -> None:
    preset = presets.resolve(presets.load(), "mannequin")
    lighting, material = preset.lighting, preset.material
    assert lighting == presets.resolve(presets.load(), "studio").lighting
    assert lighting is not None and material is not None
    assert lighting["view_transform"] == "AgX"
    assert {"key", "rim"} <= {light["role"] for light in lighting["lights"]}
    assert lighting["contact_shadows"]
    assert material["roughness"] == pytest.approx(0.6)
    assert material["subsurface"] == 0
    assert material["side_tint"] == pytest.approx(0.15)


@pytest.mark.parametrize(
    ("key", "bad", "message"),
    [
        *(("name", bad, "unknown preset") for bad in ("nope", "", 1, ["legacy"])),
        *((key, bad, key) for key in ("grid", "joint_axes") for bad in ("yes", 1, 0.0)),
        *(("data", bad, "needs the tables") for bad in (None, [], "legacy")),
    ],
)
def test_wrong_argument_is_rejected(key: str, bad: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        presets.resolve(**{"data": presets.load()} | {key: bad})


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("default",), "nope"),
        (("lighting",), None),
        (("materials",), []),
        (("lighting", "studio"), 5),
        (("lighting", "studio", "exposure"), {1}),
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
