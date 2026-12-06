"""Scene lighting of the MuJoCo visual layer (#15299): settings and render quality.

The render tests measure ragged self-shadow (features narrower than a settings
window) and clipped skin as shares of the skin pixels, against settings bounds.
"""

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from defusedxml import ElementTree as ET

from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.engines.physics_engines.mujoco.python import scene_lighting as lighting
from src.shared.python.model_appearance import document_from_dict
from src.shared.python.motion_matching.full_body_v2_showpiece import SHOWPIECE_V2
from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FULL_BODY = ROOT / "docs/development/full_body_models/full_body_spec_v1.json"
RAW = json.loads(lighting.SETTINGS_PATH.read_text())


def _scene_xml() -> str:
    doc = document_from_dict({"schema_version": "appearance-v1"})
    return exporter.export_full_body_mjcf(FULL_BODY.read_bytes(), appearance=doc)[0]


def _numbers(text: str) -> list[float]:
    return [float(value) for value in text.split()]


def test_emitted_lights_and_quality_come_from_the_settings_file() -> None:
    settings = lighting.load_scene_lighting()
    root = ET.fromstring(_scene_xml())
    lights = {e.get("name"): e for e in root.iter("light")}
    assert list(lights) == [f"visual_{light.name}" for light in settings.studio]
    for light in settings.studio:
        element = lights[f"visual_{light.name}"]
        assert _numbers(element.get("diffuse")) == list(light.diffuse)
        assert _numbers(element.get("specular")) == list(light.specular)
        assert element.get("castshadow") == str(light.castshadow).lower()
    # Only the key light casts a shadow: a shadowed fill doubles every fringe.
    assert [light.name for light in settings.studio if light.castshadow] == ["key"]
    visual = root.find("visual")
    assert int(visual.find("quality").get("shadowsize")) == settings.shadowsize
    shadow_map = visual.find("map")
    assert float(shadow_map.get("shadowclip")) == settings.shadowclip
    assert float(shadow_map.get("shadowscale")) == settings.shadowscale
    assert float(shadow_map.get("zfar")) == settings.zfar
    head = settings.headlight["studio"]
    assert _numbers(visual.find("headlight").get("ambient")) == list(head["ambient"])


def test_light_position_follows_offset_height_and_ground_normal() -> None:
    world = lighting.ET.Element("worldbody")
    light = lighting.load_scene_lighting().studio[0]
    assert lighting.add_lights(world, np.array([0.0, 0.0, 1.0]), (light,)) == 1
    position_text = world[0].get("pos")
    direction_text = world[0].get("dir")
    assert position_text is not None
    assert direction_text is not None
    position = _numbers(position_text)
    assert position == [*light.offset_m, light.height_m]
    assert _numbers(direction_text) == [-value for value in position]


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("quality", "shadowsize"), 3000, "power of two"),
        (("quality", "offsamples"), -1, "offsamples"),
        (("map", "shadowclip"), 0.0, "shadowclip"),
        (("map", "shadowscale"), 1.5, "shadowscale"),
        (("map", "zfar"), 0.01, "zfar"),
        (("map", "haze"), 2.0, "haze"),
        (("rigs", "studio", 0, "diffuse"), [0.5, 0.5, 1.2], "diffuse"),
        (("rigs", "studio", 0, "specular"), [0.5, 0.5], "specular"),
        (("rigs", "studio", 0, "height_m"), 0.0, "height_m"),
        (("rigs", "studio", 0, "castshadow"), "yes", "castshadow"),
        (("rigs", "studio"), [], "at least one light"),
        (("acceptance", "max_clipped_share"), 1.5, "max_clipped_share"),
    ],
)
def test_invalid_settings_are_rejected(tmp_path, path, value, match) -> None:
    raw = copy.deepcopy(RAW)
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    target = tmp_path / "scene_lighting.json"
    target.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=match):
        lighting.load_scene_lighting(target)


def test_native_skin_mask_excludes_occluded_and_unchanged_pixels() -> None:
    with_skin = np.array([[1.0, 2.0], [3.0, 4.0]])
    without_skin = np.array([[2.0, 2.0], [2.0, 4.00000001]])
    mask = lighting.visible_native_body_mask(with_skin, without_skin)
    assert mask.tolist() == [[True, False], [False, False]]


def test_showpiece_metric_counts_every_native_body_layer() -> None:
    """Shirt and trousers are the visible skinned body and must be counted."""
    names = ("body_skin_skin", "body_skin_shirt", "body_skin_trousers", "brow")
    groups = lighting.native_body_group_ids(names)
    assert groups == (lighting.NATIVE_BODY_SKIN_GROUP,) * 3 + (0,)
    # Isolating only the bare skin layer leaves the clothed body out of the count.
    assert groups != (lighting.NATIVE_BODY_SKIN_GROUP, 0, 0, 0)


def test_lighting_pixel_count_includes_native_body_pixels() -> None:
    """Native-body pixels join the geom mask before any lighting comparison."""
    with_body = np.array([[1.0, 2.0], [3.0, 4.0]])
    without_body = np.array([[2.0, 2.0], [3.0, 5.0]])
    native = lighting.visible_native_body_mask(with_body, without_body)
    geom = np.array([[False, False], [True, False]])
    counted = lighting.union_skin_pixels(geom, native)
    assert native.tolist() == [[True, False], [False, True]]
    assert counted.tolist() == [[True, False], [True, True]]
    assert int(counted.sum()) == int(native.sum()) + 1


def test_native_body_groups_reject_a_scene_without_a_body_skin() -> None:
    with pytest.raises(ValueError, match="native body skin"):
        lighting.native_body_group_ids(("hair",))


def test_native_body_groups_reject_a_bare_string() -> None:
    with pytest.raises(TypeError, match="sequence"):
        lighting.native_body_group_ids("body_skin_skin")


def test_visible_native_body_mask_rejects_a_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        lighting.visible_native_body_mask(np.ones((2, 2)), np.ones((1, 2)))


class NativeSkinContractError(Exception):
    """The native skinned body is missing or contributes nothing measurable.

    Deliberately not an ``AssertionError`` so the deferred lighting-bound
    expected failures below cannot absorb a native-skin regression.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NativeSkinContractError(message)


def _skin_mask(mujoco, model, segmentation) -> np.ndarray:
    skin = np.zeros(model.ngeom + 1, dtype=bool)
    for geom in range(model.ngeom):
        material = model.geom_matid[geom]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)
        skin[geom] = material >= 0 and (name or "").startswith("mat_skin")
    is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return is_geom & skin[np.clip(segmentation[..., 0], -1, model.ngeom - 1)]


def _skin_names(mujoco, model) -> tuple[str, ...]:
    """Skin names in model order. A nameless skin is an empty string."""
    kind = mujoco.mjtObj.mjOBJ_SKIN
    return tuple(
        mujoco.mj_id2name(model, kind, index) or "" for index in range(model.nskin)
    )


def _isolate_native_body(mujoco, model, options) -> None:
    """Put every native body skin on one group and leave that group visible.

    Preconditions: ``model.nskin > 0``. ``NativeSkinContractError`` when the
    model has no ``body_skin_*`` layer.
    """
    try:
        groups = lighting.native_body_group_ids(_skin_names(mujoco, model))
    except ValueError as exc:
        raise NativeSkinContractError(str(exc)) from exc
    model.skin_group[:] = groups
    options.skingroup[lighting.NATIVE_BODY_SKIN_GROUP] = 1


def _measure(mujoco, model, bounds) -> dict[str, float]:
    """Ragged-shadow and clipped shares of the skin over the acceptance views.

    When the model has a native body, every ``body_skin_*`` layer is counted
    and those pixels are required before the shares are returned.
    """
    ndimage = pytest.importorskip("scipy.ndimage")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    width, height = bounds["image_size_px"]
    try:
        renderer = mujoco.Renderer(model, height, width)
    except (RuntimeError, ValueError, OSError) as error:
        pytest.skip(f"no offscreen GL: {error}")
    window = int(bounds["ragged_window_px"])
    kernel: np.ndarray = np.ones((window, window), dtype=bool)
    totals = dict.fromkeys(("ragged", "inner", "clipped", "skin", "native"), 0)
    options = mujoco.MjvOption()
    original_groups = model.skin_group.copy()
    body_group = lighting.NATIVE_BODY_SKIN_GROUP
    if model.nskin:
        _isolate_native_body(mujoco, model, options)
    camera = mujoco.MjvCamera()
    scene = renderer.scene
    try:
        for azimuth, elevation, distance in bounds["views_azimuth_elevation_distance"]:
            camera.lookat[:] = data.xpos[1]
            camera.azimuth, camera.elevation = azimuth, elevation
            camera.distance = distance
            frames = []
            for shadow in (1, 0):
                renderer.update_scene(data, camera=camera, scene_option=options)
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
                frames.append(renderer.render().astype(float))
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera, scene_option=options)
            mask = _skin_mask(mujoco, model, renderer.render())
            renderer.disable_segmentation_rendering()
            if model.nskin:
                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=camera, scene_option=options)
                with_skin = renderer.render().copy()
                options.skingroup[body_group] = 0
                renderer.update_scene(data, camera=camera, scene_option=options)
                without_skin = renderer.render().copy()
                options.skingroup[body_group] = 1
                renderer.disable_depth_rendering()
                native = lighting.visible_native_body_mask(with_skin, without_skin)
                totals["native"] += int(native.sum())
                mask = lighting.union_skin_pixels(mask, native)
            lit, unshadowed = frames
            shadowed = (unshadowed - lit).mean(axis=2) > bounds["shadow_step_levels"]
            thin = shadowed & ~ndimage.binary_opening(shadowed, kernel)
            thin |= ndimage.binary_closing(shadowed, kernel) & ~shadowed
            inner = ndimage.binary_erosion(mask, kernel)
            totals["ragged"] += int((thin & inner).sum())
            totals["inner"] += int(inner.sum())
            totals["clipped"] += int(
                (mask & (lit.max(axis=2) >= bounds["clip_level"])).sum()
            )
            totals["skin"] += int(mask.sum())
    finally:
        model.skin_group[:] = original_groups
        renderer.close()
    if model.nskin:
        _require(totals["native"] > 0, "native skinned body contributed no pixels")
        _require(
            totals["skin"] >= totals["native"],
            "native skinned body pixels were excluded from the count",
        )
    _require(totals["inner"] > bounds["min_skin_px"], "too few skin pixels measured")
    return {
        "ragged": totals["ragged"] / totals["inner"],
        "clipped": totals["clipped"] / totals["skin"],
        "native": float(totals["native"]),
        "skin": float(totals["skin"]),
    }


@pytest.mark.requires_gl
@pytest.mark.parametrize("sun", [False, True], ids=["spot", "sun"])
def test_lit_skin_has_no_ragged_shadow_and_is_not_clipped(sun: bool) -> None:
    """``sun``: lights made directional, as a wide outdoor render does."""
    mujoco = pytest.importorskip("mujoco")
    bounds = lighting.load_scene_lighting().acceptance
    model = mujoco.MjModel.from_xml_string(_scene_xml())
    if sun:
        model.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    shares = _measure(mujoco, model, bounds)
    assert shares["ragged"] <= bounds["max_ragged_shadow_share"], shares
    assert shares["clipped"] <= bounds["max_clipped_share"], shares


_SHOWPIECE_LIGHTING_XFAIL = (
    "Refs #15448: showpiece lighting is not visually qualified. Native body "
    "pixels are counted first; the acceptance bounds stay deferred."
)


def _showpiece_shares(
    sun: bool,
) -> tuple[dict[str, float], Mapping[str, Any]]:
    """Measure the actual native export, including its visible skinned body."""
    mujoco = pytest.importorskip("mujoco")
    spec = json.loads(SHOWPIECE_V2.read_text(encoding="utf-8"))
    spec["subject"].update(
        body_visual_backend="skinned_cc0", body_skin_profile="showpiece"
    )
    xml, _ = build_scene_xml(json.dumps(spec).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    _require(model.nskin > 0, "showpiece export has no native skin")
    if sun:
        model.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    bounds = lighting.load_scene_lighting().acceptance
    return _measure(mujoco, model, bounds), bounds


@pytest.mark.requires_gl
@pytest.mark.parametrize("sun", [False, True], ids=["spot", "sun"])
def test_showpiece_native_skin_is_present_and_measured(sun: bool) -> None:
    """Not deferred: a missing or zero-pixel native body must fail normally."""
    shares, _ = _showpiece_shares(sun)
    assert shares["native"] > 0
    assert shares["skin"] >= shares["native"]
    assert shares["ragged"] >= 0.0
    assert shares["clipped"] >= 0.0


@pytest.mark.requires_gl
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_SHOWPIECE_LIGHTING_XFAIL)
@pytest.mark.parametrize("sun", [False, True], ids=["spot", "sun"])
def test_showpiece_native_skin_meets_lighting_bounds(sun: bool) -> None:
    """Deferred lighting qualification; only the bound comparisons may xfail."""
    shares, bounds = _showpiece_shares(sun)
    assert shares["ragged"] <= bounds["max_ragged_shadow_share"], shares
    assert shares["clipped"] <= bounds["max_clipped_share"], shares
