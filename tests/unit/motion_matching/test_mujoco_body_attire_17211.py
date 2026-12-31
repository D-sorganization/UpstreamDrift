"""The skinned golfer's garments are plain cloth in the attire's colours (#17211).

A MuJoCo skin has no texture coordinates, so a garment skin wearing the
library's noise-textured garment material is drawn speckled (MuJoCo 3.8) or
turf green (newer MuJoCo). Each garment skin wears its own plain material.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import defusedxml.ElementTree as ET
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import body_skin_layer as layer
from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import body_skin_export as export
from src.shared.python.model_appearance import body_skin_trim as trim
from src.shared.python.model_appearance import document_from_dict, library
from src.shared.python.model_appearance.body_skin_dress import Layer
from tests.unit.motion_matching.test_mujoco_body_skin import (
    ADDRESS,
    SPEC,
    SWING,
    _cached_xml,
    _plain_xml,
    _surface,
)

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit

GARMENTS = {"shirt": "polo_white", "trousers": "trousers_charcoal"}
TRIMS = trim.TRIMS
BELT = ("belt", "buckle")
PLACKET = ("placket", "buttons")
CREST = ("crest", "crest_mark")
RED = (0.6, 0.1, 0.1, 1.0)
CUSTOM = {"materials": {"polo_white": {"base_color": list(RED), "roughness": 0.85}}}


@functools.cache
def _export(body_attire: str | None, custom: bool = False) -> tuple[str, Any]:
    spec = copy.deepcopy(SPEC)
    spec["subject"]["body_visual_backend"] = export.SKINNED_BACKEND
    if body_attire is not None:
        spec["subject"]["body_attire"] = body_attire
    doc = {"schema_version": "appearance-v1", **(CUSTOM if custom else {})}
    return exporter.export_full_body_mjcf(
        json.dumps(spec).encode(), appearance=document_from_dict(doc)
    )


def _xml(body_attire: str | None, custom: bool = False) -> str:
    return _export(body_attire, custom)[0]


def _materials(xml: str) -> dict[str, dict[str, str]]:
    root = ET.fromstring(xml)
    named = {m.get("name", ""): dict(m.attrib) for m in root.iter("material")}
    for skin in root.iter("skin"):
        named[skin.get("name", "")] = named[skin.get("material", "")]
    return named


def _rgba(xml: str, skin: str) -> tuple[float, ...]:
    return tuple(float(v) for v in _materials(xml)[f"body_skin_{skin}"]["rgba"].split())


@pytest.mark.parametrize("body_attire", [None, attire.NO_ATTIRE])
def test_no_garment_skin_carries_a_texture(body_attire: str | None) -> None:
    xml = _xml(body_attire)
    model = mujoco.MjModel.from_xml_string(xml)
    for name in GARMENTS:
        material = _materials(xml)[f"body_skin_{name}"]
        assert not {"texture", "texrepeat", "texuniform"} & set(material), name
        skin = model.skin(f"body_skin_{name}")
        assert np.all(model.mat_texid[int(skin.matid[0])] == -1), name


def test_the_shirt_is_deep_navy_and_the_trousers_stay_charcoal() -> None:
    settings = attire.load_attire_settings()
    navy = settings.attires[settings.default].shirt_rgba
    assert _rgba(_xml(None), "shirt") == pytest.approx(navy, abs=1e-6)
    charcoal = library.MATERIALS["trousers_charcoal"].rgba
    assert _rgba(_xml(None), "trousers") == pytest.approx(charcoal, abs=1e-6)


def test_no_attire_keeps_the_document_polo_and_a_custom_colour_survives() -> None:
    white = library.MATERIALS["polo_white"].rgba
    assert _rgba(_xml(attire.NO_ATTIRE), "shirt") == pytest.approx(white, abs=1e-6)
    assert _rgba(_xml(None, custom=True), "shirt") == pytest.approx(RED, abs=1e-6)


def _skin_weights(model: Any, name: str) -> np.ndarray:
    """``(vertices, bodies)`` weights of skin ``name`` in the compiled model."""
    skin = model.skin(name)
    weights = np.zeros((int(skin.vertnum[0]), model.nbody))
    first = int(skin.boneadr[0])
    for bone in range(first, first + int(skin.bonenum[0])):
        start = int(model.skin_bonevertadr[bone])
        rows = slice(start, start + int(model.skin_bonevertnum[bone]))
        ids = model.skin_bonevertid[rows]
        weights[ids, model.skin_bonebodyid[bone]] = model.skin_bonevertweight[rows]
    return weights


def test_the_polo_adds_plain_trim_skins_that_move_with_the_shirt() -> None:
    xml, report = _export(None, False)
    model = mujoco.MjModel.from_xml_string(xml)
    names = [model.skin(i).name for i in range(model.nskin)]
    assert names[3:] == [f"body_skin_{name}" for name in TRIMS + BELT + PLACKET + CREST]
    shirt = _skin_weights(model, "body_skin_shirt")
    sources = report["visual_layer"]["body_skin"]["trim_sources"]
    for name in TRIMS:
        material = _materials(xml)[f"body_skin_{name}"]
        assert not {"texture", "texrepeat", "texuniform"} & set(material), name
        weights = _skin_weights(model, f"body_skin_{name}")
        if name.startswith("cuff_"):
            assert np.array_equal(weights, shirt[sources[name]]), name
    assert _rgba(xml, "collar") == _rgba(xml, "shirt")
    assert min(_rgba(xml, "collar_tip")[:3]) > 0.85
    for name in ("cuff_l", "cuff_r"):
        assert _rgba(xml, name) == pytest.approx((0.13, 0.31, 0.6, 1.0), abs=1e-6)


def test_the_collar_tracks_the_custom_shirt_colour() -> None:
    assert _rgba(_xml(None, custom=True), "collar") == pytest.approx(RED, abs=1e-6)


def test_the_belt_is_plain_black_with_a_grey_buckle_on_the_trousers_bones() -> None:
    xml = _xml(None)
    model = mujoco.MjModel.from_xml_string(xml)
    trousers = _skin_weights(model, "body_skin_trousers")
    sources = _export(None)[1]["visual_layer"]["body_skin"]["trim_sources"]
    for name in BELT:
        material = _materials(xml)[f"body_skin_{name}"]
        assert not {"texture", "texrepeat", "texuniform"} & set(material), name
        apart = _skin_weights(model, f"body_skin_{name}") - trousers[sources[name]]
        assert np.abs(apart.mean(axis=0)).max() < 1e-4, name
    assert not apart.any()  # the buckle moves as one piece; the belt is evened
    shine = [float(_materials(xml)[f"body_skin_{n}"]["specular"]) for n in BELT]
    assert shine[1] > 0.5 > shine[0]  # metal, not cloth
    assert max(_rgba(xml, "belt")[:3]) < 0.05 < 0.5 < min(_rgba(xml, "buckle")[:3])


def _swung(name: str, share: float = 1.0) -> dict[str, tuple[Any, Any]]:
    """The drawn skins at ``share`` of swing pose ``name``'s change from address."""
    pose = dict(ADDRESS)
    for joint, change in SWING[name].items():
        pose[joint] = pose.get(joint, 0.0) + share * change
    return _surface(mujoco.MjModel.from_xml_string(_xml(None)), pose)


def _apart(points: np.ndarray, surface: tuple[Any, Any]) -> np.ndarray:
    vertices, faces = surface
    solid = trim.closed_solid(Layer(vertices, np.empty((len(vertices), 0)), faces))
    return trim.signed_mesh_distances(points, solid)


KEYFRAMES = [("address", 1.0), ("top", 0.5), ("top", 1.0), ("impact", 1.0)]
KEYFRAMES += [("finish", 1.0)]


@pytest.mark.parametrize(("name", "share"), KEYFRAMES)
def test_the_placket_and_buttons_stay_on_the_shirt_in_a_swing(
    name: str, share: float
) -> None:
    """No vertex sinks into the shirt or the body, none lifts off with the shirt
    left behind, and no button sinks into the placket."""
    posed = _swung(name, share)
    strip, buttons = (posed[f"body_skin_{part}"][0] for part in PLACKET)
    for points, far in ((strip, 0.007), (buttons, 0.009)):
        shirt = _apart(points, posed["body_skin_shirt"])
        assert shirt.min() >= 0.0 and shirt.max() < far, (shirt.min(), shirt.max())
        assert _apart(points, posed["body_skin_skin"]).min() >= 0.0
    assert _apart(buttons, posed["body_skin_placket"]).min() >= 0.0


@pytest.mark.parametrize(("name", "share"), KEYFRAMES)
def test_the_crest_stays_on_the_left_chest_in_a_swing(name: str, share: float) -> None:
    """No vertex sinks into the shirt or the body or lifts off, the mark stays on
    the shield, and the crest is nearer the left sleeve than the right."""
    posed = _swung(name, share)
    shield, mark = (posed[f"body_skin_{part}"][0] for part in CREST)
    for points in (shield, mark):
        shirt = _apart(points, posed["body_skin_shirt"])
        assert shirt.min() >= 0.0 and shirt.max() < 0.005, (shirt.min(), shirt.max())
        assert _apart(points, posed["body_skin_skin"]).min() >= 0.0
        assert _apart(points, posed["body_skin_placket"]).min() > 0.015
    assert _apart(mark, posed["body_skin_crest"]).min() >= 0.0
    left, right = (
        np.linalg.norm(posed[f"body_skin_cuff_{side}"][0].mean(0) - shield.mean(0))
        for side in "lr"
    )
    assert left < right


def test_the_crest_is_an_off_white_shield_with_a_blue_mark_in_plain_cloth() -> None:
    xml = _xml(None)
    for name in CREST:
        material = _materials(xml)[f"body_skin_{name}"]
        assert not {"texture", "texrepeat", "texuniform"} & set(material), name
    assert min(_rgba(xml, "crest")[:3]) > 0.8
    red, _, blue, _ = _rgba(xml, "crest_mark")
    assert blue > 3.0 * red


def test_the_placket_is_plain_shirt_cloth_with_off_white_buttons() -> None:
    xml = _xml(None)
    model = mujoco.MjModel.from_xml_string(xml)
    for name in PLACKET:
        material = _materials(xml)[f"body_skin_{name}"]
        assert not {"texture", "texrepeat", "texuniform"} & set(material), name
    navy, cloth = np.array(_rgba(xml, "shirt")), np.array(_rgba(xml, "placket"))
    assert np.abs(cloth - navy).max() < 0.12 and cloth[2] > 2.0 * cloth[0]
    assert min(_rgba(xml, "buttons")[:3]) > 0.8
    red = _rgba(_xml(None, custom=True), "placket")  # follows a custom shirt
    assert red[0] > 4.0 * max(red[1:3])
    for disc in np.split(_skin_weights(model, "body_skin_buttons"), 2):
        assert np.ptp(disc, axis=0).max() == 0.0  # each button moves as one piece


@pytest.mark.parametrize("name", sorted(SWING))
def test_no_garment_comes_through_the_belt_in_a_swing(name: str) -> None:
    """The belt's inner face may sink a third of its 3 mm into the cloth."""
    posed = _swung(name)
    points = posed["body_skin_belt"][0]
    for garment in GARMENTS:
        apart = _apart(points, posed[f"body_skin_{garment}"])
        assert apart.min() >= -0.001, garment


@pytest.mark.parametrize(
    ("part", "skins"), [("belt", BELT), ("placket", PLACKET), ("crest", CREST)]
)
def test_the_belt_placket_or_crest_alone_changes_no_physics(
    monkeypatch: pytest.MonkeyPatch, part: str, skins: tuple[str, ...]
) -> None:
    """Bit-identical mass, inertia and rollout with the part taken off; a skin is
    not a geom, so none of it can touch anything."""
    dressed_xml = _xml(None)  # before the patch, so a cold cache stays dressed
    settings = attire.load_attire_settings()
    bare = dataclasses.replace(settings.attire(settings.default), **{part: None})
    settings = dataclasses.replace(settings, attires={settings.default: bare})
    monkeypatch.setattr(layer.attire, "load_attire_settings", lambda: settings)
    without = mujoco.MjModel.from_xml_string(_export.__wrapped__(None)[0])
    dressed = mujoco.MjModel.from_xml_string(dressed_xml)
    assert (dressed.nskin - without.nskin, dressed.ngeom) == (len(skins), without.ngeom)
    for name in ("body_mass", "body_inertia", "geom_contype", "geom_conaffinity"):
        assert np.array_equal(getattr(dressed, name), getattr(without, name)), name
    assert layer.seeded_rollout_digest(dressed) == layer.seeded_rollout_digest(without)


def test_no_attire_has_no_trim_skins() -> None:
    model = mujoco.MjModel.from_xml_string(_xml(attire.NO_ATTIRE))
    names = [model.skin(i).name for i in range(model.nskin)]
    assert names == ["body_skin_skin", "body_skin_shirt", "body_skin_trousers"]


def test_the_shared_library_garment_materials_are_untouched() -> None:
    """Geoms that share the library garment keep it exactly as before #17211."""
    skinned, loft = _materials(_xml(None)), _materials(_cached_xml(None))
    for garment in GARMENTS.values():
        name = f"mat_{garment}"
        assert skinned[name] == loft[name], name
        assert "texture" in skinned[name], name


def test_the_attire_changes_no_physics_and_adds_no_colliding_geom() -> None:
    plain = mujoco.MjModel.from_xml_string(_plain_xml())
    loft = mujoco.MjModel.from_xml_string(_cached_xml(None))
    dressed = mujoco.MjModel.from_xml_string(_xml(None))
    bare = mujoco.MjModel.from_xml_string(_xml(attire.NO_ATTIRE))
    for name in ("body_mass", "body_inertia"):
        for model in (loft, dressed, bare):
            assert np.array_equal(getattr(model, name), getattr(plain, name)), name
    assert (dressed.nskin, bare.nskin) == (3 + len(TRIMS + BELT + PLACKET + CREST), 3)
    digests = {layer.seeded_rollout_digest(m) for m in (plain, loft, dressed, bare)}
    assert len(digests) == 1, digests
    baseline = {plain.geom(i).name for i in range(plain.ngeom)} - {""}
    for model in (dressed, bare):
        assert layer.colliding_visual_geoms(model, baseline) == []
