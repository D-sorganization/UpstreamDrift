"""Period attire presets, tie/sock skins, era clubs, and physics invariance (#16432)."""

from __future__ import annotations

import copy
import json
from typing import Any

import defusedxml.ElementTree as ET
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import body_skin_layer as skin_layer
from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance import (
    body_skin_attire as attire,
    body_skin_export as export,
    document_from_dict,
    library,
)
from src.shared.python.motion_matching import club_models
from tests.unit.motion_matching.test_mujoco_body_skin import SPEC, _plain_xml

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit
NEW_PRESETS = (
    "classic_1920s_knickers",
    "sunday_red_2000",
    "classic_1940s_pro",
    "classic_tour_polo",
    "modern_tour_athletic",
)


def _export(
    name: str, glove: str = "none", club: club_models.ClubSpec | None = None
) -> tuple[str, dict[str, Any]]:
    spec = copy.deepcopy(club_models.apply_club(SPEC, club) if club else SPEC)
    spec["subject"] |= {
        "body_visual_backend": export.SKINNED_BACKEND,
        "body_attire": name,
    }
    doc = {"schema_version": "appearance-v1", "glove": glove}
    return exporter.export_full_body_mjcf(
        json.dumps(spec).encode(), appearance=document_from_dict(doc)
    )


def _rgba(xml: str, name: str) -> tuple[float, ...]:
    root = ET.fromstring(xml)
    mats = {m.get("name", ""): m.get("rgba", "") for m in root.iter("material")}
    skin = next(s for s in root.iter("skin") if s.get("name") == f"body_skin_{name}")
    return tuple(float(v) for v in mats[skin.get("material", "")].split())


def test_all_period_attire_presets_and_default_load() -> None:
    s = attire.load_attire_settings()
    assert s.default == "tipped_polo" and {"tipped_polo", *NEW_PRESETS} <= set(
        s.attires
    )
    k = s.attire("classic_1920s_knickers")
    assert k.tie is not None and k.socks is not None
    assert (k.sleeve_fraction, k.trouser_end_fraction) == (0.88, 0.56)
    assert s.worn_dress_overrides(attire.NO_ATTIRE) == {}


def test_classic_1920s_knickers_skins_and_physics_invariance() -> None:
    plain = mujoco.MjModel.from_xml_string(_plain_xml())
    xml, _ = _export("classic_1920s_knickers")
    dressed = mujoco.MjModel.from_xml_string(xml)
    names = {dressed.skin(i).name for i in range(dressed.nskin)}
    need = (
        "shirt",
        "trousers",
        "collar",
        "belt",
        "placket",
        "buttons",
        "tie",
        "tie_knot",
        "socks",
        "sock_cuff",
    )
    assert {f"body_skin_{n}" for n in need} <= names
    assert (
        _rgba(xml, "shirt")[0] > 0.9
        and _rgba(xml, "tie")[0] > 0.35 > _rgba(xml, "tie")[1]
    )
    assert np.array_equal(dressed.body_mass, plain.body_mass)
    assert np.array_equal(dressed.body_inertia, plain.body_inertia)
    base = {plain.geom(i).name for i in range(plain.ngeom)} - {""}
    assert skin_layer.colliding_visual_geoms(dressed, base) == []
    assert skin_layer.seeded_rollout_digest(plain) == skin_layer.seeded_rollout_digest(
        dressed
    )


def test_sunday_red_2000_lead_glove_975d_physics_invariance() -> None:
    club = club_models.TIGER_2000_975D_X100
    plain = mujoco.MjModel.from_xml_string(
        exporter.export_full_body_mjcf(
            json.dumps(club_models.apply_club(SPEC, club)).encode()
        )[0]
    )
    xml, _ = _export("sunday_red_2000", glove="lead", club=club)
    dressed = mujoco.MjModel.from_xml_string(xml)
    names = {dressed.skin(i).name for i in range(dressed.nskin)}
    assert {"body_skin_shirt", "body_skin_placket", "body_skin_belt"} <= names
    assert (
        _rgba(xml, "shirt")[0] > 0.6
        and _rgba(xml, "shirt")[1] < 0.15
        and "glove_white" in xml
    )
    base = {plain.geom(i).name for i in range(plain.ngeom)} - {""}
    assert skin_layer.colliding_visual_geoms(dressed, base) == []
    assert skin_layer.seeded_rollout_digest(plain) == skin_layer.seeded_rollout_digest(
        dressed
    )


def test_era_clubs_and_finishes_preserve_canonical_driver_and_975d() -> None:
    assert club_models.DRIVER.length_m == pytest.approx(1.156)
    assert club_models.TIGER_2000_975D_X100.length_m == pytest.approx(43.5 * 0.0254)
    assert set(club_models.CLUBS) == {"driver", "iron7"}
    expected = {
        "hickory_persimmon_1920s": club_models.HICKORY_PERSIMMON_1920S,
        "classic_persimmon_steel": club_models.CLASSIC_PERSIMMON_STEEL,
        "modern_tour_driver": club_models.MODERN_TOUR_DRIVER,
    }
    for key, spec in expected.items():
        assert club_models.ERA_CLUBS[key] is spec
        assert club_models.apply_club(SPEC, spec)["club"]["length_m"] == pytest.approx(
            spec.length_m
        )
    for f in ("wood_hickory", "persimmon_mahogany", "titanium_975d", "modern_carbon"):
        assert f in library.CLUB_FINISHES and f in library.MATERIALS
    assert "shoe_oxford_twotone" in library.MATERIALS
