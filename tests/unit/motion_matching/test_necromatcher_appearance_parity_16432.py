"""Appearance parity with motion held fixed for Necromatcher records (#16432).

One body spec, one club and one set of stored joint coordinates are used on
both sides; only the record's looks differ between the two compiled models.

Applied from a record: ``body_attire``, ``glove``, ``club_finish``, the head
settings and the two garment colours. Not applied: ``club_id`` (it names a
physical club, which changes mass and inertia) and ``shoe_material`` and
``era_theme``, which the appearance document has no field for.
"""

from __future__ import annotations

import copy
import functools
import json
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit

from src.engines.physics_engines.mujoco.python import body_skin_layer as layer
from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance import (
    body_skin_export as export,
)
from src.shared.python.model_appearance import document_from_dict, document_to_dict
from src.shared.python.model_appearance.player_models import player_appearance
from src.shared.python.motion_matching import club_models
from tests.unit.motion_matching.test_mujoco_body_skin import ADDRESS, SPEC, SWING

HEAD_FIELDS = ("cap_style", "cap_material", "hair_style", "facial_hair")
GARMENT_COLOURS = {"shirt_rgb": "polo_white", "trousers_rgb": "trousers_charcoal"}
KINEMATIC_ARRAYS = (
    "body_parentid",
    "body_pos",
    "body_quat",
    "body_ipos",
    "body_iquat",
    "body_mass",
    "body_inertia",
    "jnt_bodyid",
    "jnt_type",
    "jnt_pos",
    "jnt_axis",
    "jnt_range",
    "qpos0",
)


def _compile(spec: dict[str, Any], document: dict[str, Any]) -> str:
    return exporter.export_full_body_mjcf(
        json.dumps(spec).encode(), appearance=document_from_dict(document)
    )[0]


def _skinned_spec() -> dict[str, Any]:
    spec = copy.deepcopy(SPEC)
    spec["subject"]["body_visual_backend"] = export.SKINNED_BACKEND
    return spec


@functools.cache
def catalogue_model_xml(slug: str) -> str:
    """The golfer as the player catalogue already draws them."""
    return _compile(_skinned_spec(), document_to_dict(player_appearance(slug)))


def record_model_xml(record: dict[str, Any], club: Any = None) -> str:
    """The same golfer, spec and club wearing ``record``'s looks.

    ``club`` refits the spec; only the negative control passes it.
    """
    spec = _skinned_spec()
    if club is not None:
        spec = club_models.apply_club(spec, club)
    spec["subject"]["body_attire"] = record["body_attire"]
    document = document_to_dict(player_appearance(record["golfer_slug"]))
    document["glove"] = record["glove"]
    document["club_finish"] = record["club_finish"]
    document["head"] |= {k: record[k] for k in HEAD_FIELDS if k in record}
    materials = document.setdefault("materials", {})
    for key, name in GARMENT_COLOURS.items():
        materials[name] = materials.get(name, {}) | {"base_color": [*record[key], 1.0]}
    return _compile(spec, document)


def _posed_frames(model: Any) -> list[tuple[Any, Any]]:
    """World body frames at the address and every stored swing keyframe."""
    frames = []
    for change in ({}, *(SWING[name] for name in sorted(SWING))):
        data = mujoco.MjData(model)
        for joint, value in ADDRESS.items():
            data.qpos[model.joint(joint).qposadr[0]] = value
        for joint, delta in change.items():
            data.qpos[model.joint(joint).qposadr[0]] += delta
        mujoco.mj_forward(model, data)
        frames.append((data.xpos.copy(), data.xquat.copy()))
    return frames


def assert_motion_parity(before: Any, after: Any) -> None:
    """``after`` moves exactly as ``before``; neither model is modified.

    Raises ``AssertionError`` naming the first differing quantity.
    """
    for name in KINEMATIC_ARRAYS:
        assert np.array_equal(getattr(before, name), getattr(after, name)), name
    bodies = [before.body(i).name for i in range(before.nbody)]
    assert bodies == [after.body(i).name for i in range(after.nbody)], "bodies"
    joints = [before.joint(i).name for i in range(before.njnt)]
    assert joints == [after.joint(i).name for i in range(after.njnt)], "joints"
    pairs = zip(_posed_frames(before), _posed_frames(after), strict=True)
    for (xpos, xquat), (new_xpos, new_xquat) in pairs:
        assert np.array_equal(xpos, new_xpos), "posed body positions"
        assert np.array_equal(xquat, new_xquat), "posed body orientations"
    solid = {before.geom(i).name for i in range(before.ngeom)} - {""}
    assert layer.colliding_visual_geoms(after, solid) == [], "colliding geoms"
    digest = layer.seeded_rollout_digest
    assert digest(before) == digest(after), "seeded rollout"


CONTROL = {
    "golfer_slug": "tiger_woods",
    "body_attire": "sunday_red_2000",
    "club_finish": "titanium_975d",
    "glove": "lead",
    "cap_style": "none",
    "cap_material": "cap_black",
    "hair_style": "short_crop",
    "shirt_rgb": [0.7, 0.12, 0.14],
    "trousers_rgb": [0.08, 0.08, 0.09],
}


def _model(xml: str) -> Any:
    return mujoco.MjModel.from_xml_string(xml)


def test_parity_check_rejects_a_refitted_club() -> None:
    before = _model(catalogue_model_xml("tiger_woods"))
    after = _model(record_model_xml(CONTROL, club_models.HICKORY_PERSIMMON_1920S))
    with pytest.raises(AssertionError):
        assert_motion_parity(before, after)


@pytest.mark.parametrize("name", ["body_pos", "jnt_axis", "body_mass"])
def test_parity_check_rejects_a_changed_kinematic_array(name: str) -> None:
    xml = catalogue_model_xml("tiger_woods")
    after = _model(xml)
    getattr(after, name)[-1] += 0.01
    with pytest.raises(AssertionError, match=name):
        assert_motion_parity(_model(xml), after)
