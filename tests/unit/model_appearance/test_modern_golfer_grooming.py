"""Source-grounded grooming choices remain visual-only (#16001)."""

import pytest

from src.shared.python.model_appearance.player_models import (
    build_player_spec,
    player_appearance,
    player_profile,
)
from src.shared.python.model_appearance.schema import (
    document_to_dict,
    physics_spec_sha256,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("player", "cap_style", "hair_style", "hair_material"),
    [
        ("rory_mcilroy", "baseball_cap", "side_swept", "hair_dark_brown"),
        ("jon_rahm", "baseball_cap", "short_crop", "hair_dark_brown"),
        ("dustin_johnson", "none", "receding_crop", "hair_brown"),
        ("sergio_garcia", "none", "short_crop", "hair_dark_brown"),
    ],
)
def test_modern_portrait_grooming_is_sourced_and_visual_only(
    player, cap_style, hair_style, hair_material
):
    """Portrait cues are dated as unknown and never enter the physics spec."""
    profile = player_profile(player)
    appearance = document_to_dict(player_appearance(player))
    spec = build_player_spec(player)
    head = appearance["head"]

    portrait_sources = [
        source
        for source in profile["sources"]
        if "official pga tour profile portrait" in source["values"].lower()
    ]
    assert portrait_sources
    assert all("unknown" in source["era"].lower() for source in portrait_sources)
    assert head.get("cap_style", "none") == cap_style
    assert head.get("hair_style", "short_crop") == hair_style
    assert head.get("headwear_material", "hair_dark_brown") == hair_material
    assert head.get("facial_hair", "none") == "none"
    assert "appearance" not in spec
    assert physics_spec_sha256({**spec, "appearance": appearance}) == (
        physics_spec_sha256(spec)
    )


@pytest.mark.parametrize(
    ("player", "cue"),
    [
        ("jon_rahm", "beard"),
        ("dustin_johnson", "stubble"),
        ("sergio_garcia", "stubble"),
    ],
)
def test_unusable_beard_shell_is_not_presented_as_grooming_likeness(player, cue):
    """Current facial-hair shells are excluded when they read as a hard mask."""
    profile = player_profile(player)
    appearance = document_to_dict(player_appearance(player))

    assert appearance["head"].get("facial_hair", "none") == "none"
    assert any(
        cue in item.lower() and "not used" in item.lower()
        for item in profile["limitations"]
    )


def test_native_physics_check_is_one_player_per_item_within_unit_budget():
    """Each grooming physics item builds one player under the 60 s gate (#16158).

    Looping three players in one item took 45-54 s on the unit gate, and the
    thread-method timeout's ``os._exit`` killed the xdist worker. One player per
    item lets xdist spread the cost; the budget itself must not be raised.
    """
    marks = {
        mark.name: mark
        for mark in getattr(
            test_modern_grooming_changes_preserve_native_physics, "pytestmark", []
        )
    }
    assert "timeout" not in marks
    assert "parametrize" in marks
    argnames, cases = marks["parametrize"].args[:2]
    assert argnames[0] == "player"
    players = [case[0] for case in cases]
    assert len(players) == len(set(players)) >= 3


_COMPILED_MODEL_FIELDS = (
    "body_mass",
    "body_inertia",
    "body_pos",
    "body_quat",
    "jnt_type",
    "jnt_qposadr",
    "jnt_dofadr",
    "jnt_range",
    "qpos0",
)
_FORWARD_DYNAMICS_FIELDS = ("qM", "qfrc_bias", "qacc")


def _assert_same_native_physics(baseline, candidate):
    """Compiled mechanics and forward dynamics match at three probe states."""
    import mujoco
    import numpy as np

    for name in _COMPILED_MODEL_FIELDS:
        np.testing.assert_array_equal(getattr(baseline, name), getattr(candidate, name))
    for phase in (0.0, 0.03, -0.04):
        states = []
        for model in (baseline, candidate):
            data = mujoco.MjData(model)
            data.qpos[:], data.qvel[:] = model.qpos0 + phase, phase
            mujoco.mj_forward(model, data)
            states.append(data)
        for name in _FORWARD_DYNAMICS_FIELDS:
            np.testing.assert_array_equal(
                getattr(states[0], name), getattr(states[1], name)
            )


@pytest.mark.parametrize(
    ("player", "head_changes"),
    [
        ("rory_mcilroy", {"cap_style": "none"}),
        ("jon_rahm", {"cap_style": "none"}),
        (
            "dustin_johnson",
            {"hair_style": "short_crop", "headwear_material": "hair_dark_brown"},
        ),
    ],
)
def test_modern_grooming_changes_preserve_native_physics(player, head_changes):
    """Hair and cap geometry leave the compiled body's mechanics unchanged.

    One player per item keeps each item well inside the unit gate's 60 s
    thread timeout (#16158).
    """
    import json

    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.model_appearance.schema import document_from_dict

    spec = build_player_spec(player)
    raw = json.dumps(spec).encode()
    candidate_doc = player_appearance(player)
    baseline_doc = document_to_dict(candidate_doc)
    candidate_head = dict(baseline_doc["head"])
    baseline_doc["head"].update(head_changes)
    # Precondition: the baseline really differs in grooming, else the check is vacuous.
    assert baseline_doc["head"] != candidate_head
    baseline_xml, _ = export_full_body_mjcf(
        raw, appearance=document_from_dict(baseline_doc)
    )
    candidate_xml, _ = export_full_body_mjcf(raw, appearance=candidate_doc)
    assert baseline_xml != candidate_xml
    _assert_same_native_physics(
        mujoco.MjModel.from_xml_string(baseline_xml),
        mujoco.MjModel.from_xml_string(candidate_xml),
    )
