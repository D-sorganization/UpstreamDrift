"""Historical appearance candidates retain independent physical priors."""

import pytest

from src.shared.python.model_appearance.player_models import (
    player_appearance,
    player_profile,
)


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name,build,hair,curve,cheeks",
    [
        ("mac_ogrady", -0.45, "short_curls", 0.35, 0.5),
        ("tom_watson", -0.25, "side_swept", -0.2, -0.35),
        ("greg_norman_1986", -0.12, "swept_back", 0.2, 0.1),
        ("george_knudson", -0.25, "slick_part", 0.15, 0.25),
        ("moe_norman", 0.0, "short_crop", 0.0, -0.2),
        ("john_schlee", -0.55, "tousled_wave", 0.15, 0.35),
        ("johnny_miller", -0.4, "side_swept", -0.2, 0.4),
        ("lee_trevino", 0.25, "short_crop", -0.15, -0.2),
    ],
)
def test_candidate_detail_and_physical_prior(name, build, hair, curve, cheeks):
    """Keep independent frame priors while validating artistic head and build settings."""
    profile = player_profile(name)
    doc = player_appearance(name)
    assert doc.body_build == build
    assert doc.head.hair_style == hair
    assert doc.head.detail.nose_curve == curve
    assert doc.head.detail.cheek_bones == cheeks
    assert profile.get("frame_prior") == (
        None if name == "moe_norman" else {"method": "height_mass", "source_index": 0}
    )
    assert any("stylized" in entry.lower() for entry in profile["limitations"])


def test_watson_palette_preserves_merged_evidence():
    """Retain Watson's cited blue shirt and illustrative dark shoes."""
    profile = player_profile("tom_watson")
    assert profile["appearance"]["materials"]["polo_white"]["base_color"] == [
        0.25,
        0.43,
        0.65,
        1.0,
    ]
    assert profile["appearance"]["materials"]["shoe_leather"]["base_color"] == [
        0.06,
        0.06,
        0.07,
        1.0,
    ]
    assert any("360029" in source["url"] for source in profile["sources"])


@pytest.mark.timeout(600)
def test_candidate_skins_keep_native_reference_physics():
    """Compare native joint, inertia and dynamics arrays for all eight skins."""
    import json

    import numpy as np

    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    raw = json.dumps(reference_spec("driver")).encode()
    names = (
        "mac_ogrady",
        "tom_watson",
        "greg_norman_1986",
        "george_knudson",
        "moe_norman",
        "john_schlee",
        "johnny_miller",
        "lee_trevino",
    )
    expected = mujoco.MjModel.from_xml_string(export_full_body_mjcf(raw)[0])
    for name in names:
        actual = mujoco.MjModel.from_xml_string(
            export_full_body_mjcf(raw, appearance=player_appearance(name))[0]
        )
        for key in (
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_pos",
            "jnt_qposadr",
            "jnt_range",
        ):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
        for phase in (0.0, 0.03, -0.04):
            states = []
            for model in (expected, actual):
                state = mujoco.MjData(model)
                state.qpos[:] = model.qpos0 + phase
                state.qvel[:] = phase
                mujoco.mj_forward(model, state)
                states.append(state)
            for key in ("qM", "qfrc_bias", "qacc"):
                np.testing.assert_array_equal(
                    getattr(states[0], key), getattr(states[1], key)
                )
