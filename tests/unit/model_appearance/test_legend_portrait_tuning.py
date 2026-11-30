"""Reference-tuned portrait contracts for the five delivered legends."""

import pytest

from src.shared.python.model_appearance.player_models import player_profile

pytestmark = pytest.mark.unit

LEGENDS = (
    "seve_ballesteros",
    "jack_nicklaus",
    "bobby_jones",
    "sam_snead",
    "byron_nelson",
)

#: The full bounded sculpt set from the shared face controls (#15847/#15855).
TUNED_MORPH_KEYS = {
    "width",
    "jaw",
    "nose",
    "mouth",
    "eyes",
    "cheeks",
    "chin",
    "brow",
    "nose_bridge",
    "nose_length",
    "nose_width",
    "eye_opening",
    "face_length",
    "ears",
}


@pytest.mark.parametrize("player", LEGENDS)
def test_legend_head_carries_the_tuned_sculpt(player):
    """Every legend keeps the reference-guided sculpt, not the generic default."""
    head = player_profile(player)["appearance"]["head"]
    assert set(head["morph"]) == TUNED_MORPH_KEYS
    assert head["morph"] != dict.fromkeys(TUNED_MORPH_KEYS, 0.0)
    assert head["hair_style"] in (
        "side_swept",
        "swept_back",
        "slick_part",
        "short_crop",
    )


def test_portrait_features_match_the_inspected_references():
    """Recorded owner-reviewed choices survive future preset edits."""
    heads = {p: player_profile(p)["appearance"]["head"] for p in LEGENDS}
    assert heads["seve_ballesteros"]["facial_hair"] == "moustache"
    assert heads["seve_ballesteros"]["hair_style"] == "side_swept"
    assert heads["jack_nicklaus"]["age_detail"] == 0.35
    assert heads["bobby_jones"]["hair_style"] == "slick_part"
    assert heads["sam_snead"]["age_detail"] == 1.0
    assert heads["sam_snead"]["cap_style"] == "straw_hat"
    assert heads["byron_nelson"]["cap_style"] == "none"
    assert len({tuple(heads[p]["morph"].items()) for p in LEGENDS}) == len(LEGENDS)


@pytest.mark.parametrize("player", LEGENDS)
def test_tuning_limitations_state_stylized_provenance(player):
    """Refined faces stay described as authored approximations, never scans."""
    limitations = " ".join(player_profile(player)["limitations"])
    assert "authored visual approximations" in limitations
    assert not any(
        phrase in limitations.lower()
        for phrase in ("face scan", "photogrammetric", "measured anatomy")
    )
