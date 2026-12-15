"""Source, uncertainty and appearance contract for the twelve-golfer roster."""

import copy
import json

import pytest

from src.shared.python.model_appearance.player_catalog_validation import (
    EPIC_ROSTER,
    validate_catalog,
    validate_profile,
    validate_roster,
)
from src.shared.python.model_appearance.player_models import CATALOG, player_profile

pytestmark = pytest.mark.unit


@pytest.fixture
def profile():
    """A complete catalog entry that individual tests can damage."""
    return copy.deepcopy(player_profile("greg_norman_1986"))


def test_epic_roster_is_twelve_unique_players():
    """The harness covers exactly the twelve #15894 additions once each."""
    assert len(EPIC_ROSTER) == 12
    assert len(set(EPIC_ROSTER)) == 12


def test_catalog_passes_the_contract_and_contains_the_epic_roster():
    """Every shipped profile is valid and all twelve epic players are present."""
    assert validate_catalog() == []
    profiles = json.loads(CATALOG.read_text(encoding="utf-8"))["players"]
    assert set(EPIC_ROSTER) <= set(profiles)


def test_missing_roster_player_is_a_violation():
    """An incomplete roster is reported by player, never silently skipped."""
    profiles = {"tiger_woods": player_profile("tiger_woods")}
    assert [
        v.player for v in validate_roster(("tiger_woods", "moe_norman"), profiles)
    ] == ["moe_norman"]


@pytest.mark.parametrize(
    ("field", "damaged"),
    [
        ("display_name", ""),
        ("stature_m", 0),
        ("mass_kg", float("nan")),
        ("sources", []),
        ("limitations", []),
    ],
)
def test_required_profile_fields_are_enforced(profile, field, damaged):
    """Identity, dimensions, sources and uncertainty stay mandatory."""
    profile[field] = damaged
    assert any(v.field == field for v in validate_profile("greg_norman_1986", profile))


def test_source_urls_must_be_public_https(profile):
    """Only public https receipts count as catalog evidence."""
    profile["sources"][0]["url"] = "http://example.com/player"
    assert any(
        "https" in v.message for v in validate_profile("greg_norman_1986", profile)
    )


def test_height_mass_prior_requires_a_source_that_states_mass(profile):
    """A mass-derived build prior may not rest on a height-only source."""
    profile["sources"] = [
        {"url": "https://example.com/profile", "values": "6 ft 1 in", "era": "1986"}
    ]
    assert any(
        v.field == "frame_prior" for v in validate_profile("greg_norman_1986", profile)
    )


def test_unsourced_mass_must_be_documented_as_an_estimate():
    """Never present an unsourced mass as a measurement."""
    profile = copy.deepcopy(player_profile("moe_norman"))
    profile["limitations"] = ["Dimensions are approximate."]
    assert any(v.field == "mass_kg" for v in validate_profile("moe_norman", profile))


def test_moe_norman_keeps_an_unmeasured_mass_and_no_mass_prior():
    """The known unmeasured mass stays explicit and unused as a prior."""
    profile = player_profile("moe_norman")
    assert profile["frame_prior"] is None
    assert any(
        "unmeasured provisional modeling estimate" in note
        for note in profile["limitations"]
    )
    assert validate_profile("moe_norman", profile) == []


def test_invalid_appearance_is_reported(profile):
    """An out-of-range material colour is an appearance violation."""
    profile["appearance"]["materials"]["polo_white"]["base_color"] = [2.0, 0.0, 0.0]
    assert any(
        v.field == "appearance" for v in validate_profile("greg_norman_1986", profile)
    )


def test_duplicate_appearance_names_are_reported():
    """Two players cannot share one appearance document name."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    players = data["players"]
    players["greg_norman_1986"]["appearance"]["name"] = players["moe_norman"][
        "appearance"
    ]["name"]
    violations = validate_catalog(data)
    assert any(v.field == "appearance.name" for v in violations)
