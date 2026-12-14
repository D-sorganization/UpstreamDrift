"""Historical source and uncertainty contracts for four player candidates."""

import pytest

from src.shared.python.model_appearance.player_models import (
    player_appearance,
    player_profile,
)
from src.shared.python.model_appearance.schema import document_to_dict

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("player", "height", "mass"),
    [
        ("moe_norman", 1.7272, 80.0),
        ("john_schlee", 1.905, 77.1107029),
        ("johnny_miller", 1.8796, 77.1107029),
        ("lee_trevino", 1.7018, 83.91458845),
    ],
)
def test_historic_catalog_entry(player, height, mass):
    """Record the chosen candidate priors and a loadable appearance."""
    profile = player_profile(player)
    assert (profile["stature_m"], profile["mass_kg"]) == (height, mass)
    assert len(profile["sources"]) >= 2 and profile["limitations"]
    assert (
        document_to_dict(player_appearance(player))["schema_version"] == "appearance-v1"
    )


def test_moe_mass_is_explicitly_unknown():
    """Never present Moe Norman's mass as a sourced measurement."""
    profile = player_profile("moe_norman")
    assert profile["mass_status"] == "unknown"
    assert profile["mass_prior_bounds_kg"] == [75.0, 105.0]
    low, high = profile["mass_prior_bounds_kg"]
    assert low <= profile["mass_kg"] <= high
    assert any("unmeasured" in note for note in profile["limitations"])


def test_trevino_alternate_weight_has_a_dated_source():
    """Trace the 180 lb alternative to the 1971 guide, without changing the selected 1973 prior."""
    sources = player_profile("lee_trevino")["sources"]
    assert any(
        "1971_pgatour.pdf" in source["url"] and "180 lb" in source["values"]
        for source in sources
    )
