"""Synthetic energy and static compression checks for terrain landings."""

import numpy as np
import pytest

from src.shared.python.physics.terrain import Terrain, TerrainType, create_flat_terrain
from src.shared.python.physics.terrain_mixin import TerrainAwareSimulation, TerrainMixin

pytestmark = pytest.mark.unit

_POSITION = np.array([2.0, 2.0, 0.0])
_VELOCITY = np.array([3.0, 0.0, -4.0])


@pytest.fixture
def fairway() -> Terrain:
    return create_flat_terrain("flat", 5.0, 5.0, TerrainType.FAIRWAY)


@pytest.mark.parametrize("use_turf", [True, False])
@pytest.mark.parametrize("mass", [0.04593, 0.1])
def test_landing_accounts_for_all_incoming_energy(
    fairway: Terrain, use_turf: bool, mass: float
) -> None:
    simulation = TerrainAwareSimulation(fairway, use_compressible_turf=use_turf)
    landing = simulation.simulate_ball_landing(_POSITION, _VELOCITY, ball_mass=mass)
    absorbed = landing["energy_absorbed"]
    assert landing["impact_speed"] == 5.0
    assert absorbed + landing["energy_remaining"] == pytest.approx(0.5 * mass * 25)
    if use_turf:
        assert 0 < absorbed < 0.5 * mass * 16
    else:
        assert absorbed == 0.0


def test_static_lie_uses_the_landed_ball(fairway: Terrain) -> None:
    simulation = TerrainAwareSimulation(fairway)
    light = simulation.simulate_ball_landing(_POSITION, _VELOCITY, 0.025, 0.02)
    heavy = simulation.simulate_ball_landing(_POSITION, _VELOCITY, 0.05, 0.03)
    depth = heavy["lie_quality"]["sitting_depth"]
    assert depth > 0
    assert depth == pytest.approx(2 * light["lie_quality"]["sitting_depth"])
    assert heavy["lie_quality"]["playability_factor"] == pytest.approx(1 - depth / 0.06)


def test_disabling_turf_discards_previous_lie_model(fairway: Terrain) -> None:
    engine = TerrainMixin()
    engine.set_terrain(fairway)
    original = engine.get_lie_quality(2.0, 2.0)
    assert original["sitting_depth"] > 0
    engine.set_terrain(fairway, use_compressible_turf=False)
    assert engine.get_lie_quality(2.0, 2.0) == TerrainMixin().get_lie_quality(2.0, 2.0)
    engine.set_terrain(fairway)
    assert engine.get_lie_quality(2.0, 2.0) == original


@pytest.mark.parametrize("use_turf", [True, False])
@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf, True, 10**400])
def test_invalid_ball_properties_fail_before_contact(
    fairway: Terrain, use_turf: bool, bad: float
) -> None:
    simulation = TerrainAwareSimulation(fairway, use_compressible_turf=use_turf)
    with pytest.raises(ValueError, match="ball_mass"):
        simulation.simulate_ball_landing(_POSITION, _VELOCITY, ball_mass=bad)
    with pytest.raises(ValueError, match="ball_radius"):
        simulation.simulate_ball_landing(_POSITION, _VELOCITY, ball_radius=bad)
