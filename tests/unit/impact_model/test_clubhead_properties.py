"""ClubheadProperties: the frozen clubhead bundle ImpactSolverAPI accepts."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.physics.impact_model import (
    ClubheadProperties,
    ImpactSolverAPI,
    PreImpactState,
)

_VELOCITY = np.array([45.0, 1.0, -2.0])
_NORMAL = np.array([1.0, 0.0, 0.0])


@pytest.mark.unit
def test_defaults_match_the_pre_impact_state_defaults() -> None:
    """An empty bundle leaves PreImpactState's own defaults in place."""
    head = ClubheadProperties()
    assert head.mass == pytest.approx(0.200)
    assert head.optional_state_fields() == {}


@pytest.mark.unit
def test_bundle_is_frozen() -> None:
    """Options are immutable once built."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        ClubheadProperties().mass = 0.3  # type: ignore[misc]


@pytest.mark.unit
@pytest.mark.parametrize("mass", [0.0, -0.1, float("nan")])
def test_non_positive_mass_is_rejected(mass: float) -> None:
    """Clubhead mass must be a positive finite number."""
    with pytest.raises(ValueError, match="mass"):
        ClubheadProperties(mass=mass)


@pytest.mark.unit
def test_solve_impact_matches_an_equivalent_pre_impact_state() -> None:
    """solve_impact with a bundle equals solving the full PreImpactState."""
    omega = np.array([1.0, 2.0, 3.0])
    head = ClubheadProperties(
        mass=0.21, angular_velocity=omega, loft=0.2, lie=1.0, moi=4.5e-4
    )
    via_bundle = ImpactSolverAPI().solve_impact(
        0.0, _VELOCITY, _NORMAL, record=False, clubhead=head
    )
    pre = PreImpactState(
        clubhead_velocity=_VELOCITY,
        clubhead_angular_velocity=omega,
        clubhead_orientation=_NORMAL,
        ball_position=np.zeros(3),
        ball_velocity=np.zeros(3),
        ball_angular_velocity=np.zeros(3),
        clubhead_mass=0.21,
        clubhead_loft=0.2,
        clubhead_lie=1.0,
        clubhead_moi=4.5e-4,
    )
    direct = ImpactSolverAPI().solve_pre_impact_state(0.0, pre, record=False)
    np.testing.assert_allclose(via_bundle.ball_velocity, direct.ball_velocity)
    np.testing.assert_allclose(
        via_bundle.ball_angular_velocity, direct.ball_angular_velocity
    )


@pytest.mark.unit
def test_gear_effect_records_the_bundled_mass() -> None:
    """solve_with_gear_effect carries the bundled mass into the recorded event."""
    solver = ImpactSolverAPI()
    solver.solve_with_gear_effect(
        0.0,
        _VELOCITY,
        _NORMAL,
        np.array([0.01, 0.0]),
        clubhead=ClubheadProperties(mass=0.19),
    )
    (event,) = solver.recorder.get_all_events()
    assert event.pre_state.clubhead_mass == pytest.approx(0.19)
