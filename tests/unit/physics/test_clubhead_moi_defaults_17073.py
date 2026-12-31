"""Clubhead inertia of the swing-to-flight pipeline is physical (#17073, UD-A-02).

Reference: a strike ``r`` off the head CG meets the effective normal mass
``M_e = 1 / (1/M + r^2/I)``, so the ball speed of a face-normal strike scales by
``[M_e / (M_e + m)] / [M / (M + m)]``. The USGA/R&A Equipment Rules (Part 2,
Section 4) cap a wood head at 5900 g cm^2 = 5.9e-4 kg m^2.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.shared.python.core.physics_constants import (
    DRIVER_MOI_KG_M2,
    GOLF_BALL_MASS_KG,
)
from src.shared.python.impact_parameters.club_impact import (
    SETTINGS_PATH,
    club_impact_for,
)
from src.shared.python.physics.ball_launch_conditions import TrajectoryPoint
from src.shared.python.physics.swing_ball_flight_pipeline import (
    SwingBallFlightPipeline,
    SwingState,
)
from src.shared.python.physics.swing_optimizer import ClubPreset

pytestmark = pytest.mark.unit

RULES_CEILING_KG_M2 = 5.9e-4


class _StubFlight:
    """Two-point flight: only the impact stage is under test."""

    def simulate_trajectory(self, launch, max_time=10.0, dt=0.01):
        return [
            TrajectoryPoint(
                time=t,
                position=np.array([100.0 * t, 0.0, 0.0]),
                velocity=np.array([100.0, 0.0, -1.0]),
                acceleration=np.zeros(3),
                forces={},
            )
            for t in (0.0, 1.0)
        ]


def _swing(**kw) -> SwingState:
    return SwingState(
        clubhead_velocity=np.array([50.0, 0.0, 0.0]),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=np.array([1.0, 0.0, 0.0]),
        **kw,
    )


def _ball_speed(**kw) -> float:
    pipeline = SwingBallFlightPipeline(flight_simulator=_StubFlight())
    return pipeline.run(_swing(**kw)).launch_conditions.velocity


def test_default_moi_is_the_driver_constant() -> None:
    assert _swing().clubhead_moi == float(DRIVER_MOI_KG_M2) <= RULES_CEILING_KG_M2


def test_optimizer_presets_use_the_club_specification() -> None:
    iron = club_impact_for("iron7")
    assert iron is not None
    assert ClubPreset.driver().clubhead_moi == float(DRIVER_MOI_KG_M2)
    assert ClubPreset.iron_7().clubhead_moi == iron.head_moi_kg_m2


def test_catalogue_inertia_is_scaled_from_the_driver_constant() -> None:
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    reference = settings["reference_head_moi_kg_m2"]
    assert reference == float(DRIVER_MOI_KG_M2)
    iron = club_impact_for("iron7")
    assert iron is not None
    assert 0.0 < iron.head_moi_kg_m2 < reference


def test_off_centre_speed_loss_matches_effective_mass() -> None:
    offset_m, ball = 0.020, float(GOLF_BALL_MASS_KG)
    mass = _swing().clubhead_mass
    effective = 1.0 / (1.0 / mass + offset_m**2 / float(DRIVER_MOI_KG_M2))
    expected = (effective / (effective + ball)) / (mass / (mass + ball))
    ratio = _ball_speed(impact_offset=np.array([offset_m, 0.0])) / _ball_speed()
    assert expected == pytest.approx(0.9679, abs=5e-4)
    assert ratio == pytest.approx(expected, abs=5e-4)


@pytest.mark.parametrize("moi", [5e-3, 0.0, -4.5e-4, float("nan"), float("inf")])
def test_unphysical_moi_is_rejected(moi: float) -> None:
    with pytest.raises(ValueError, match="clubhead_moi"):
        _ball_speed(clubhead_moi=moi)
