"""Clubhead MOI defaults must match the sourced driver specification.

Issue #17073 (Expert Panel audit UD-A-02): ``SwingState`` and ``ClubPreset``
defaulted to a clubhead moment of inertia of 5e-3 kg·m², ten times the
R&A/USGA driver limit of 5,900 g·cm² (5.9e-4 kg·m², Equipment Rules) and of
the ``DRIVER_MOI_KG_M2`` physical constant (4.5e-4 kg·m²) already used by
``ImpactParameters``. A tenfold inertia hides most of the off-centre
ball-speed loss: the normal effective mass is
``1 / (1/m + r²/I)``, so at a 20 mm horizontal strike the ball-speed ratio to
a centre strike is 0.968 for the driver spec but 0.997 for 5e-3.

These tests pin the defaults, the pipeline's rejection of unphysical inertia,
and the catalogue-derived iron preset against independently computed values.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.core.physics_constants import (
    DRIVER_MOI_KG_M2,
    GOLF_BALL_MASS_KG,
)
from src.shared.python.impact_parameters.club_impact import club_impact_for
from src.shared.python.physics.ball_launch_conditions import (
    LaunchConditions,
    TrajectoryPoint,
)
from src.shared.python.physics.swing_ball_flight_pipeline import (
    SwingBallFlightPipeline,
    SwingState,
)
from src.shared.python.physics.swing_optimizer import ClubPreset

pytestmark = pytest.mark.unit

#: R&A/USGA Equipment Rules cap on a wood-type head, 5,900 g·cm² in kg·m².
USGA_DRIVER_MOI_KG_M2 = 5.9e-4

_FACE_NORMAL = np.array([1.0, 0.0, 0.0])
_FORWARD_VELOCITY = np.array([45.0, 0.0, 0.0])
_OFFSET_20MM = np.array([0.020, 0.0])


class _MockFlightSimulator:
    """Minimal flight simulator so the pipeline runs without the Rust kernel."""

    def simulate_trajectory(
        self,
        launch: LaunchConditions,
        max_time: float = 10.0,
        dt: float = 0.01,
    ) -> list[TrajectoryPoint]:
        del max_time, dt
        return [
            TrajectoryPoint(
                time=t,
                position=np.array([launch.velocity * t, 0.0, 0.0]),
                velocity=np.array([launch.velocity, 0.0, 0.0]),
                acceleration=np.array([0.0, 0.0, -9.80665]),
                forces={},
            )
            for t in (0.0, 0.01, 0.02)
        ]


def _swing(impact_offset: np.ndarray | None = None) -> SwingState:
    return SwingState(
        clubhead_velocity=_FORWARD_VELOCITY.copy(),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=_FACE_NORMAL.copy(),
        impact_offset=impact_offset,
        engine_name="unit",
    )


def _ball_speed(impact_offset: np.ndarray | None) -> float:
    pipeline = SwingBallFlightPipeline(flight_simulator=_MockFlightSimulator())
    result = pipeline.run(_swing(impact_offset))
    return float(np.linalg.norm(result.impact_state.ball_velocity))


class TestSwingStateMoiDefault:
    """The default clubhead inertia is the sourced driver value."""

    def test_default_is_the_driver_spec(self) -> None:
        assert SwingState(
            clubhead_velocity=_FORWARD_VELOCITY.copy(),
            clubhead_angular_velocity=np.zeros(3),
            clubhead_orientation=_FACE_NORMAL.copy(),
        ).clubhead_moi == pytest.approx(float(DRIVER_MOI_KG_M2))

    def test_default_within_usga_driver_cap(self) -> None:
        swing = _swing()
        assert swing.clubhead_moi <= USGA_DRIVER_MOI_KG_M2

    @pytest.mark.skipif(
        bool(sys.flags.optimize), reason="contracts are disabled under -O"
    )
    def test_unphysical_inertia_is_rejected(self) -> None:
        swing = _swing()
        swing.clubhead_moi = 5e-3
        pipeline = SwingBallFlightPipeline(flight_simulator=_MockFlightSimulator())
        with pytest.raises(PreconditionError):
            pipeline.run(swing)

    def test_off_centre_speed_ratio_matches_effective_mass(self) -> None:
        # Independent closed form for the normal reduced mass: the ball's
        # rotational term vanishes because its CG lever arm is along the normal.
        inv_centre = 1.0 / _swing().clubhead_mass + 1.0 / GOLF_BALL_MASS_KG
        inv_offset = (
            1.0 / _swing().clubhead_mass
            + float((_OFFSET_20MM[0]) ** 2) / float(DRIVER_MOI_KG_M2)
            + 1.0 / GOLF_BALL_MASS_KG
        )
        expected_ratio = inv_centre / inv_offset
        measured_ratio = _ball_speed(_OFFSET_20MM) / _ball_speed(None)
        assert measured_ratio == pytest.approx(expected_ratio, abs=5e-4)
        assert measured_ratio == pytest.approx(0.9679, abs=5e-4)


class TestClubPresetMoi:
    """Presets carry sourced inertia, not a tenfold default."""

    def test_driver_preset_is_the_driver_spec(self) -> None:
        assert ClubPreset.driver().clubhead_moi == pytest.approx(
            float(DRIVER_MOI_KG_M2)
        )

    def test_iron_7_preset_comes_from_the_catalogue(self) -> None:
        iron = club_impact_for("iron7")
        assert iron is not None
        assert ClubPreset.iron_7().clubhead_moi == pytest.approx(iron.head_moi_kg_m2)

    def test_catalogue_inertias_stay_within_the_head_cap(self) -> None:
        iron = club_impact_for("iron7")
        assert iron is not None
        assert iron.head_moi_kg_m2 <= USGA_DRIVER_MOI_KG_M2
