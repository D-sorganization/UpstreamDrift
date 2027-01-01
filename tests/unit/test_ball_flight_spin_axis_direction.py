"""Issue #18320: spin-axis tilt sign must match the drawn curve direction.

Flight-model frame (``UnifiedLaunchConditions.get_spin_vector``, UD-07): x
downrange, y left, z up. Positive ``spin_axis_tilt_deg`` adds sidespin about
+Z, so the Magnus force pushes the ball toward +Y (left, draw/hook for a
right-handed golfer); negative tilt curves it right (fade/slice).
"""

from __future__ import annotations

import pytest

from src.api.routes.ball_flight import BallFlightSimulationRequest
from src.shared.python.physics.flight_models import FlightModelRegistry, FlightModelType
from src.shared.python.ux.field_metadata import (
    DEFAULT_FIELD_METADATA_PATH,
    load_registry,
)

pytestmark = pytest.mark.unit

TILT_DEG = 20.0


def _lateral(model_type: FlightModelType, tilt_deg: float) -> float:
    request = BallFlightSimulationRequest(spin_axis_tilt_deg=tilt_deg)
    result = FlightModelRegistry.get_model(model_type).simulate(
        request.to_launch_conditions(), max_time=10.0, dt=0.05
    )
    assert result.lateral_deviation is not None
    return float(result.lateral_deviation)


@pytest.mark.parametrize("model_type", list(FlightModelType))
def test_tilt_sign_matches_curve_direction(model_type: FlightModelType) -> None:
    positive = _lateral(model_type, TILT_DEG)
    negative = _lateral(model_type, -TILT_DEG)
    assert positive > 1.0  # +tilt curves left (+Y)
    assert negative < -1.0  # -tilt curves right (-Y)
    assert positive == pytest.approx(-negative, rel=1e-6)


@pytest.mark.parametrize("model_type", list(FlightModelType))
def test_zero_tilt_flies_straight_without_wind(model_type: FlightModelType) -> None:
    assert abs(_lateral(model_type, 0.0)) < 0.5


def test_spin_axis_tilt_help_matches_flight_model_convention() -> None:
    field = load_registry(DEFAULT_FIELD_METADATA_PATH).get("ball_flight.spin_axis_tilt")
    text = f"{field.short_help} {field.long_help}".lower()
    clause = text.split("positive tilt", 1)[1].split("negative", 1)[0]
    assert "left" in clause and "draw" in clause
    assert "fade" not in clause and "curves it right" not in clause
