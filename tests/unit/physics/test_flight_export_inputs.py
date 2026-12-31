"""Synthetic retained samples on both flight export paths."""

from typing import Any

import numpy as np
import pytest

from src.shared.python.physics import flight_models as fm
from src.shared.python.physics.ball_launch_conditions import (
    LaunchConditions,
    TrajectoryPoint,
)
from src.shared.python.physics.flight_trajectory_export import (
    flight_result_to_trajectory_record,
    pipeline_result_to_trajectory_record,
)
from src.shared.python.physics.impact_model import PostImpactState
from src.shared.python.physics.swing_ball_flight_pipeline import (
    PipelineResult,
    SwingState,
)

pytestmark = pytest.mark.unit


def _flight() -> fm.FlightResult:
    return fm.FlightResult(
        [
            fm.TrajectoryPoint(t, np.array([t, 0, 0]), np.array([1, 0, 0]))
            for t in (0.0, 1.0)
        ],
        "synthetic",
        coefficients={"drag": 0.2},
    )


def _pipeline() -> PipelineResult:
    velocity = np.array([1.0, 0, 0])
    zero = np.zeros(3)
    return PipelineResult(
        swing_state=SwingState(velocity, zero, velocity, engine_name="synthetic"),
        impact_state=PostImpactState(
            velocity, zero, zero, zero, 0.001, 0.02, np.zeros(2)
        ),
        launch_conditions=LaunchConditions(velocity=1, launch_angle=0),
        trajectory=[
            TrajectoryPoint(p.time, p.position, p.velocity, zero, {})
            for p in _flight().trajectory
        ],
        carry_m=1,
        max_height_m=0,
        flight_time_s=1,
        landing_angle_deg=0,
    )


@pytest.mark.parametrize("source", ["", " ", " sample", "sample\t", True, 42])
def test_explicit_source_must_be_a_trimmed_identifier(source: Any) -> None:
    error = ValueError if isinstance(source, str) else TypeError
    with pytest.raises(error, match="source_id"):
        flight_result_to_trajectory_record(_flight(), source_id=source)
    with pytest.raises(error, match="source_id"):
        pipeline_result_to_trajectory_record(_pipeline(), source_id=source)


def test_valid_records_keep_distinct_defaults_and_the_same_retained_samples() -> None:
    flight = flight_result_to_trajectory_record(_flight())
    pipeline = pipeline_result_to_trajectory_record(_pipeline())
    assert flight["source_id"] == "ud.flight_models:synthetic"
    assert pipeline["source_id"] == "ud.flight_models:SwingBallFlightPipeline:synthetic"
    assert pipeline["samples"] == flight["samples"]
    assert (
        pipeline_result_to_trajectory_record(_pipeline(), source_id="run-7")[
            "source_id"
        ]
        == "run-7"
    )


@pytest.mark.parametrize(
    "bad", ["123", b"123", [True, 0, 1], [1, "2", 3], {0: 1, 1: 2, 2: 3}]
)
def test_nonnumeric_vectors_cannot_turn_into_plausible_positions(bad: Any) -> None:
    flight = _flight()
    flight.trajectory[1].position = bad
    with pytest.raises(TypeError, match="position_m"):
        flight_result_to_trajectory_record(flight)


def test_unrepresentable_velocity_raises_a_field_error() -> None:
    pipeline = _pipeline()
    pipeline.trajectory[1].velocity = np.array([0, 10**400, 2], dtype=object)
    with pytest.raises(ValueError, match="velocity_mps"):
        pipeline_result_to_trajectory_record(pipeline)


@pytest.mark.parametrize("bad_time", [True, "1", 10**400])
def test_time_must_be_numeric_and_representable(bad_time: Any) -> None:
    result = _flight()
    result.trajectory[1].time = bad_time
    error = TypeError if isinstance(bad_time, (str, bool)) else ValueError
    with pytest.raises(error, match="time"):
        flight_result_to_trajectory_record(result)
