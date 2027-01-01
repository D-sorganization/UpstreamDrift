"""Controlled strikes with physical face orientation and zero extra loft."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.club_fitting.club_build import synthetic_build
from src.shared.python.physics.ball_launch_conditions import TrajectoryPoint
from src.shared.python.physics.shaft_contact import HoselDelivery
from src.shared.python.physics.swing_ball_flight_pipeline import (
    SwingBallFlightPipeline,
    SwingState,
    PipelineResult,
)

pytestmark = pytest.mark.unit
ROT = Rotation.from_euler("y", -12, degrees=True).as_matrix()


def delivery() -> HoselDelivery:
    return HoselDelivery(synthetic_build("driver"), ROT, (0.035, 0, 0))


def strike(toe: float, pose: HoselDelivery, loft: float = 0) -> PipelineResult:
    flight = Mock()
    flight.simulate_trajectory.return_value = [
        TrajectoryPoint(
            time=float(t),
            position=np.array([t * 40.0, 0.0, 0.0]),
            velocity=np.array([40.0, 0.0, -1.0]),
            acceleration=np.zeros(3),
            forces={},
        )
        for t in range(2)
    ]
    pipeline = SwingBallFlightPipeline(flight_simulator=flight, clamp_launch_spin=False)
    swing = SwingState(
        np.array([45.0, 0.0, 0.0]),
        np.zeros(3),
        ROT[:, 0],
        clubhead_loft_deg=loft,
        impact_offset=np.array([toe, 0.0]),
    )
    return pipeline.run(swing, hosel=pose)


def test_gear_and_launch() -> None:
    heel, centre, toe = (strike(x, delivery()) for x in (-0.014, 0.0, 0.014))
    assert centre.metadata["delivery_model"] == "replay"
    assert centre.metadata["spin_loft_deg"] == pytest.approx(12)
    assert centre.impact_state.ball_angular_velocity[2] == pytest.approx(0, abs=1e-9)
    assert (
        toe.impact_state.ball_angular_velocity[2]
        > 0
        > heel.impact_state.ball_angular_velocity[2]
    )
    assert toe.impact_state.ball_velocity[1] == pytest.approx(
        -heel.impact_state.ball_velocity[1]
    )
    assert abs(toe.impact_state.ball_velocity[1]) > 0.01
    assert centre.launch_conditions.velocity > toe.launch_conditions.velocity
    assert centre.impact_state.ball_velocity[2] > 0


def test_hosel_and_cg() -> None:
    pose = delivery()
    head = pose.club.head
    tilted = head.model_copy(
        update={"hosel_axis": (0.0, 0.8, 0.6), "cg_m": (-0.005, 0.002, 0.0)}
    )
    other = replace(pose, club=pose.club.model_copy(update={"head": tilted}))
    np.testing.assert_allclose(
        other.head_rotation @ tilted.hosel_axis, ROT[:, 1], atol=1e-12
    )
    np.testing.assert_allclose(
        other.head_rotation.T @ other.head_rotation, np.eye(3), atol=1e-12
    )
    assert np.linalg.det(other.head_rotation) == pytest.approx(1)
    assert abs(strike(0, other).impact_state.ball_angular_velocity[2]) > 1
    with pytest.raises(ValueError):
        strike(0, pose, 10.5)
    with pytest.raises(ValueError):
        replace(pose, shaft_rotation=-ROT)


def test_cross_inertia_and_tip_translation() -> None:
    pose = delivery()
    head = pose.club.head
    tensor = np.array(head.inertia_kg_m2)
    tensor[1, 2] = tensor[2, 1] = 0.00008
    changed = head.model_copy(
        update={
            "inertia_kg_m2": tuple(tuple(row) for row in tensor),
            "hosel_origin_m": (0.01, -0.03, 0.0),
        }
    )
    other = replace(pose, club=pose.club.model_copy(update={"head": changed}))
    np.testing.assert_allclose(other.tip_to_cg_m, -0.01 * ROT[:, 0], atol=1e-12)
    assert not np.allclose(
        strike(0.014, pose).impact_state.ball_angular_velocity,
        strike(0.014, other).impact_state.ball_angular_velocity,
    )


def test_reject_face_behind_cg() -> None:
    with pytest.raises(ValueError):
        strike(0, replace(delivery(), face_center_m=(-0.01, 0.0, 0.0)))


def test_reject_invalid_build() -> None:
    pose = delivery()
    head = pose.club.head.model_copy(update={"hosel_axis": (0.0, 2.0, 0.0)})
    with pytest.raises(ValueError):
        replace(pose, club=pose.club.model_copy(update={"head": head}))
