"""Contact diagnostics must agree across sensors, force calculations and exports."""

import numpy as np
import pytest

from src.shared.python.physics.grip_contact_model import (
    ContactPoint,
    ContactState,
    GripContactExporter,
    GripContactModel,
    compute_grip_torque,
    compute_pressure_visualization,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def contact() -> ContactPoint:
    return ContactPoint(
        position=np.zeros(3, dtype=np.uint8),
        normal=np.array([0, 0, 1]),
        normal_force=2.0,
        tangent_force=np.array([0, 1, 0]),
        slip_velocity=np.zeros(3),
        state=ContactState.STICKING,
    )


def test_torque_uses_signed_lever_arms(contact: ContactPoint) -> None:
    center = np.array([1, 0, 0], dtype=np.uint8)
    # (-1, 0, 0) m crossed with (0, 1, 2) N.
    np.testing.assert_array_equal(compute_grip_torque([contact], center), [0, 2, -1])
    np.testing.assert_array_equal(compute_grip_torque([], center), np.zeros(3))


def test_axial_coordinates_can_be_negative(contact: ContactPoint) -> None:
    center = np.array([1, 0, 0], dtype=np.uint8)
    data = compute_pressure_visualization([contact], center, np.array([1, 0, 0]))
    np.testing.assert_array_equal(data.grip_axis_positions, [-1.0])
    np.testing.assert_array_equal(contact.position, [0, 0, 0])


def _model(velocity: np.ndarray) -> GripContactModel:
    model = GripContactModel()
    model.update_from_mujoco(
        contact_positions=np.zeros((1, 3)),
        contact_normals=np.array([[0, 0, 1]], dtype=np.int8),
        contact_forces=np.array([[0, 0, 10]]),
        contact_velocities=velocity.reshape(1, 3),
        body_names=["hand"],
        timestamp=0.25,
    )
    return model


@pytest.mark.parametrize(("tangent", "slipping"), [(0.0, False), (0.01, True)])
def test_force_reserve_does_not_hide_observed_slip(
    tangent: float, slipping: bool
) -> None:
    model = _model(np.array([tangent, 0, 1]))
    margin = model.check_slip_margin()
    assert margin["min_margin"] == 1.0
    assert margin["any_slipping"] is slipping
    step = GripContactExporter(model).capture_timestep()
    assert step is not None
    assert step.slip_ratio == float(slipping)
    np.testing.assert_allclose(step.slip_velocities, [tangent])


def test_export_promotes_integer_velocities_before_squaring() -> None:
    model = _model(np.array([12, 5, 0], dtype=np.int8))
    exporter = GripContactExporter(model)
    step = exporter.capture_timestep()
    assert step is not None
    np.testing.assert_array_equal(step.slip_velocities, [13.0])
    assert step.timestamp == 0.25
    assert step.num_slipping == 1
