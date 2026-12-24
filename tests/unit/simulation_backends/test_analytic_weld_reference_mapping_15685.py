"""Pin the geometry and constants of the closed-form weld reference (#15685).

The reference and the provider share one set of helpers, so their agreement
cannot see an error in them. These tests build the mapping independently.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.simulation_backends.analytic_weld_reference import (
    TiltedClubOnHub,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


@pytest.mark.parametrize("theta", [0.7, -1.9])
def test_geometry_follows_the_hub_rotation(theta: float) -> None:
    case = TiltedClubOnHub()
    y_axis = np.array([0.0, 1.0, 0.0])
    hub = Rotation.from_rotvec(theta * y_axis).as_matrix()
    q, _ = case.state(theta, 0.0)

    com = hub @ (np.array([0.6, 0.1, 0.0]) + np.array([0.5, 0.05, 0.0]))
    np.testing.assert_allclose(case.com_m(theta), com, atol=1e-15)
    np.testing.assert_allclose(q[1:4], com, atol=1e-15)
    np.testing.assert_allclose(q[4:], theta * y_axis, atol=1e-15)
    rot, grip = case.frame_at(q)
    np.testing.assert_allclose(grip, hub @ [0.6, 0.1, 0.0], atol=1e-15)
    grip_frame = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
    np.testing.assert_allclose(rot, hub @ grip_frame, atol=1e-15)
    tilted = hub @ Rotation.from_rotvec([0.6, 0.0, 0.25]).as_matrix()
    inertia = tilted @ np.diag([0.09, 0.085, 0.002]) @ tilted.T
    np.testing.assert_allclose(case.mass_matrix(q)[4:, 4:], inertia, atol=1e-15)


def test_gravity_is_the_shared_constant() -> None:
    assert TiltedClubOnHub().gravity_m_s2 == float(GRAVITY_M_S2)
