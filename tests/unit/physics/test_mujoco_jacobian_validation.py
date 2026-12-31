"""Check MuJoCo position Jacobians on the configuration manifold."""

import math

import numpy as np
import pytest

from src.shared.python.physics.physics_validation import PhysicsValidator

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


def _validator(joint: str) -> PhysicsValidator:
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
            <body>
                <joint type="{joint}"/>
                <geom type="sphere" size=".1"/>
                <body name="tip" pos=".4 -.2 .1"/>
            </body>
        </worldbody></mujoco>
    """)
    return PhysicsValidator(model, mj.MjData(model))


@pytest.mark.parametrize("joint", ["ball", "free", "hinge"])
def test_offset_body_jacobian_uses_velocity_coordinates(joint: str) -> None:
    validator = _validator(joint)
    model = validator.model
    data = validator.data
    tip = model.body("tip").id
    data.qvel[:] = np.linspace(0.2, 0.8, model.nv)
    mj.mj_integratePos(model, data.qpos, data.qvel, 0.7)
    mj.mj_forward(model, data)
    original = [a.copy() for a in (data.qpos, data.qvel, data.xpos)]

    result = validator.verify_jacobian(data.qpos, tip)
    assert result.body_id == tip
    assert result.passes, result.message
    assert result.jacobian_error < 1e-6
    for before, after in zip(original, (data.qpos, data.qvel, data.xpos), strict=True):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("epsilon", [True, 0.0, -0.01, math.nan, math.inf, 10**400])
def test_invalid_epsilon_is_rejected_before_stepping(epsilon: float) -> None:
    validator = _validator("ball")
    with pytest.raises(ValueError, match="epsilon"):
        validator.verify_jacobian(validator.data.qpos, 1, epsilon)


@pytest.mark.parametrize("qpos", [np.array([1.0]), np.array([np.nan, 0, 0, 0])])
def test_rejects_broadcast_or_nonfinite_positions(qpos: np.ndarray) -> None:
    with pytest.raises(ValueError, match="qpos"):
        _validator("ball").verify_jacobian(qpos, 1)


def test_body_id_cannot_be_a_boolean() -> None:
    validator = _validator("ball")
    with pytest.raises(ValueError, match="body_id"):
        validator.verify_jacobian(validator.data.qpos, True)
