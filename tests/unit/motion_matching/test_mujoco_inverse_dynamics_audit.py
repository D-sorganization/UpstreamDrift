"""#18075: structured ``mj_inverse`` consistency audit of computed torques."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.engines.physics_engines.mujoco.python.inverse_dynamics import (
    InverseDynamicsAudit,
    audit_inverse_dynamics_mj_inverse,
    inverse_dynamics_mj_inverse,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    FullBodySimulator,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        importlib.util.find_spec("mujoco") is None, reason="mujoco not installed"
    ),
]

SPEC_PATH = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/full_body_spec_v1.json"
)
OFFSET_N_M = 1.0
TOLERANCE_N_M = 1e-6
# The plant's regularized KKT solve leaves a measured 9e-4 weld residual here
# (#18075); the audit reports it rather than hiding it.
WELD_RESIDUAL_BOUND = 2e-3


@pytest.fixture(scope="module")
def simulator() -> FullBodySimulator:
    if not SPEC_PATH.is_file():
        pytest.skip("Full-body spec missing")
    return FullBodySimulator(NativeMujocoFullBodyModel(SPEC_PATH.read_bytes()))


def _state(sim: FullBodySimulator, height: float) -> tuple[np.ndarray, ...]:
    """A moving state; ``height`` 1.0 m loads the feet, 2.0 m is airborne."""
    rng = np.random.default_rng(11)
    q = np.zeros(sim.nv)
    q[2] = height
    q[6:] = 0.02
    v = sim.consistent_velocity(q, rng.uniform(-0.1, 0.1, size=sim.nv))
    wanted = rng.uniform(-0.5, 0.5, size=sim.actuated.size)
    return q, v, wanted


@pytest.mark.parametrize("height", [1.0, 2.0])
def test_clean_torques_are_consistent(simulator, height) -> None:
    q, v, wanted = _state(simulator, height)
    audit = audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted)
    assert isinstance(audit, InverseDynamicsAudit)
    np.testing.assert_allclose(audit.actuator_delta, 0.0, atol=TOLERANCE_N_M)
    np.testing.assert_allclose(audit.root_wrench_residual, 0.0, atol=TOLERANCE_N_M)
    assert audit.root_wrench_residual.shape == (6,)
    assert audit.weld_acceleration_residual.shape == (6,)
    assert audit.weld_acceleration_residual_norm <= WELD_RESIDUAL_BOUND
    assert audit.actuator_delta.shape == (simulator.actuated.size,)


@pytest.mark.parametrize("height", [1.0, 2.0])
def test_seeded_offset_is_recovered(simulator, height) -> None:
    q, v, wanted = _state(simulator, height)
    seeded = inverse_dynamics_mj_inverse(simulator, q, v, wanted)
    joint = simulator.actuated[3]
    seeded[joint] += OFFSET_N_M
    audit = audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted, tau=seeded)
    expected = np.zeros(simulator.actuated.size)
    expected[3] = OFFSET_N_M
    np.testing.assert_allclose(audit.actuator_delta, expected, atol=TOLERANCE_N_M)


def test_legacy_function_does_not_detect_seeded_offset(simulator, monkeypatch) -> None:
    """The unchanged legacy entry point returns an offset torque without complaint."""
    q, v, wanted = _state(simulator, 2.0)
    clean = inverse_dynamics_mj_inverse(simulator, q, v, wanted)
    joint = simulator.actuated[3]
    original = simulator.inverse_dynamics

    def offset_inverse(*args):
        tau = original(*args)
        tau[joint] += OFFSET_N_M
        return tau

    monkeypatch.setattr(simulator, "inverse_dynamics", offset_inverse)
    tampered = inverse_dynamics_mj_inverse(simulator, q, v, wanted)
    assert tampered[joint] - clean[joint] == pytest.approx(OFFSET_N_M)


def test_labels_and_coordinates(simulator) -> None:
    q, v, wanted = _state(simulator, 1.0)
    audit = audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted)
    assert audit.actuated_coordinates == tuple(
        simulator.names[i] for i in simulator.actuated
    )
    assert audit.root_coordinates == simulator.names[:6]
    assert "hard" in audit.plant_constraint_model
    assert "soft" in audit.native_constraint_model
    assert audit.native_soft_constraint_force.shape == (simulator.nv,)
    with pytest.raises(ValueError):
        audit.actuator_delta[0] = 1.0


@pytest.mark.parametrize(
    "bad_tau", [np.zeros(3), np.full(1, np.nan)], ids=["shape", "nan"]
)
def test_rejects_bad_torques(simulator, bad_tau) -> None:
    q, v, wanted = _state(simulator, 2.0)
    with pytest.raises(ValueError, match="tau"):
        audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted, tau=bad_tau)


def test_rejects_nonzero_root_torque(simulator) -> None:
    q, v, wanted = _state(simulator, 2.0)
    tau = np.zeros(simulator.nv)
    tau[0] = 1.0
    with pytest.raises(ValueError, match="root"):
        audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted, tau=tau)


def test_rejects_non_finite_state(simulator) -> None:
    q, v, wanted = _state(simulator, 2.0)
    q[7] = np.inf
    with pytest.raises(ValueError, match="q"):
        audit_inverse_dynamics_mj_inverse(simulator, q, v, wanted)
