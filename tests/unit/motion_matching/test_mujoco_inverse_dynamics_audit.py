"""#18075: structured ``mj_inverse`` consistency audit of computed torques."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.engines.physics_engines.mujoco.python.inverse_dynamics import (
    InverseDynamicsAudit,
    _finite_vector,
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
    realized = simulator.acceleration(q, v, seeded)[simulator.actuated]
    np.testing.assert_allclose(audit.actuator_delta, 0, atol=TOLERANCE_N_M)
    np.testing.assert_allclose(audit.acceleration_delta, realized - wanted)
    assert audit.status == "failed"


@pytest.mark.parametrize("dto", [False, True])
@pytest.mark.parametrize("kind", ["bool", "object", "overflow", "cycle", "deep"])
def test_invalid_vectors(simulator, dto, kind):
    audit = audit_inverse_dynamics_mj_inverse(simulator, *_state(simulator, 2.0))
    n = simulator.nv
    bad: Any = [0.0] * n
    error = "Type"
    if kind == "bool":
        bad[0] = True
    elif kind == "object":
        bad = np.array(bad, dtype=object)
        bad[0] = np.bool_(True)
    elif kind == "overflow":
        bad[0], error = 10**400, "NonFinite"
    else:
        error = "Input"
        if kind == "cycle":
            bad[0] = bad
        else:
            for _ in range(32):
                bad = [bad]
    with pytest.raises(ValueError) as exc:
        if dto:
            replace(audit, native_soft_constraint_force=bad)
        else:
            _finite_vector(bad, n, "tau")
    assert type(exc.value).__name__ == f"InverseDynamics{error}Error"


def test_state_and_receipt(simulator):
    q, v, wanted = _state(simulator, 2.0)
    tau = simulator.inverse_dynamics(q, v, wanted)
    target = simulator.acceleration(q, v, tau)
    data = simulator.adapter.data
    data.qpos[2] = 7
    buffers = (data.qpos, data.qvel, data.qacc, data.ctrl, data.qfrc_applied)
    saved = [x.copy() for x in buffers]
    audit = audit_inverse_dynamics_mj_inverse(simulator, q, v, target, tau=tau)
    for before, after in zip(saved, buffers, strict=True):
        np.testing.assert_array_equal(before, after)
    data.qpos[:] = q[simulator.dof_indices.argsort()]
    assert audit.passed
    receipt = replace(
        audit, actuator_delta=-np.zeros_like(audit.actuator_delta)
    ).to_dict()
    assert receipt["actuator_delta_linf"] == 0
    assert "-0.0" not in json.dumps(receipt["actuator_delta"], allow_nan=False)
    json.dumps(receipt, allow_nan=False)
    for size in (0, simulator.nv + 1):
        with pytest.raises(ValueError):
            replace(audit, native_soft_constraint_force=np.zeros(size))


@pytest.mark.parametrize("joint", ["free", "ball"])
def test_nonunit_quaternion(simulator, monkeypatch, joint):
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><joint type="{joint}"/><geom size="1"/></body></worldbody></mujoco>'
    )
    monkeypatch.setattr(simulator.adapter, "model", model)
    with pytest.raises(ValueError, match="quaternion"):
        audit_inverse_dynamics_mj_inverse(
            simulator, np.zeros(model.nq), np.zeros(model.nv), np.zeros(1)
        )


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
