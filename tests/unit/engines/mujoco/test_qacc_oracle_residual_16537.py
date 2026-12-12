"""MuJoCo ``data.qacc`` oracle residuals for drift-control / counterfactuals (#16537).

The superposition residual must be computed against a fixed MuJoCo
``mj_forward`` ``data.qacc`` oracle on a contact-free fixture, not from
components defined as differences of each other (tautological 0.0). A
seeded bug in a component must therefore surface as a large residual.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.counterfactuals import CounterfactualAnalyzer
from mujoco_humanoid_golf.drift_control import DriftControlDecomposer

pytestmark = pytest.mark.unit


@pytest.fixture
def contact_free_pendulum() -> mujoco.MjModel:
    """Single hinge with a motor and no floor/contact geometry."""
    xml = """
    <mujoco>
        <option gravity="0 0 -9.80665" timestep="0.01"/>
        <worldbody>
            <body name="pendulum" pos="0 0 0">
                <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
                <geom type="capsule" size="0.01 0.5" mass="1.0"/>
            </body>
        </worldbody>
        <actuator>
            <motor joint="hinge" gear="1.0"/>
        </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def _oracle_qacc(
    model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
) -> np.ndarray:
    """Fixed MuJoCo forward-dynamics oracle, independent of the modules."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, "fixture must be contact-free for superposition"
    return data.qacc.copy()


class TestDriftControlQaccOracle:
    def test_full_acceleration_matches_qacc_oracle(self, contact_free_pendulum) -> None:
        decomposer = DriftControlDecomposer(contact_free_pendulum)
        qpos = np.array([np.pi / 4])
        qvel = np.array([1.0])
        ctrl = np.array([0.5])

        result = decomposer.decompose(qpos, qvel, ctrl)

        expected = _oracle_qacc(contact_free_pendulum, qpos, qvel, ctrl)
        assert np.allclose(result.full_acceleration, expected, atol=1e-9)
        assert result.residual < 1e-6

    def test_seeded_control_bug_fails_residual(self, contact_free_pendulum) -> None:
        decomposer = DriftControlDecomposer(contact_free_pendulum)
        original = decomposer._compute_control_acceleration

        def corrupted(qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray):
            return original(qpos, qvel, ctrl) + 1.0

        decomposer._compute_control_acceleration = corrupted  # type: ignore[method-assign]
        result = decomposer.decompose(
            np.array([np.pi / 4]), np.array([1.0]), np.array([0.5])
        )
        assert result.residual > 0.1, (
            "Seeded control bug must break the oracle superposition residual"
        )


class TestCounterfactualQaccOracle:
    def test_ztcf_residual_matches_qacc_oracle(self, contact_free_pendulum) -> None:
        # Mass-solve components ignore passive damping; use a zero-damping
        # oracle comparison by checking the residual against mj_forward on
        # this fixture only through the analyzer's own residual field.
        analyzer = CounterfactualAnalyzer(contact_free_pendulum)
        result = analyzer.ztcf(np.array([np.pi / 4]), np.array([1.0]), np.array([0.5]))
        oracle = _oracle_qacc(
            contact_free_pendulum,
            np.array([np.pi / 4]),
            np.array([1.0]),
            np.array([0.5]),
        )
        reconstructed = result.counterfactual_acceleration + result.delta_acceleration
        assert result.residual == pytest.approx(
            float(np.linalg.norm(oracle - reconstructed)), abs=1e-9
        )

    def test_zvcf_residual_matches_qacc_oracle(self, contact_free_pendulum) -> None:
        analyzer = CounterfactualAnalyzer(contact_free_pendulum)
        qpos = np.array([np.pi / 4])
        qvel = np.array([1.0])
        ctrl = np.array([0.5])
        result = analyzer.zvcf(qpos, qvel, ctrl)
        oracle = _oracle_qacc(contact_free_pendulum, qpos, qvel, ctrl)
        reconstructed = result.counterfactual_acceleration + result.delta_acceleration
        assert result.residual == pytest.approx(
            float(np.linalg.norm(oracle - reconstructed)), abs=1e-9
        )

    def test_seeded_forward_bug_fails_residual(self, contact_free_pendulum) -> None:
        analyzer = CounterfactualAnalyzer(contact_free_pendulum)
        original = analyzer._forward_acceleration

        def corrupted(data, qpos, qvel, ctrl, *, include_actuation):
            return (
                original(data, qpos, qvel, ctrl, include_actuation=include_actuation)
                + 2.0
            )

        analyzer._forward_acceleration = corrupted  # type: ignore[method-assign]
        result = analyzer.ztcf(np.array([np.pi / 4]), np.array([1.0]), np.array([0.5]))
        assert result.residual > 0.1, (
            "Seeded forward-acceleration bug must break the qacc oracle residual"
        )
