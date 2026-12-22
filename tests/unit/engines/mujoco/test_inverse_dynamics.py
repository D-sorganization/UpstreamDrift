"""Comprehensive tests for inverse dynamics module."""

import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest
from engine_core.mujoco_compat import full_mass_matrix
from mujoco_humanoid_golf.inverse_dynamics import (
    ForceDecomposition,
    InverseDynamicsAnalyzer,
    InverseDynamicsResult,
    InverseDynamicsSolver,
    RecursiveNewtonEuler,
    export_inverse_dynamics_to_csv,
)
from mujoco_humanoid_golf.models import DOUBLE_PENDULUM_XML


class TestInverseDynamicsResult:
    """Tests for InverseDynamicsResult dataclass."""

    def test_inverse_dynamics_initialization(self) -> None:
        """Test result initialization."""
        torques = np.array([1.0, -0.5])
        result = InverseDynamicsResult(joint_torques=torques)

        np.testing.assert_array_equal(result.joint_torques, torques)
        assert result.constraint_forces is None
        assert result.is_feasible is True
        assert result.residual_norm == 0.0

    def test_initialization_with_decomposition(self) -> None:
        """Test initialization with force decomposition."""
        torques = np.array([1.0, -0.5])
        inertial = np.array([0.8, -0.3])
        coriolis = np.array([0.1, -0.1])
        gravity = np.array([0.1, -0.1])

        result = InverseDynamicsResult(
            joint_torques=torques,
            inertial_torques=inertial,
            coriolis_torques=coriolis,
            gravity_torques=gravity,
        )

        np.testing.assert_array_equal(result.inertial_torques, inertial)
        np.testing.assert_array_equal(result.coriolis_torques, coriolis)
        np.testing.assert_array_equal(result.gravity_torques, gravity)


class TestForceDecomposition:
    """Tests for ForceDecomposition dataclass."""

    def test_inverse_dynamics_initialization(self) -> None:
        """Test force decomposition initialization."""
        total = np.array([1.0, -0.5])
        inertial = np.array([0.8, -0.3])
        coriolis = np.array([0.1, -0.1])
        centrifugal = np.array([0.05, -0.05])
        gravity = np.array([0.05, -0.05])

        decomp = ForceDecomposition(
            total=total,
            inertial=inertial,
            coriolis=coriolis,
            centrifugal=centrifugal,
            gravity=gravity,
        )

        np.testing.assert_array_equal(decomp.total, total)
        np.testing.assert_array_equal(decomp.inertial, inertial)


class TestInverseDynamicsSolver:
    """Tests for InverseDynamicsSolver class."""

    @pytest.fixture()
    def model_and_data(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Create model and data for testing."""
        model = mujoco.MjModel.from_xml_string(DOUBLE_PENDULUM_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data

    def test_inverse_dynamics_initialization(self, model_and_data) -> None:
        """Test solver initialization."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        assert solver.model == model
        assert solver.data == data
        assert isinstance(solver.has_constraints, bool)

    def test_detect_closed_chains(self, model_and_data) -> None:
        """Test closed chain detection."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        has_chains = solver._detect_closed_chains()
        assert isinstance(has_chains, bool)

    def test_compute_required_torques(self, model_and_data) -> None:
        """Test computing required torques."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)

        result = solver.compute_required_torques(qpos, qvel, qacc)

        assert isinstance(result, InverseDynamicsResult)
        assert result.joint_torques.shape == (model.nv,)
        assert np.all(np.isfinite(result.joint_torques))

    def test_compute_required_torques_with_external_forces(
        self,
        model_and_data,
    ) -> None:
        """Test computing torques with external forces."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)
        external = np.array([0.5, -0.3])

        result = solver.compute_required_torques(
            qpos, qvel, qacc, external_forces=external
        )

        assert result.joint_torques.shape == (model.nv,)
        assert np.all(np.isfinite(result.joint_torques))

    def _bias_reference(
        self,
        model: mujoco.MjModel,
        qpos: np.ndarray,
        qvel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(M(q), qfrc_bias)`` at ``(qpos, qvel)`` on a scratch MjData."""
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = qvel
        mujoco.mj_forward(model, scratch)
        return full_mass_matrix(mujoco, model, scratch), scratch.qfrc_bias.copy()

    @pytest.mark.unit
    def test_required_torques_match_mass_times_acc_plus_bias(
        self, model_and_data
    ) -> None:
        """Required torque equals ``M(q) qacc + C(q, qvel) qvel + g(q)``."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = np.array([0.4, -0.7])[: model.nq]
        qvel = np.array([1.5, -2.0])[: model.nv]
        qacc = np.array([3.0, -4.0])[: model.nv]

        mass, bias = self._bias_reference(model, qpos, qvel)
        expected = mass @ qacc + bias

        result = solver.compute_required_torques(qpos, qvel, qacc)

        np.testing.assert_allclose(result.joint_torques, expected, atol=1e-9)

    @pytest.mark.unit
    def test_required_torques_depend_on_qacc(self, model_and_data) -> None:
        """Changing ``qacc`` changes the torque by ``M(q) * delta(qacc)``."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = np.array([0.4, -0.7])[: model.nq]
        qvel = np.array([1.5, -2.0])[: model.nv]
        qacc_a = np.zeros(model.nv)
        qacc_b = np.array([3.0, -4.0])[: model.nv]

        mass, _ = self._bias_reference(model, qpos, qvel)
        delta = (
            solver.compute_required_torques(qpos, qvel, qacc_b).joint_torques
            - solver.compute_required_torques(qpos, qvel, qacc_a).joint_torques
        )

        np.testing.assert_allclose(delta, mass @ (qacc_b - qacc_a), atol=1e-9)
        assert not np.allclose(delta, 0.0)

    @pytest.mark.unit
    def test_forward_inverse_round_trip(self, model_and_data) -> None:
        """Forward dynamics followed by inverse dynamics recovers ``qfrc_actuator``."""
        model, data = model_and_data
        assert model.nu == model.nv, "round trip needs one actuator per DoF"
        solver = InverseDynamicsSolver(model, data)

        qpos = np.array([0.4, -0.7])[: model.nq]
        qvel = np.array([1.5, -2.0])[: model.nv]
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = np.array([2.5, -1.25])[: model.nu]
        mujoco.mj_forward(model, data)
        qacc = data.qacc.copy()

        result = solver.compute_required_torques(qpos, qvel, qacc)

        np.testing.assert_allclose(result.joint_torques, data.qfrc_actuator, atol=1e-9)

    @pytest.mark.unit
    def test_external_forces_shift_torque(self, model_and_data) -> None:
        """A generalized external force ``f`` reduces the torque by ``f``."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = np.array([0.4, -0.7])[: model.nq]
        qvel = np.array([1.5, -2.0])[: model.nv]
        qacc = np.array([3.0, -4.0])[: model.nv]
        external = np.array([5.0, -7.0])[: model.nv]

        base = solver.compute_required_torques(qpos, qvel, qacc).joint_torques
        shifted = solver.compute_required_torques(
            qpos, qvel, qacc, external_forces=external
        ).joint_torques

        np.testing.assert_allclose(shifted, base - external, atol=1e-9)
        # The applied force must not leak into the scratch state of later calls.
        np.testing.assert_allclose(
            solver.compute_required_torques(qpos, qvel, qacc).joint_torques,
            base,
            atol=1e-12,
        )

    @pytest.mark.unit
    def test_required_torques_rejects_wrong_length(self, model_and_data) -> None:
        """A wrong-length ``qacc`` is rejected instead of silently broadcast."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()

        with pytest.raises(ValueError, match="qacc"):
            solver.compute_required_torques(qpos, qvel, np.zeros(model.nv + 1))

    def test_solve_inverse_dynamics_trajectory(self, model_and_data) -> None:
        """Test solving inverse dynamics for trajectory."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        times = np.array([0.0, 0.01, 0.02])
        positions = np.array([data.qpos.copy() for _ in range(3)])
        velocities = np.array([data.qvel.copy() for _ in range(3)])
        accelerations = np.zeros((3, model.nv))

        results = solver.solve_inverse_dynamics_trajectory(
            times,
            positions,
            velocities,
            accelerations,
        )

        assert len(results) == 3
        assert all(isinstance(r, InverseDynamicsResult) for r in results)

    def test_compute_partial_inverse_dynamics(self, model_and_data) -> None:
        """Test partial inverse dynamics for parallel mechanisms."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)
        constrained_joints = [0]  # Constrain first joint

        result = solver.compute_partial_inverse_dynamics(
            qpos,
            qvel,
            qacc,
            constrained_joints,
        )

        assert isinstance(result, InverseDynamicsResult)
        assert result.joint_torques.shape == (model.nv,)

    def test_decompose_forces(self, model_and_data) -> None:
        """Test force decomposition."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = np.array([0.1, -0.05])
        qacc = np.array([0.01, -0.005])

        decomp = solver.decompose_forces(qpos, qvel, qacc)

        assert isinstance(decomp, ForceDecomposition)
        assert decomp.total.shape == (model.nv,)
        assert decomp.inertial.shape == (model.nv,)
        assert decomp.coriolis.shape == (model.nv,)
        assert decomp.centrifugal.shape == (model.nv,)
        assert decomp.gravity.shape == (model.nv,)

    def test_compute_end_effector_forces(self, model_and_data) -> None:
        """Test computing end-effector forces."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)
        body_id = 1

        ee_force = solver.compute_end_effector_forces(qpos, qvel, qacc, body_id)

        assert ee_force.shape == (3,)
        assert np.all(np.isfinite(ee_force))

    def test_validate_solution(self, model_and_data) -> None:
        """Test solution validation."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)

        result = solver.compute_required_torques(qpos, qvel, qacc)
        metrics = solver.validate_solution(qpos, qvel, qacc, result.joint_torques)

        assert "acceleration_error" in metrics
        assert "relative_error" in metrics
        assert "max_torque" in metrics
        assert "mean_torque" in metrics
        assert all(isinstance(v, float) for v in metrics.values())

    def test_compute_actuator_efficiency(self, model_and_data) -> None:
        """Test actuator efficiency computation."""
        model, data = model_and_data
        solver = InverseDynamicsSolver(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)

        result = solver.compute_required_torques(qpos, qvel, qacc)
        efficiency = solver.compute_actuator_efficiency(result)

        assert "inertial_ratio" in efficiency
        assert "gravity_ratio" in efficiency
        assert "coriolis_ratio" in efficiency
        assert "efficiency_index" in efficiency
        assert all(isinstance(v, float) for v in efficiency.values())


class TestRecursiveNewtonEuler:
    """Tests for RecursiveNewtonEuler class."""

    @pytest.fixture()
    def model_and_data(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Create model and data for testing."""
        model = mujoco.MjModel.from_xml_string(DOUBLE_PENDULUM_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data

    def test_inverse_dynamics_initialization(self, model_and_data) -> None:
        """Test RNE initialization."""
        model, data = model_and_data
        rne = RecursiveNewtonEuler(model, data)

        assert rne.model == model
        assert rne.data == data

    def test_compute(self, model_and_data) -> None:
        """Test RNE computation."""
        model, data = model_and_data
        rne = RecursiveNewtonEuler(model, data)

        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        qacc = np.zeros(model.nv)

        torques = rne.compute(qpos, qvel, qacc)

        assert torques.shape == (model.nv,)
        assert np.all(np.isfinite(torques))


class TestInverseDynamicsAnalyzer:
    """Tests for InverseDynamicsAnalyzer class."""

    @pytest.fixture()
    def model_and_data(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Create model and data for testing."""
        model = mujoco.MjModel.from_xml_string(DOUBLE_PENDULUM_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data

    def test_inverse_dynamics_initialization(self, model_and_data) -> None:
        """Test analyzer initialization."""
        model, data = model_and_data
        analyzer = InverseDynamicsAnalyzer(model, data)

        assert analyzer.id_solver is not None
        assert analyzer.kin_analyzer is not None

    def test_analyze_captured_motion(self, model_and_data) -> None:
        """Test analyzing captured motion."""
        model, data = model_and_data
        analyzer = InverseDynamicsAnalyzer(model, data)

        times = np.array([0.0, 0.01, 0.02])
        positions = np.array([data.qpos.copy() for _ in range(3)])
        velocities = np.array([data.qvel.copy() for _ in range(3)])
        accelerations = np.zeros((3, model.nv))

        analysis = analyzer.analyze_captured_motion(
            times,
            positions,
            velocities,
            accelerations,
        )

        assert "kinematic_forces" in analysis
        assert "inverse_dynamics" in analysis
        assert "statistics" in analysis
        assert len(analysis["inverse_dynamics"]) == 3

    def test_compare_swings(self, model_and_data) -> None:
        """Test comparing two swings."""
        model, data = model_and_data
        analyzer = InverseDynamicsAnalyzer(model, data)

        times = np.array([0.0, 0.01])
        positions = np.array([data.qpos.copy() for _ in range(2)])
        velocities = np.array([data.qvel.copy() for _ in range(2)])
        accelerations = np.zeros((2, model.nv))

        swing1 = analyzer.analyze_captured_motion(
            times, positions, velocities, accelerations
        )
        swing2 = analyzer.analyze_captured_motion(
            times, positions, velocities, accelerations
        )

        comparison = analyzer.compare_swings(swing1, swing2)

        assert "coriolis_power_diff" in comparison
        assert "torque_diff" in comparison
        assert "duration_diff" in comparison


class TestExportFunctions:
    """Tests for export functions."""

    def test_export_inverse_dynamics_to_csv(self) -> None:
        """Test exporting inverse dynamics to CSV."""
        times = np.array([0.0, 0.01, 0.02])
        results = [
            InverseDynamicsResult(
                joint_torques=np.array([1.0, -0.5]),
                inertial_torques=np.array([0.8, -0.3]),
                coriolis_torques=np.array([0.1, -0.1]),
                gravity_torques=np.array([0.1, -0.1]),
            )
            for _ in range(3)
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            csv_path = Path(f.name)

        try:
            export_inverse_dynamics_to_csv(times, results, str(csv_path))

            assert csv_path.exists()
            content = csv_path.read_text()
            assert "time" in content
            assert "torque_0" in content

        finally:
            if csv_path.exists():
                csv_path.unlink()
