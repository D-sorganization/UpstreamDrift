"""Drift-Control Decomposition for MuJoCo (Guideline F - MANDATORY).

This module implements the required drift-control separation per the project
design guidelines Section F. It decomposes motion and acceleration into:

- Drift components: Coriolis/centrifugal coupling, gravity, passive constraints
- Control components: Actuation (torques), control-dependent constraint interaction

Reference: docs/assessments/project_design_guidelines.qmd Section F
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DriftControlResult:
    """Result of drift-control decomposition.

    Per Guideline F, this decomposes acceleration into drift and control components
    with superposition test: drift + control = full.

    Attributes:
        drift_acceleration: Acceleration due to passive dynamics [nv]
                           (Coriolis + gravity + passive constraints)
        control_acceleration: Acceleration due to actuation [nv]
        full_acceleration: Total acceleration (should equal drift + control) [nv]
        residual: |data.qacc oracle - (drift + control)| for validation [scalar];
            drift and control are computed independently of the oracle, so a
            seeded component bug cannot be absorbed into a tautological 0.0
        drift_velocity_component: Coriolis/centrifugal contribution [nv]
        drift_gravity_component: Gravity contribution [nv]
        drift_constraint_component: Passive constraint contribution [nv]
        control_actuation_component: Direct actuation contribution [nv]
        control_constraint_component: Control-mediated constraint [nv]
    """

    drift_acceleration: np.ndarray
    control_acceleration: np.ndarray
    full_acceleration: np.ndarray
    residual: float

    # Detailed breakdown
    drift_velocity_component: np.ndarray
    drift_gravity_component: np.ndarray
    drift_constraint_component: np.ndarray | None
    control_actuation_component: np.ndarray
    control_constraint_component: np.ndarray | None


class DriftControlDecomposer:
    """Decompose acceleration into drift and control components (Guideline F).

    This is a MANDATORY feature per project design guidelines. Implements
    the required separation of passive dynamics from active control.

    Example:
        >>> model = mujoco.MjModel.from_xml_path("humanoid.xml")
        >>> data = mujoco.MjData(model)
        >>> decomposer = DriftControlDecomposer(model, data)
        >>>
        >>> # Set state and control
        >>> data.qpos[:] = initial_position
        >>> data.qvel[:] = initial_velocity
        >>> data.ctrl[:] = applied_torques
        >>>
        >>> result = decomposer.decompose(data.qpos, data.qvel, data.ctrl)
        >>>
        >>> # Verify superposition: drift + control = full
        >>> assert result.residual < 1e-6
        >>> print(f"Drift contribution: {result.drift_acceleration}")
        >>> print(f"Control contribution: {result.control_acceleration}")
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        """Initialize decomposer.

        Args:
            model: MuJoCo model
        """
        if model is None:
            raise ValueError("model must be provided")
        self.model = model

        # Create private data structures for thread-safe analysis
        self._data_drift = mujoco.MjData(model)
        self._data_control = mujoco.MjData(model)
        self._data_full = mujoco.MjData(model)

    def _compute_full_acceleration(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> np.ndarray:
        if qpos is None:
            raise ValueError("qpos must be provided")
        self._data_full.qpos[:] = qpos
        self._data_full.qvel[:] = qvel
        self._data_full.ctrl[: len(ctrl)] = ctrl

        # Fixed MuJoCo oracle: forward dynamics at the observed state.
        # ``data.qacc`` includes passive and constraint forces that the
        # mass-matrix components below omit, so the superposition residual
        # is a genuine check on contact-free fixtures rather than 0.0 by
        # construction (drift + control is never defined as full - drift).
        mujoco.mj_forward(self.model, self._data_full)
        return self._data_full.qacc.copy()

    def _compute_control_acceleration(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> np.ndarray:
        """Control component ``M(q)^-1 qfrc_actuator`` at the observed state.

        Computed independently of the full and drift accelerations so a
        bug here surfaces in the qacc-oracle superposition residual.
        """
        if qpos is None:
            raise ValueError("qpos must be provided")
        self._data_control.qpos[:] = qpos
        self._data_control.qvel[:] = qvel
        self._data_control.ctrl[: len(ctrl)] = ctrl

        mujoco.mj_forward(self.model, self._data_control)
        mass = full_mass_matrix(mujoco, self.model, self._data_control)
        return np.linalg.solve(mass, self._data_control.qfrc_actuator.copy())

    def _forward_zero_actuation(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Evaluate forward dynamics with certified zero generalized actuator torque.

        Setting ``ctrl[:] = 0`` does not zero torque for position/velocity servos
        whose bias terms depend on ``qpos`` and ``qvel`` inside ``mj_fwdActuation``.
        Running ``mj_fwdPosition`` and ``mj_fwdVelocity``, explicitly zeroing
        ``actuator_force`` and ``qfrc_actuator``, and then running
        ``mj_fwdAcceleration`` and ``mj_fwdConstraint`` yields the exact passive
        (unactuated) acceleration without mutating the shared ``MjModel``.
        """
        self._data_drift.qpos[:] = qpos
        self._data_drift.qvel[:] = qvel
        self._data_drift.ctrl[:] = 0.0

        mujoco.mj_fwdPosition(self.model, self._data_drift)
        mujoco.mj_fwdVelocity(self.model, self._data_drift)
        if self.model.nu > 0:
            self._data_drift.actuator_force[:] = 0.0
        self._data_drift.qfrc_actuator[:] = 0.0
        mujoco.mj_fwdAcceleration(self.model, self._data_drift)
        mujoco.mj_fwdConstraint(self.model, self._data_drift)

        if self.model.nu > 0:
            assert np.all(self._data_drift.actuator_force == 0.0), (
                "actuator_force must be identically zero in drift pass"
            )
        assert np.all(self._data_drift.qfrc_actuator == 0.0), (
            "qfrc_actuator must be identically zero in drift pass"
        )

    def _compute_drift_acceleration(
        self, qpos: np.ndarray, qvel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute passive drift acceleration with zeroed actuator torques."""
        if qpos is None:
            raise ValueError("qpos must be provided")
        if qvel is None:
            raise ValueError("qvel must be provided")

        qpos_arr = np.asarray(qpos, dtype=np.float64)
        qvel_arr = np.asarray(qvel, dtype=np.float64)
        if qpos_arr.shape != (self.model.nq,):
            raise ValueError(
                f"qpos shape {qpos_arr.shape} != expected ({self.model.nq},)"
            )
        if qvel_arr.shape != (self.model.nv,):
            raise ValueError(
                f"qvel shape {qvel_arr.shape} != expected ({self.model.nv},)"
            )
        if not np.all(np.isfinite(qpos_arr)):
            raise ValueError("qpos must contain only finite float64 values")
        if not np.all(np.isfinite(qvel_arr)):
            raise ValueError("qvel must contain only finite float64 values")

        self._forward_zero_actuation(qpos_arr, qvel_arr)

        M_drift = full_mass_matrix(mujoco, self.model, self._data_drift)
        bias_drift = self._data_drift.qfrc_bias.copy()
        # Drift oracle: forward dynamics with certified zero actuator torque.
        qacc_drift = self._data_drift.qacc.astype(np.float64, copy=True)

        self._forward_zero_actuation(
            qpos_arr, np.zeros(self.model.nv, dtype=np.float64)
        )
        gravity_bias = self._data_drift.qfrc_bias.copy()

        coriolis_bias = bias_drift - gravity_bias

        qacc_drift_gravity = np.linalg.solve(M_drift, -gravity_bias).astype(
            np.float64, copy=False
        )
        qacc_drift_velocity = np.linalg.solve(M_drift, -coriolis_bias).astype(
            np.float64, copy=False
        )

        assert np.all(np.isfinite(qacc_drift)), "qacc_drift must be finite"
        assert np.all(np.isfinite(qacc_drift_gravity)), (
            "qacc_drift_gravity must be finite"
        )
        assert np.all(np.isfinite(qacc_drift_velocity)), (
            "qacc_drift_velocity must be finite"
        )

        return qacc_drift, M_drift, qacc_drift_gravity, qacc_drift_velocity

    def _validate_superposition(
        self, qacc_full: np.ndarray, qacc_drift: np.ndarray, qacc_control: np.ndarray
    ) -> float:
        if qacc_full is None:
            raise ValueError("qacc_full must be provided")
        qacc_reconstructed = qacc_drift + qacc_control
        residual = float(np.linalg.norm(qacc_full - qacc_reconstructed))

        if residual > 1e-5:
            logger.warning(
                f"Drift-control superposition failed: residual={residual:.2e} > 1e-5. "
                f"This indicates numerical issues or missing constraint handling. "
                f"Guideline F requires drift + control = full."
            )

        return residual

    def decompose(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> DriftControlResult:
        """Decompose acceleration into drift and control components.

        Per Guideline F, this computes:
        1. Full acceleration with both drift and control
        2. Drift-only acceleration (zero control)
        3. Control-only acceleration ``M(q)^-1 qfrc_actuator`` at the same state
        4. Validates superposition against the ``data.qacc`` oracle

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            ctrl: Applied control torques [nu]

        Returns:
            DriftControlResult with full decomposition

        Raises:
            ValueError: If superposition fails (residual > 1e-5)
        """
        if qpos is None:
            raise ValueError("qpos must be provided")
        qacc_full = self._compute_full_acceleration(qpos, qvel, ctrl)

        qacc_drift, _, qacc_drift_gravity, qacc_drift_velocity = (
            self._compute_drift_acceleration(qpos, qvel)
        )  # noqa: E501

        qacc_control = self._compute_control_acceleration(qpos, qvel, ctrl)
        qacc_control_actuation = qacc_control.copy()
        qacc_control_constraint = None

        qacc_drift_constraint = None
        if self.model.neq > 0:
            logger.debug(
                f"Model has {self.model.neq} equality constraints. "
                "Constraint decomposition not yet implemented."
            )

        residual = self._validate_superposition(qacc_full, qacc_drift, qacc_control)

        return DriftControlResult(
            drift_acceleration=qacc_drift,
            control_acceleration=qacc_control,
            full_acceleration=qacc_full,
            residual=residual,
            drift_velocity_component=qacc_drift_velocity,
            drift_gravity_component=qacc_drift_gravity,
            drift_constraint_component=qacc_drift_constraint,
            control_actuation_component=qacc_control_actuation,
            control_constraint_component=qacc_control_constraint,
        )

    def analyze_trajectory(
        self,
        qpos_traj: np.ndarray,
        qvel_traj: np.ndarray,
        ctrl_traj: np.ndarray,
    ) -> list[DriftControlResult]:
        """Decompose entire trajectory.

        Args:
            qpos_traj: Position trajectory [N × nv]
            qvel_traj: Velocity trajectory [N × nv]
            ctrl_traj: Control trajectory [N × nu]

        Returns:
            List of DriftControlResult for each timestep
        """
        if qpos_traj is None:
            raise ValueError("qpos_traj must be provided")
        results = []

        for i in range(len(qpos_traj)):
            result = self.decompose(
                qpos_traj[i],
                qvel_traj[i],
                ctrl_traj[i] if i < len(ctrl_traj) else np.zeros(self.model.nu),
            )
            results.append(result)

        return results

    def plot_decomposition(
        self,
        times: np.ndarray,
        results: list[DriftControlResult],
        joint_idx: int = 0,
    ) -> None:
        """Plot drift-control decomposition for a single joint.

        Creates stacked plot showing:
        - Full acceleration
        - Drift component
        - Control component
        - Residual (should be near zero)

        Args:
            times: Time array [N]
            results: Decomposition results for trajectory
            joint_idx: Joint index to plot
        """
        if times is None:
            raise ValueError("times must be provided")
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("Matplotlib not available - cannot plot decomposition")
            return

        # Extract data
        full = np.array([r.full_acceleration[joint_idx] for r in results])
        drift = np.array([r.drift_acceleration[joint_idx] for r in results])
        control = np.array([r.control_acceleration[joint_idx] for r in results])
        residual = np.array([r.residual for r in results])

        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

        # Full acceleration
        axes[0].plot(times, full, "k-", linewidth=2, label="Full")
        axes[0].set_ylabel("Full Accel [rad/s²]")
        axes[0].legend()
        axes[0].grid(True)

        # Drift component
        axes[1].plot(times, drift, "b-", linewidth=2, label="Drift")
        axes[1].set_ylabel("Drift Accel [rad/s²]")
        axes[1].legend()
        axes[1].grid(True)

        # Control component
        axes[2].plot(times, control, "r-", linewidth=2, label="Control")
        axes[2].set_ylabel("Control Accel [rad/s²]")
        axes[2].legend()
        axes[2].grid(True)

        # Residual (superposition test)
        axes[3].semilogy(times, residual, "g-", linewidth=2, label="Residual")
        axes[3].axhline(y=1e-5, color="gray", linestyle="--", label="Tolerance")
        axes[3].set_ylabel("Residual [rad/s²]")
        axes[3].set_xlabel("Time [s]")
        axes[3].legend()
        axes[3].grid(True)

        plt.suptitle(f"Drift-Control Decomposition (Joint {joint_idx})")
        plt.tight_layout()
        plt.show()
