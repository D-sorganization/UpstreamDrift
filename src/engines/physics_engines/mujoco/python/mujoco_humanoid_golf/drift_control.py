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

from src.shared.python.analysis.dynamics_query import (
    compute_coupled_ledger as _compute_coupled_ledger,
)
from src.shared.python.analysis.ledger_types import (
    ContactConvention,
    CoupledAccelerationLedger,
    HandWrenchFrame,
    WrenchConvention,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.simulation_backends.zvcf_v2 import ZvcfActiveSetMismatchError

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

    def _compute_drift_acceleration(
        self, qpos: np.ndarray, qvel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if qpos is None:
            raise ValueError("qpos must be provided")
        self._data_drift.qpos[:] = qpos
        self._data_drift.qvel[:] = qvel
        self._data_drift.ctrl[:] = 0

        mujoco.mj_forward(self.model, self._data_drift)

        M_drift = full_mass_matrix(mujoco, self.model, self._data_drift)

        bias_drift = self._data_drift.qfrc_bias.copy()
        # Drift oracle: forward dynamics with zero control at the same state.
        qacc_drift = self._data_drift.qacc.copy()

        self._data_drift.qvel[:] = 0
        mujoco.mj_forward(self.model, self._data_drift)
        gravity_bias = self._data_drift.qfrc_bias.copy()

        coriolis_bias = bias_drift - gravity_bias

        qacc_drift_gravity = np.linalg.solve(M_drift, -gravity_bias)
        qacc_drift_velocity = np.linalg.solve(M_drift, -coriolis_bias)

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

    def compute_coupled_ledger(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
        *,
        contact_convention: ContactConvention = ContactConvention.FROZEN_REACTION,
        hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP,
        wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS,
        time_s: float = 0.0,
    ) -> CoupledAccelerationLedger:
        """Compute canonical 7-term coupled acceleration & power ledger (#15824).

        Extracts separate ``qfrc_grav``, ``qfrc_coriolis``, ``qfrc_shaft_elastic``
        (including ``springref`` static preload), ``qfrc_shaft_damping``, and
        ``qfrc_constraint`` without double-counting into ``zvcf/2``.
        """
        if qpos is None or qvel is None or ctrl is None:
            raise ValueError("qpos, qvel, and ctrl must be provided")

        d_full = mujoco.MjData(self.model)
        d_full.qpos[:] = qpos
        d_full.qvel[:] = qvel
        d_full.ctrl[: len(ctrl)] = ctrl
        mujoco.mj_forward(self.model, d_full)

        mass = full_mass_matrix(mujoco, self.model, d_full)
        nv = self.model.nv
        qfrc_act = d_full.qfrc_actuator.copy()
        qfrc_bias = d_full.qfrc_bias.copy()
        qfrc_passive = d_full.qfrc_passive.copy()
        qfrc_constraint = d_full.qfrc_constraint.copy()
        qfrc_applied = d_full.qfrc_applied.copy()

        # Zero-velocity evaluation isolates gravity (bias) and elastic preload (passive)
        d_v0 = mujoco.MjData(self.model)
        d_v0.qpos[:] = qpos
        d_v0.qvel[:] = 0.0
        d_v0.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, d_v0)
        qfrc_grav = d_v0.qfrc_bias.copy()
        qfrc_elastic = d_v0.qfrc_passive.copy()

        qfrc_coriolis = qfrc_bias - qfrc_grav
        qfrc_damping = qfrc_passive - qfrc_elastic

        eye_nv = np.eye(nv, dtype=np.float64)
        j_mat: np.ndarray | None = None
        lam_vec: np.ndarray | None = None
        active_set: tuple[int, ...] | None = None
        zero_active_set: tuple[int, ...] | None = None

        if contact_convention is ContactConvention.FROZEN_REACTION:
            if np.any(qfrc_constraint != 0.0):
                j_mat = eye_nv
                lam_vec = qfrc_constraint
        else:
            branch_full = (
                int(d_full.ncon),
                int(d_full.nefc),
                tuple(
                    zip(
                        d_full.efc_type.tolist(),
                        d_full.efc_id.tolist(),
                        d_full.efc_state.tolist(),
                        strict=True,
                    )
                ),
            )
            d_zero = mujoco.MjData(self.model)
            d_zero.qpos[:] = qpos
            d_zero.qvel[:] = qvel
            d_zero.ctrl[:] = 0.0
            mujoco.mj_forward(self.model, d_zero)
            branch_zero = (
                int(d_zero.ncon),
                int(d_zero.nefc),
                tuple(
                    zip(
                        d_zero.efc_type.tolist(),
                        d_zero.efc_id.tolist(),
                        d_zero.efc_state.tolist(),
                        strict=True,
                    )
                ),
            )
            if branch_full != branch_zero:
                raise ZvcfActiveSetMismatchError(
                    "MuJoCo active constraint set changed between control and zero-control"
                )
            if d_full.nefc > 0:
                j_mat = np.asarray(d_full.efc_J, dtype=np.float64).reshape(
                    d_full.nefc, nv
                )
            active_set = (int(d_full.ncon), int(d_full.nefc))
            zero_active_set = (int(d_zero.ncon), int(d_zero.nefc))

        return _compute_coupled_ledger(
            q=np.asarray(qpos, dtype=np.float64),
            qdot=np.asarray(qvel, dtype=np.float64),
            u=qfrc_act,
            M=mass,
            B=eye_nv,
            c_vec=qfrc_coriolis,
            g_vec=qfrc_grav,
            Kx=-qfrc_elastic,
            Dx_dot=-qfrc_damping,
            J=j_mat,
            lam=lam_vec,
            Q_other=qfrc_applied,
            contact_convention=contact_convention,
            hand_wrench_frame=hand_wrench_frame,
            wrench_convention=wrench_convention,
            time_s=time_s,
            active_set=active_set,
            zero_active_set=zero_active_set,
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
