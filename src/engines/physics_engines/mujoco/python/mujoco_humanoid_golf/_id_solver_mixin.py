from __future__ import annotations

import copy
import math
from typing import Any, Final

import mujoco
import numpy as np
from scipy.linalg import lstsq

from src.shared.python.core.contracts import PostconditionError, precondition
from src.shared.python.logging_pkg.logging_config import get_logger

from ._id_models import (
    ForceDecomposition,
    InducedAccelerationResult,
    InverseDynamicsResult,
)
from .kinematic_forces import KinematicForceAnalyzer

logger = get_logger(__name__)

_RELATIVE_ERROR_EPS: Final[float] = 1e-10
_UNIT_QUATERNION_TOL: Final[float] = 1e-6


def _validate_state(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
) -> None:
    """Raise ValueError unless every state vector is finite, real and 1D."""
    _validate_real_vector("qpos", qpos, model.nq, "nq")
    _validate_real_vector("qvel", qvel, model.nv, "nv")
    _validate_real_vector("qacc", qacc, model.nv, "nv")


def _validate_real_vector(
    name: str,
    value: Any,
    expected_length: int,
    dimension: str,
) -> np.ndarray:
    """Validate that ``value`` is a finite 1D real-numeric vector.

    ``dimension`` names the expected length in errors (``"nq"`` or ``"nv"``).
    """
    if value is None:
        raise ValueError(f"{name} must be provided")
    if not isinstance(value, np.ndarray):
        if isinstance(value, (str, bytes, bool)):
            raise ValueError(f"{name} must be a 1D real numeric sequence")
        if isinstance(value, (list, tuple)) and any(
            isinstance(item, bool) for item in value
        ):
            raise ValueError(f"{name} must not contain boolean values")
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(
            f"{name} must contain real numeric values, got dtype {arr.dtype}"
        )
    if arr.shape != (expected_length,):
        raise ValueError(
            f"{name} must have shape ({dimension}={expected_length},), got {arr.shape}"
        )
    vec = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must contain only finite values")
    return vec


def _validate_unit_quaternions(model: mujoco.MjModel, qpos: np.ndarray) -> None:
    """Raise ValueError if a free or ball joint quaternion is not unit length.

    MuJoCo silently normalizes these, and maps a zero quaternion to identity.
    """
    offsets = {mujoco.mjtJoint.mjJNT_FREE: 3, mujoco.mjtJoint.mjJNT_BALL: 0}
    for joint, (kind, address) in enumerate(
        zip(model.jnt_type, model.jnt_qposadr, strict=True)
    ):
        offset = offsets.get(mujoco.mjtJoint(int(kind)))
        if offset is None:
            continue
        start = int(address) + offset
        norm = math.hypot(*qpos[start : start + 4])
        if abs(norm - 1.0) > _UNIT_QUATERNION_TOL:
            raise ValueError(
                f"qpos[{start}:{start + 4}] (joint {joint}) must be a unit "
                f"quaternion, got norm {norm}"
            )


def _replay_qacc(
    model: mujoco.MjModel,
    source: mujoco.MjData,
    qpos: np.ndarray,
    qvel: np.ndarray,
    torques: np.ndarray,
) -> np.ndarray:
    """Return the constrained forward-dynamics acceleration under ``torques``.

    Works on a copy of ``source``, which is never mutated. ``torques`` is the
    total external generalized force (the ``mj_inverse`` convention), so
    controls, actuator activations and Cartesian forces are cleared, and the
    actuator bias that remains at zero control is cancelled. The source's
    ``eq_active`` and mocap poses are kept: they define the active constraints.
    """
    replay = copy.copy(source)
    replay.qpos[:] = qpos
    replay.qvel[:] = qvel
    replay.ctrl[:] = 0
    replay.act[:] = 0  # a stale or NaN activation would poison qfrc_actuator
    replay.xfrc_applied[:] = 0
    replay.qfrc_applied[:] = torques
    mujoco.mj_forward(model, replay)
    replay.qfrc_applied[:] = torques - replay.qfrc_actuator
    replay.qacc_warmstart[:] = 0  # solve independently of the caller's history
    mujoco.mj_forward(model, replay)
    return replay.qacc.copy()


class _InverseDynamicsSolverMixin:
    model: mujoco.MjModel
    data: mujoco.MjData
    kinematic_analyzer: KinematicForceAnalyzer
    _perturb_data: mujoco.MjData
    _use_flat_jacobian: bool
    _jacp: np.ndarray | None
    _jacr: np.ndarray | None
    _jacp_flat: np.ndarray | None
    _jacr_flat: np.ndarray | None
    has_constraints: bool
    compute_required_torques: Any

    def compute_torques_with_posture(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc_primary: np.ndarray,
        qpos_desired: np.ndarray,
        kp_posture: float = 10.0,
        primary_body_name: str = "club_head",
    ) -> InverseDynamicsResult:
        """Compute torques achieving primary task + secondary posture (Phase 4).

        Uses Null-Space Projection:
            tau_total = tau_primary + (I - J^T(J J^T)^-1 J) * tau_secondary

        This ensures secondary tasks (like posture) do not interfere with the
        primary task (e.g. club head trajectory).

        Args:
            qpos: Current joint positions
            qvel: Current joint velocities
            qacc_primary: Desired accelerations for the primary task
            qpos_desired: Target posture configuration
            kp_posture: Gain for posture control
            primary_body_name: Name of the body representing the primary task

        Returns:
            InverseDynamicsResult with combined torques
        """
        # 1. Compute Primary Task Torques (using standard Inverse Dynamics)
        # Note: This assumes qacc_primary satisfies the task constraints
        if not (qpos is not None):
            raise ValueError("qpos must be provided")
        primary_result = self.compute_required_torques(qpos, qvel, qacc_primary)
        tau_primary = primary_result.joint_torques  # Total generalized force

        # 2. Compute Jacobian for Primary Task
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, primary_body_name
        )
        if body_id == -1:
            # Fallback or error? For now log warning and treat as no task
            logger.warning(
                f"Primary body '{primary_body_name}' not found. Using pure posture."
            )
            J_primary = np.zeros((3, self.model.nv))
        else:
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            # Use private data state which matches qpos
            mujoco.mj_jacBody(self.model, self._perturb_data, jacp, jacr, body_id)
            # Combine pos + rot jacobian? Usually just pos for hitting ball
            J_primary = jacp

        # 3. Compute Null-Space Projector: N = I - J^+ J
        # Pinverse: J^+ = J^T (J J^T)^-1  (for full rank)
        # We use numpy's pinv for safety
        J_pinv = np.linalg.pinv(J_primary)
        N = np.eye(self.model.nv) - np.dot(J_pinv, J_primary)

        # 4. Compute Secondary Posture Torques (PD control in joint space)
        # tau_posture = Kp * (q_des - q) - Kd * q_vel
        q_err = qpos_desired - qpos
        # Simple PD
        kd_posture = 2 * np.sqrt(kp_posture)  # Critical damping approx
        tau_secondary = (kp_posture * q_err) - (kd_posture * qvel)

        # 5. Project Secondary into Null Space
        tau_null = np.dot(N, tau_secondary)

        # 6. Combine
        tau_total = tau_primary + tau_null

        return InverseDynamicsResult(
            joint_torques=tau_total,
            success=True,
            is_feasible=True,
            manipulability_index=primary_result.manipulability_index,
        )

    @precondition(
        lambda self, qpos, qvel, ctrl: len(qpos) > 0,
        "Joint positions must be non-empty",
    )
    def compute_induced_accelerations(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> InducedAccelerationResult:
        """Compute acceleration components induced by different forces.

        Using M(q)q_ddot = tau - C(q,q_dot)q_dot - G(q)
        q_ddot = M^-1 * (tau - C - G)

        This fixed-state decomposition uses private data with zero activation.
        It excludes passive forces, external loads and constraint reactions.

        Args:
            qpos: Joint positions [nq].
            qvel: Joint velocities [nv].
            ctrl: Actuator inputs [nu], mapped through the model transmission.

        Returns:
            InducedAccelerationResult with component accelerations.
        """
        model, work = self.model, self._perturb_data
        position = _validate_real_vector("qpos", qpos, model.nq, "nq")
        _validate_unit_quaternions(model, position)
        velocity = _validate_real_vector("qvel", qvel, model.nv, "nv")
        controls = _validate_real_vector("ctrl", ctrl, model.nu, "nu")

        work.qpos[:] = position
        work.qvel[:] = 0
        work.ctrl[:] = controls
        work.act[:] = 0
        # Refresh the pose and factor M once for all three right-hand sides.
        mujoco.mj_fwdPosition(model, work)
        mujoco.mj_fwdVelocity(model, work)
        gravity = work.qfrc_bias.copy()
        work.qvel[:] = velocity
        mujoco.mj_fwdVelocity(model, work)
        mujoco.mj_fwdActuation(model, work)

        rhs = np.stack((-gravity, gravity - work.qfrc_bias, work.qfrc_actuator))
        accelerations = np.empty_like(rhs)
        mujoco.mj_solveM(model, work, accelerations, rhs)
        return InducedAccelerationResult(
            gravity=accelerations[0],
            velocity=accelerations[1],
            control=accelerations[2],
            total=accelerations.sum(axis=0),
        )

    @precondition(
        lambda self, times, positions, velocities, accelerations: len(times) > 0,
        "Time array must be non-empty",
    )
    @precondition(
        lambda self, times, positions, velocities, accelerations: (
            len(times) == len(positions) == len(velocities) == len(accelerations)
        ),
        "All trajectory arrays must have the same length",
    )
    def solve_inverse_dynamics_trajectory(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
    ) -> list[InverseDynamicsResult]:
        """Solve inverse dynamics for entire trajectory.

        Args:
            times: Time array [N]
            positions: Joint positions [N x nv]
            velocities: Joint velocities [N x nv]
            accelerations: Joint accelerations [N x nv]

        Returns:
            List of InverseDynamicsResult for each time step
        """
        if not (times is not None):
            raise ValueError("times must be provided")
        results = []

        for i in range(len(times)):
            result = self.compute_required_torques(
                positions[i],
                velocities[i],
                accelerations[i],
            )
            results.append(result)

        return results

    def compute_partial_inverse_dynamics(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
        constrained_joints: list[int],
    ) -> InverseDynamicsResult:
        """Compute partial inverse dynamics for parallel mechanisms.

        For closed-chain systems, some joints may be constrained.
        This computes torques for actuated joints while respecting
        constraint forces.

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            qacc: Joint accelerations [nv]
            constrained_joints: List of constrained joint indices

        Returns:
            InverseDynamicsResult with partial solution
        """
        # Full inverse dynamics
        if not (qpos is not None):
            raise ValueError("qpos must be provided")
        full_result = self.compute_required_torques(qpos, qvel, qacc)

        # Create selection matrix for actuated joints
        actuated_joints = [
            i for i in range(self.model.nv) if i not in constrained_joints
        ]

        # Extract actuated torques
        full_result.joint_torques[actuated_joints]

        # For constrained joints, torques come from constraints
        np.zeros(len(constrained_joints))
        if full_result.constraint_forces is not None:
            full_result.constraint_forces[constrained_joints]

        return full_result  # Return full result with constraint info

    def decompose_forces(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
    ) -> ForceDecomposition:
        """Decompose total forces into components.

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            qacc: Joint accelerations [nv]

        Returns:
            ForceDecomposition with all components
        """
        if not (qpos is not None):
            raise ValueError("qpos must be provided")
        result = self.compute_required_torques(qpos, qvel, qacc)

        # Decompose Coriolis into centrifugal
        centrifugal, _ = self.kinematic_analyzer.decompose_coriolis_forces(qpos, qvel)

        # Provide defaults for None values
        nv = len(result.joint_torques)
        inertial = (
            result.inertial_torques
            if result.inertial_torques is not None
            else np.zeros(nv)
        )
        coriolis = (
            result.coriolis_torques
            if result.coriolis_torques is not None
            else np.zeros(nv)
        )
        gravity = (
            result.gravity_torques
            if result.gravity_torques is not None
            else np.zeros(nv)
        )

        return ForceDecomposition(
            total=result.joint_torques,
            inertial=inertial,
            coriolis=coriolis,
            centrifugal=centrifugal,
            gravity=gravity,
        )

    @precondition(
        lambda self, qpos, qvel, qacc, body_id: body_id >= 0,
        "Body ID must be non-negative",
    )
    def compute_end_effector_forces(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
        body_id: int,
    ) -> np.ndarray:
        """Compute forces at end-effector (e.g., club head).

        Maps joint torques to task-space forces: F = (J^T)^{-1} τ

        PERFORMANCE NOTE (Issue B-003): Uses lstsq which is correct but not optimized.
        For batch processing of trajectories, consider precomputing pseudo-inverses
        if the robot configuration remains similar. However, since Jacobian depends
        on qpos (configuration-dependent), caching is only beneficial for repeated
        calls with identical qpos but different torques (rare in practice).

        Potential optimization for batch processing:
            # For trajectory analysis (same qpos, varying torques):
            J_pinv = np.linalg.pinv(jacp.T)  # Compute once
            ee_forces = J_pinv @ torques_batch  # Reuse for multiple torques

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            qacc: Joint accelerations [nv]
            body_id: Body ID for end-effector

        Returns:
            End-effector force [3]
        """
        # Compute required torques
        if not (qpos is not None):
            raise ValueError("qpos must be provided")
        result = self.compute_required_torques(qpos, qvel, qacc)

        # Get Jacobian (configuration-dependent, must recompute for each qpos)
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

        # Compute Jacobian using pre-allocated arrays and detected API
        if self._use_flat_jacobian:
            assert self._jacp_flat is not None
            assert self._jacr_flat is not None
            mujoco.mj_jacBody(
                self.model,
                self.data,
                self._jacp_flat,
                self._jacr_flat,
                body_id,
            )
            jacp = self._jacp_flat.reshape(3, self.model.nv)
        else:
            assert self._jacp is not None
            assert self._jacr is not None
            mujoco.mj_jacBody(self.model, self.data, self._jacp, self._jacr, body_id)
            jacp = self._jacp

        # Map torques to forces: F = (J^T)^{-1} τ
        # lstsq is robust for redundant/constrained systems (handles rank deficiency)
        ee_force, _residuals, _rank, _s = lstsq(jacp.T, result.joint_torques)

        return np.array(ee_force, dtype=np.float64)

    def validate_solution(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qacc: np.ndarray,
        computed_torques: np.ndarray,
    ) -> dict[str, float]:
        """Validate an inverse dynamics solution under active constraints.

        Replays the torques through ``mj_forward`` on a copy of ``self.data``,
        so weld, contact, limit and friction forces (``qfrc_constraint``) are
        included and the live state is left untouched.

        Args:
            qpos: Joint positions [nq] (m, rad, unit quaternions)
            qvel: Joint velocities [nv] (m/s, rad/s)
            qacc: Desired accelerations [nv] (m/s^2, rad/s^2)
            computed_torques: Generalized forces [nv] (N, N*m)

        Returns:
            Finite validation metrics: ``acceleration_error`` (acceleration
            units), ``relative_error`` (dimensionless), ``max_torque`` and
            ``mean_torque`` (force units).

        Raises:
            ValueError: If the model has no degrees of freedom, or an input is
                missing, mis-shaped, non-finite or has a non-unit quaternion.
            PostconditionError: If the replayed acceleration or a metric is
                non-finite.
        """
        if self.model.nv == 0:
            raise ValueError("model must have degrees of freedom (nv > 0)")
        qpos_vec = _validate_real_vector("qpos", qpos, self.model.nq, "nq")
        qvel_vec = _validate_real_vector("qvel", qvel, self.model.nv, "nv")
        qacc_vec = _validate_real_vector("qacc", qacc, self.model.nv, "nv")
        torques_vec = _validate_real_vector(
            "computed_torques", computed_torques, self.model.nv, "nv"
        )
        _validate_unit_quaternions(self.model, qpos_vec)

        replayed = _replay_qacc(self.model, self.data, qpos_vec, qvel_vec, torques_vec)
        if not np.all(np.isfinite(replayed)):
            raise PostconditionError("replayed acceleration must be finite")

        # math.hypot scales internally; np.linalg.norm squares and can overflow.
        with np.errstate(over="ignore"):  # overflow is rejected below
            acc_error = math.hypot(*(replayed - qacc_vec))
            mean_torque = float(np.mean(np.abs(torques_vec)))
        metrics = {
            "acceleration_error": acc_error,
            "relative_error": acc_error / (math.hypot(*qacc_vec) + _RELATIVE_ERROR_EPS),
            "max_torque": float(np.max(np.abs(torques_vec))),
            "mean_torque": mean_torque,
        }
        non_finite = [name for name, v in metrics.items() if not math.isfinite(v)]
        if non_finite:
            raise PostconditionError(f"validation metrics not finite: {non_finite}")
        return metrics

    def compute_actuator_efficiency(
        self,
        result: InverseDynamicsResult,
    ) -> dict[str, float]:
        """Compute efficiency metrics for actuators.

        Args:
            result: Inverse dynamics result

        Returns:
            Efficiency metrics
        """
        if not (result is not None):
            raise ValueError("result must be provided")
        torques = result.joint_torques

        # Mechanical advantage (ratio of output to input)
        if result.inertial_torques is not None:
            inertial_ratio = float(
                np.sqrt(np.dot(result.inertial_torques, result.inertial_torques))
                / (np.sqrt(np.dot(torques, torques)) + 1e-10),
            )
        else:
            inertial_ratio = 0.0

        # Gravity compensation ratio
        if result.gravity_torques is not None:
            gravity_ratio = float(
                np.sqrt(np.dot(result.gravity_torques, result.gravity_torques))
                / (np.sqrt(np.dot(torques, torques)) + 1e-10),
            )
        else:
            gravity_ratio = 0.0

        # Coriolis ratio (ideally small)
        if result.coriolis_torques is not None:
            coriolis_ratio = float(
                np.sqrt(np.dot(result.coriolis_torques, result.coriolis_torques))
                / (np.sqrt(np.dot(torques, torques)) + 1e-10),
            )
        else:
            coriolis_ratio = 0.0

        return {
            "inertial_ratio": float(inertial_ratio),
            "gravity_ratio": float(gravity_ratio),
            "coriolis_ratio": float(coriolis_ratio),
            "efficiency_index": float(
                inertial_ratio / (gravity_ratio + coriolis_ratio + 1e-10),
            ),
        }
