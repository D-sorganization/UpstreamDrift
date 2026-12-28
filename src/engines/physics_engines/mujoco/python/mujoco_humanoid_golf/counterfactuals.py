"""Counterfactual analysis (ZTCF & ZVCF) for MuJoCo (Guideline G - MANDATORY).

This module implements the required counterfactual experiments per project design
guidelines Section G:

- ZTCF (Zero-Torque Counterfactual): What happens with no actuation?
- ZVCF (Zero-Velocity Counterfactual): the control component, ADR-0062
  zvcf/2 = a(q, v, tau) - a(q, v, 0); ZTCF is the complementary drift.

These are MANDATORY features for causal interpretation of golf swing dynamics.

Reference: docs/assessments/project_design_guidelines.qmd Section G
"""

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.torque_pulse_sensitivity import (  # noqa: E501
    PRESET_PULSE_THRESHOLDS,
    BaselineSnapshot,
    ImpactPlaneSpec,
    MarginMode,
    MissingImpactPolicy,
    PulseControlMode,
    PulseProtocol,
    PulseRolloutOutcome,
    SensitivityResult,
    SensitivityStatus,
    load_pulse_thresholds,
    mujoco_paired_centered_sensitivity,
    paired_centered_sensitivity,
)  # noqa: F401  # re-exported pulse-sensitivity surface (#17551)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.zvcf_same_branch import (  # noqa: E501
    actuator_zvcf,
)
from src.shared.python.engine_core.counterfactual_contract import (
    COUNTERFACTUAL_DEFINITION_VERSION,
)
from src.shared.python.engine_core.mujoco_compat import (
    actuation_disabled,
    full_mass_matrix,
    require_model_and_data,
    require_strict_float64_vector,
)
from src.shared.python.logging_pkg.logging_config import get_logger

__all__ = [  # pulse-sensitivity names are re-exported for analyzer/tests
    "PRESET_PULSE_THRESHOLDS",
    "BaselineSnapshot",
    "CounterfactualAnalyzer",
    "CounterfactualResult",
    "ImpactPlaneSpec",
    "MarginMode",
    "MissingImpactPolicy",
    "PulseControlMode",
    "PulseProtocol",
    "PulseRolloutOutcome",
    "SensitivityResult",
    "SensitivityStatus",
    "load_pulse_thresholds",
    "mujoco_paired_centered_sensitivity",
    "paired_centered_sensitivity",
]

logger = get_logger(__name__)


@dataclass
class CounterfactualResult:
    """Result of counterfactual experiment.

    Per Guideline G, this captures the difference between observed motion
    and counterfactual motion to infer causal effects.

    Attributes:
        type: Counterfactual type ('ztcf', 'zvcf' or 'zero_velocity_zero_torque')
        observed_acceleration: Actual acceleration [nv]
        counterfactual_acceleration: Acceleration under counterfactual [nv]
        delta_acceleration: Difference (causal attribution) [nv]
        observed_position: Actual position at next timestep [nv]
        counterfactual_position: Position under counterfactual [nv]
        delta_position: Spatial consequence of intervention [nv]
        torque_attributed_effect: Effect attributed to torques (ZTCF delta, ZVCF control) [nv]
        velocity_attributed_effect: Velocity effect (zero_velocity_zero_torque) [nv]
        residual: |data.qacc oracle - (counterfactual + delta)| at the observed
            state [scalar]; computed against a fixed MuJoCo ``mj_forward``
            oracle, never as a tautological 0.0 (#16537)
    """

    type: Literal["ztcf", "zvcf", "zero_velocity_zero_torque"]
    observed_acceleration: np.ndarray
    counterfactual_acceleration: np.ndarray
    delta_acceleration: np.ndarray
    observed_position: np.ndarray | None
    counterfactual_position: np.ndarray | None
    delta_position: np.ndarray | None
    torque_attributed_effect: np.ndarray | None
    velocity_attributed_effect: np.ndarray | None
    definition_version: str = COUNTERFACTUAL_DEFINITION_VERSION
    residual: float = 0.0


class CounterfactualAnalyzer:
    """Perform ZTCF and ZVCF counterfactual experiments (Guideline G).

    This is a MANDATORY feature per project design guidelines Section G.
    Enables causal interpretation by answering:
    - ZTCF: "What motion is due to actuation vs passive dynamics?"
    - ZVCF: "What motion do the applied torques add at this state?" (ADR-0062
      zvcf/2, constraint response included; ZTCF is the complementary drift)

    Example (ZTCF):
        >>> model = mujoco.MjModel.from_xml_path("humanoid.xml")
        >>> analyzer = CounterfactualAnalyzer(model)
        >>>
        >>> # Observed state with control
        >>> qpos = np.array([...])
        >>> qvel = np.array([...])
        >>> ctrl = np.array([...])  # Applied torques
        >>>
        >>> result = analyzer.ztcf(qpos, qvel, ctrl)
        >>>
        >>> # Delta shows what torques contributed
        >>> print(f"Torque attribution: {result.delta_acceleration}")
        >>> # Positive delta means torques accelerated motion
        >>> # Negative delta means torques opposed motion

    Example (ZVCF):
        >>> result = analyzer.zvcf(qpos, qvel, ctrl)
        >>>
        >>> # The counterfactual is the control component zvcf/2
        >>> print(f"Control component: {result.counterfactual_acceleration}")
        >>> # Delta is the drift (observed minus control)
    """

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData | None = None
    ) -> None:
        """Initialize counterfactual analyzer.

        Args:
            model: MuJoCo model
            data: Optional caller ``MjData`` (shape-validated against
                ``model.nq``; analysis always uses private copies).
                Validation-only compatibility parameter: it is not retained
                or read after construction, so mutating it afterwards
                cannot affect any analysis result.
        """
        require_model_and_data(model, data)
        self.model = model

        # Thread-safe data structures
        self._data_observed = mujoco.MjData(model)
        self._data_counterfactual = mujoco.MjData(model)
        self._data_oracle = mujoco.MjData(model)

    def _oracle_residual(
        self,
        reconstructed: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> float:
        """``|data.qacc oracle - reconstructed|`` at the observed state.

        The oracle is a plain ``mj_forward`` on a dedicated ``MjData``,
        independent of the mass-matrix solves that produce the components,
        so a seeded bug in those solves cannot hide in a tautological 0.0.
        On contact-bearing models the residual legitimately reports the
        constraint/passive forces the mass-matrix components omit.
        """
        self._data_oracle.qpos[:] = qpos
        self._data_oracle.qvel[:] = qvel
        self._data_oracle.ctrl[:] = ctrl
        mujoco.mj_forward(self.model, self._data_oracle)
        return float(np.linalg.norm(self._data_oracle.qacc.copy() - reconstructed))

    def _forward_acceleration(
        self,
        data: mujoco.MjData,
        qpos: np.ndarray,
        qvel: np.ndarray | float,
        ctrl: np.ndarray | float,
    ) -> np.ndarray:
        """Load ``(qpos, qvel, ctrl)`` into ``data``; return oracle ``qacc``.

        DbC-16527-02 (#16537): the acceleration is read from an independent
        ``mj_forward`` evaluation, so passive spring/damping and constraint
        forces are included (a mass-matrix ``M^-1(tau - bias)`` solve omits
        them and silently disagreed with ``data.qacc`` on damped models).
        Actuation is selected by the ``ctrl`` load itself: pass the observed
        control for the full acceleration or ``0`` for the drift.
        """
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = ctrl
        mujoco.mj_forward(self.model, data)
        return np.array(data.qacc, dtype=np.float64, copy=True)

    def _forward_acceleration_zero_actuation(
        self,
        data: mujoco.MjData,
        qpos: np.ndarray,
        qvel: np.ndarray | float,
    ) -> np.ndarray:
        """Oracle ``qacc`` with applied actuator torque explicitly zero.

        SPEC section 4: ZTCF sets applied torque to zero. Loading
        ``ctrl=0`` is insufficient for position/velocity servos
        (``kp>0`` still applies torque when ``q != 0``), so actuation is
        disabled via ``mjDSBL_ACTUATION`` (saved/restored) instead.
        """
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = 0
        with actuation_disabled(self.model, int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)):
            mujoco.mj_forward(self.model, data)
        return np.array(data.qacc, dtype=np.float64, copy=True)

    def _validate_state(
        self, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """DbC-16527-01/02 pre-coercion hygiene for public entry points."""
        return (
            require_strict_float64_vector(qpos, "qpos", length=self.model.nq),
            require_strict_float64_vector(qvel, "qvel", length=self.model.nv),
            require_strict_float64_vector(ctrl, "ctrl", length=self.model.nu),
        )

    def _validated_observed_acceleration(
        self, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
    ) -> np.ndarray:
        """Validate the observed state and return its acceleration.

        Observed acceleration solves ``M * qacc = tau - bias``.

        Preconditions:
            ``qpos`` is not None and ``len(ctrl) == model.nu``.

        Raises:
            ValueError: If a precondition is violated.
        """
        if qpos is None:
            raise ValueError("qpos must be provided")
        if len(ctrl) != self.model.nu:
            raise ValueError(f"ctrl must have length {self.model.nu}, got {len(ctrl)}")
        return self._forward_acceleration(self._data_observed, qpos, qvel, ctrl)

    def ztcf(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
        dt: float = 0.01,
        compute_trajectories: bool = False,
    ) -> CounterfactualResult:
        """Zero-Torque Counterfactual (ZTCF) - Guideline G1.

        Compares observed motion (with control) to counterfactual motion
        (with zero control). The difference reveals the causal effect of
        actuation.

        Per Guideline G1:
        "Zero applied torques while preserving state. Simulate passive
        evolution under drift/constraints. Compute delta vs observed motion
        and infer torque-attributed effects."

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            ctrl: Applied control torques [nu]
            dt: Timestep for trajectory prediction [s]
            compute_trajectories: If True, integrate forward one step

        Returns:
            CounterfactualResult with torque attribution
        """
        qpos, qvel, ctrl = self._validate_state(qpos, qvel, ctrl)
        # 1. Compute OBSERVED acceleration (with control)
        qacc_observed = self._validated_observed_acceleration(qpos, qvel, ctrl)

        # 2. Compute COUNTERFACTUAL acceleration (zero applied torque).
        # ctrl=0 alone is not zero torque for position servos (kp>0, q!=0).
        qacc_counterfactual = self._forward_acceleration_zero_actuation(
            self._data_counterfactual, qpos, qvel
        )

        # 3. Compute DELTA (causal attribution to torques)
        delta_qacc = qacc_observed - qacc_counterfactual

        # 4. Optionally compute position deltas via forward integration
        qpos_obs = None
        qpos_cf = None
        delta_qpos = None

        if compute_trajectories:
            # Simple Euler integration for one step
            qpos_obs = qpos.copy()
            mujoco.mj_integratePos(
                self.model, qpos_obs, qvel + 0.5 * qacc_observed * dt, dt
            )
            qpos_cf = qpos.copy()
            mujoco.mj_integratePos(
                self.model, qpos_cf, qvel + 0.5 * qacc_counterfactual * dt, dt
            )
            delta_qpos = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(self.model, delta_qpos, 1.0, qpos_cf, qpos_obs)

        return CounterfactualResult(
            type="ztcf",
            observed_acceleration=qacc_observed,
            counterfactual_acceleration=qacc_counterfactual,
            delta_acceleration=delta_qacc,
            observed_position=qpos_obs,
            counterfactual_position=qpos_cf,
            delta_position=delta_qpos,
            torque_attributed_effect=delta_qacc,  # ZTCF attributes to torques
            velocity_attributed_effect=None,
            residual=self._oracle_residual(
                qacc_counterfactual + delta_qacc, qpos, qvel, ctrl
            ),
        )

    def control_component_at(self, qpos: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        """Unconstrained control acceleration ``M(q)⁻¹ τ`` at ``q`` (#14943).

        Equals ZVCF only when no constraint is active; :meth:`zvcf` publishes
        the constrained ``zvcf/2`` (ADR-0062).

        ``ctrl`` names the legacy parameter; the vector is generalized force
        ``τ`` with ``nv`` entries, not MuJoCo actuator commands (``nu``).
        """
        qpos = require_strict_float64_vector(qpos, "qpos", length=self.model.nq)
        tau_arr = require_strict_float64_vector(ctrl, "tau", length=self.model.nv)
        self._data_counterfactual.qpos[:] = qpos
        self._data_counterfactual.qvel[:] = 0
        self._data_counterfactual.ctrl[:] = 0
        mujoco.mj_forward(self.model, self._data_counterfactual)
        mass = full_mass_matrix(mujoco, self.model, self._data_counterfactual)
        return np.linalg.solve(mass, tau_arr)

    def _control_acceleration(
        self, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
    ) -> np.ndarray:
        """ADR-0062 ``zvcf/2``, the complement of what :meth:`ztcf` publishes."""
        return actuator_zvcf(self.model, self._data_counterfactual, qpos, qvel, ctrl)

    def zvcf(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
        dt: float = 0.01,
        compute_trajectories: bool = False,
    ) -> CounterfactualResult:
        """Zero-Velocity Counterfactual (ZVCF) - Guideline G2.

        ZVCF is the *control component* of the acceleration at a fixed state
        (ADR-0062 ``zvcf/2``): ``a(q, v, tau) - a(q, v, 0)``, with ``tau`` the
        actuator torque at the observed state and the constraint branch frozen.
        Without active constraints this is ``M(q)^-1 tau``. The complementary
        ZTCF is the drift, so ``ztcf + zvcf`` is the observed acceleration with
        gravity counted once. The identity is pointwise only; integrated
        counterfactual trajectories do not generally sum.

        Here ``counterfactual_acceleration`` is the ZVCF control component,
        ``delta_acceleration`` is observed minus ZVCF (the drift), and
        ``torque_attributed_effect`` carries the control component.

        The former gravity-only behaviour is
        :meth:`zero_velocity_zero_torque`.

        Args:
            qpos: Joint positions [nv]
            qvel: Joint velocities [nv]
            ctrl: Applied control torques [nu]
            dt: Timestep for trajectory prediction [s]
            compute_trajectories: If True, integrate forward one step

        Returns:
            CounterfactualResult with the control component

        Raises:
            UnsupportedCounterfactualError: If ``zvcf/2`` cannot be certified,
                e.g. the torque changes the contact branch (see
                :mod:`zvcf_same_branch`). No fallback value is returned.
        """
        qpos, qvel, ctrl = self._validate_state(qpos, qvel, ctrl)
        qacc_observed = self._validated_observed_acceleration(qpos, qvel, ctrl)
        qacc_counterfactual = self._control_acceleration(qpos, qvel, ctrl)
        delta_qacc = qacc_observed - qacc_counterfactual
        residual = self._oracle_residual(
            qacc_counterfactual + delta_qacc, qpos, qvel, ctrl
        )
        if not (
            np.all(np.isfinite(qacc_counterfactual))
            and np.all(np.isfinite(delta_qacc))
            and np.isfinite(residual)
        ):
            raise ValueError("ZVCF produced non-finite acceleration or residual.")

        qpos_obs = None
        qpos_cf = None
        delta_qpos = None

        if compute_trajectories:
            qpos_obs = qpos.copy()
            mujoco.mj_integratePos(
                self.model, qpos_obs, qvel + 0.5 * qacc_observed * dt, dt
            )
            # Counterfactual starts from rest and is driven by torques only.
            qpos_cf = qpos.copy()
            mujoco.mj_integratePos(
                self.model, qpos_cf, 0.5 * qacc_counterfactual * dt, dt
            )
            delta_qpos = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(self.model, delta_qpos, 1.0, qpos_cf, qpos_obs)

        return CounterfactualResult(
            type="zvcf",
            observed_acceleration=qacc_observed,
            counterfactual_acceleration=qacc_counterfactual,
            delta_acceleration=delta_qacc,
            observed_position=qpos_obs,
            counterfactual_position=qpos_cf,
            delta_position=delta_qpos,
            torque_attributed_effect=qacc_counterfactual,
            velocity_attributed_effect=None,
            residual=residual,
        )

    def zero_velocity_zero_torque(
        self, qpos: np.ndarray, qvel: np.ndarray
    ) -> CounterfactualResult:
        """Gravity-only comparison: the former ``zvcf()`` behaviour (#11553).

        Compares the observed unforced acceleration at ``(qpos, qvel)`` with
        the acceleration at ``qpos`` with velocity and control both zero. The
        difference is the velocity-dependent (Coriolis/centrifugal) effect.
        """
        qpos = require_strict_float64_vector(qpos, "qpos", length=self.model.nq)
        qvel = require_strict_float64_vector(qvel, "qvel", length=self.model.nv)
        qacc_observed = self._forward_acceleration_zero_actuation(
            self._data_observed, qpos, qvel
        )
        qacc_counterfactual = self._forward_acceleration_zero_actuation(
            self._data_counterfactual, qpos, 0
        )
        delta_qacc = qacc_observed - qacc_counterfactual
        return CounterfactualResult(
            type="zero_velocity_zero_torque",
            observed_acceleration=qacc_observed,
            counterfactual_acceleration=qacc_counterfactual,
            delta_acceleration=delta_qacc,
            observed_position=None,
            counterfactual_position=None,
            delta_position=None,
            torque_attributed_effect=None,
            velocity_attributed_effect=delta_qacc,
            residual=self._oracle_residual(
                qacc_counterfactual + delta_qacc,
                qpos,
                qvel,
                np.zeros(self.model.nu),
            ),
        )

    def analyze_trajectory_ztcf(
        self,
        qpos_traj: np.ndarray,
        qvel_traj: np.ndarray,
        ctrl_traj: np.ndarray,
    ) -> list[CounterfactualResult]:
        """Perform ZTCF analysis on entire trajectory.

        Args:
            qpos_traj: Position trajectory [N × nv]
            qvel_traj: Velocity trajectory [N × nv]
            ctrl_traj: Control trajectory [N × nu]

        Returns:
            List of CounterfactualResult (ZTCF) for each timestep
        """
        if qpos_traj is None:
            raise ValueError("qpos_traj must be provided")
        results = []

        for i in range(len(qpos_traj)):
            result = self.ztcf(qpos_traj[i], qvel_traj[i], ctrl_traj[i])
            results.append(result)

        return results

    def analyze_trajectory_zvcf(
        self,
        qpos_traj: np.ndarray,
        qvel_traj: np.ndarray,
        ctrl_traj: np.ndarray,
    ) -> list[CounterfactualResult]:
        """Perform ZVCF analysis on entire trajectory.

        Args:
            qpos_traj: Position trajectory [N × nv]
            qvel_traj: Velocity trajectory [N × nv]
            ctrl_traj: Control trajectory [N × nu]

        Returns:
            List of CounterfactualResult (ZVCF) for each timestep
        """
        if qpos_traj is None:
            raise ValueError("qpos_traj must be provided")
        results = []

        for i in range(len(qpos_traj)):
            result = self.zvcf(qpos_traj[i], qvel_traj[i], ctrl_traj[i])
            results.append(result)

        return results

    def plot_counterfactual_comparison(
        self,
        times: np.ndarray,
        results: list[CounterfactualResult],
        joint_idx: int = 0,
    ) -> None:
        """Plot counterfactual comparison for a single joint.

        Creates comparison plot showing:
        - Observed acceleration
        - Counterfactual acceleration
        - Delta (causal attribution)

        Args:
            times: Time array [N]
            results: Counterfactual results for trajectory
            joint_idx: Joint index to plot
        """
        if times is None:
            raise ValueError("times must be provided")
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("Matplotlib not available - cannot plot counterfactual")
            return

        cf_type = results[0].type

        # Extract data
        observed = np.array([r.observed_acceleration[joint_idx] for r in results])
        counterfactual = np.array(
            [r.counterfactual_acceleration[joint_idx] for r in results]
        )  # noqa: E501
        delta = np.array([r.delta_acceleration[joint_idx] for r in results])

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        # Observed
        axes[0].plot(times, observed, "k-", linewidth=2, label="Observed")
        axes[0].set_ylabel("Observed Accel [rad/s²]")
        axes[0].legend()
        axes[0].grid(True)

        # Counterfactual
        axes[1].plot(times, counterfactual, "b--", linewidth=2, label="Counterfactual")
        axes[1].set_ylabel("Counterfactual Accel [rad/s²]")
        axes[1].legend()
        axes[1].grid(True)

        # Delta (causal attribution)
        axes[2].plot(times, delta, "r-", linewidth=2, label="Delta (Attribution)")
        axes[2].axhline(y=0, color="gray", linestyle="-", alpha=0.5)
        axes[2].set_ylabel("Delta Accel [rad/s²]")
        axes[2].set_xlabel("Time [s]")
        axes[2].legend()
        axes[2].grid(True)

        title = (
            "ZTCF: Torque Attribution"
            if cf_type == "ztcf"
            else "ZVCF: Control Component"
        )  # noqa: E501
        plt.suptitle(f"{title} (Joint {joint_idx})")
        plt.tight_layout()
        plt.show()
