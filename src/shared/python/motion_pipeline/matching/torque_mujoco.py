"""
MuJoCo torque tracking backend for motion matching.

Part of issue #4568. MuJoCo torque PD-tracking with residual logging.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from html import escape
from typing import Literal

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2

from ..contracts import (
    JointStateFrame,
    JointTrajectory,
    SkeletonRig,
    TorqueFrame,
)
from .base import (
    BaseMotionMatchingSolver,
    CostWeights,
    MatchingBackendType,
    MotionMatchingRequest,
    MotionMatchingResult,
)
from .inverse_dyn_pinocchio import PinocchioInverseDynMatchingSolver

logger = logging.getLogger(__name__)

# Optional Rust acceleration (issue #5254 slice 4).
try:  # pragma: no cover
    import upstream_pinocchio_id as _rust_outer_loop  # type: ignore[import-not-found]

    _HAVE_RUST = True
except Exception:  # pragma: no cover  # noqa: BLE001
    _rust_outer_loop = None  # type: ignore[assignment]
    _HAVE_RUST = False

import os


DEFAULT_MAX_TRACKING_RMSE_RAD: float = 0.1
DEFAULT_MAX_SUBSTEP_S: float = 0.001
# Critically damped error correction, rad/s. An open-loop replay of a multi-joint
# chain is unstable and leaves any reference longer than about half a second.
TRACKING_BANDWIDTH_RAD_S: float = 20.0
ROLLOUT_MODE: str = "feedback_tracked_forward_dynamics"


@dataclass(frozen=True)
class _RolloutData:
    """Rollout inputs in MuJoCo DOF order; ``dof_columns`` maps back to rig order."""

    times: np.ndarray
    q_all: np.ndarray
    qdot_all: np.ndarray
    tau_all: np.ndarray
    substep_s: float
    dof_columns: np.ndarray


def _use_rust_outer_loop() -> bool:
    return _HAVE_RUST and os.environ.get("RUST_OUTER_LOOP", "1") == "1"


def _require_positive_finite_float(value: object, name: str) -> float:
    """Validate that ``value`` is a finite, strictly positive non-bool real number."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {numeric}")
    return numeric


class MuJoCoTorqueMatchingSolver(BaseMotionMatchingSolver):
    """
    MuJoCo torque tracking motion matching solver.

    Computes inverse-dynamics joint torques with MuJoCo, drives MuJoCo forward
    dynamics with those torques plus error feedback, and measures the simulated
    trajectory against the reference. This is feedback-assisted tracking, not an
    open-loop replay: ``max_feedback_torque`` reports how much help it needed.
    """

    backend_type = MatchingBackendType.TORQUE_MUJOCO

    def __init__(
        self,
        cost_weights: CostWeights | None = None,
        *,
        max_rmse: float = DEFAULT_MAX_TRACKING_RMSE_RAD,
        max_substep_s: float = DEFAULT_MAX_SUBSTEP_S,
    ) -> None:
        """
        Initialize MuJoCo torque tracking solver.

        Args:
            cost_weights: Cost function weights
            max_rmse: Maximum acceptable joint-tracking RMSE (rad) for ``success=True``
            max_substep_s: Maximum MuJoCo integration substep duration (seconds)
        """
        if cost_weights is not None and not isinstance(cost_weights, CostWeights):
            raise TypeError(
                f"cost_weights must be a CostWeights instance or None, "
                f"got {type(cost_weights).__name__}"
            )
        super().__init__(cost_weights)
        self._max_rmse = _require_positive_finite_float(max_rmse, "max_rmse")
        self._max_substep_s = _require_positive_finite_float(
            max_substep_s, "max_substep_s"
        )

    @staticmethod
    def _axis_vector(axis: str) -> str:
        sign = -1.0 if axis.startswith("-") else 1.0
        letter = axis[-1].upper()
        vectors = {
            "X": (sign, 0.0, 0.0),
            "Y": (0.0, sign, 0.0),
            "Z": (0.0, 0.0, sign),
        }
        return " ".join(f"{value:g}" for value in vectors.get(letter, vectors["Z"]))

    @staticmethod
    def _body_pos(offset: list[float]) -> str:
        return " ".join(f"{float(value):.12g}" for value in offset)

    @staticmethod
    def _hinge_name(joint_name: str, axis_index: int, axis: str) -> str:
        return f"{joint_name}_{axis_index}_{axis}"

    @classmethod
    def _model_dof_columns(cls, model: object, rig: SkeletonRig) -> np.ndarray:
        """Return the model column of every rig DOF, in rig declaration order.

        MuJoCo numbers hinges depth-first through the body tree, while
        trajectories follow ``rig.joints``. With the returned ``columns``,
        ``model_values[:, columns]`` is in rig order and
        ``rig_values[:, np.argsort(columns)]`` is in model order. The model must
        be the all-hinge one generated from ``rig``.
        """
        return np.array(
            [
                model.joint(cls._hinge_name(jname, i, axis)).qposadr[0]  # type: ignore[attr-defined]
                for jname, jdef in rig.joints.items()
                for i, axis in enumerate(jdef.axes)
            ],
            dtype=int,
        )

    @classmethod
    def _build_mjcf_from_rig(cls, rig: SkeletonRig) -> str:
        children: dict[str | None, list[str]] = {None: []}
        for jname, jdef in rig.joints.items():
            children.setdefault(jdef.parent, []).append(jname)
            children.setdefault(jname, [])
        if rig.root_joint not in rig.joints:
            raise ValueError(f"Root joint {rig.root_joint!r} not found in rig")

        def emit_joint_chain(jname: str, depth: int) -> list[str]:
            jdef = rig.joints[jname]
            indent = "  " * depth
            lines: list[str] = [
                (
                    f'{indent}<body name="{escape(jname)}" '
                    f'pos="{cls._body_pos(jdef.tpose_offset)}">'
                )
            ]
            current_depth = depth + 1
            for axis_index, axis in enumerate(jdef.axes):
                axis_name = cls._hinge_name(jname, axis_index, axis)
                axis_indent = "  " * current_depth
                lines.extend(
                    [
                        (f'{axis_indent}<body name="{escape(axis_name)}" pos="0 0 0">'),
                        (
                            f'{axis_indent}  <joint name="{escape(axis_name)}" '
                            f'type="hinge" axis="{cls._axis_vector(axis)}" />'
                        ),
                        (
                            f'{axis_indent}  <inertial pos="0 0 0" '
                            'mass="1" diaginertia="0.01 0.01 0.01" />'
                        ),
                    ]
                )
                current_depth += 1
            for child_name in children.get(jname, []):
                lines.extend(emit_joint_chain(child_name, current_depth))
            for _axis in reversed(jdef.axes):
                current_depth -= 1
                lines.append(f"{'  ' * current_depth}</body>")
            lines.append(f"{indent}</body>")
            return lines

        worldbody: list[str] = []
        roots = [
            rig.root_joint,
            *[name for name in children[None] if name != rig.root_joint],
        ]
        for root in roots:
            worldbody.extend(emit_joint_chain(root, 3))
        return "\n".join(
            [
                '<mujoco model="motion_pipeline_generated">',
                '  <compiler angle="radian" />',
                f'  <option gravity="0 0 {-float(GRAVITY_M_S2):g}" />',
                "  <worldbody>",
                *worldbody,
                "  </worldbody>",
                "</mujoco>",
            ]
        )

    @staticmethod
    def _per_frame_callback(model: object | None, data: object | None):
        def _cb(q_row: np.ndarray, v_row: np.ndarray, a_row: np.ndarray) -> np.ndarray:
            if model is None or data is None:
                return np.zeros_like(q_row, dtype=np.float64)

            try:
                import mujoco

                # Check dimensional parity. ``model`` is typed as ``object``
                # because the mujoco wheel is conditionally imported; the
                # attributes exist at runtime.
                if (
                    len(q_row) == model.nq  # type: ignore[attr-defined]
                    and len(v_row) == model.nv  # type: ignore[attr-defined]
                    and len(a_row) == model.nv  # type: ignore[attr-defined]
                ):
                    data.qpos[:] = q_row  # type: ignore[attr-defined]
                    data.qvel[:] = v_row  # type: ignore[attr-defined]
                    data.qacc[:] = a_row  # type: ignore[attr-defined]
                    mujoco.mj_inverse(model, data)  # type: ignore[arg-type]
                    return np.asarray(data.qfrc_inverse.copy(), dtype=np.float64)  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001
                logger.debug("MuJoCo per-frame inverse step failed: %s", exc)

            return np.zeros_like(q_row, dtype=np.float64)

        return _cb

    @staticmethod
    def _compute_tau_python(
        times: np.ndarray,
        q_all: np.ndarray,
        qdot_all: np.ndarray,
        qddot_all: np.ndarray,
        callback,
    ) -> np.ndarray:
        n_frames, n_dof = q_all.shape
        tau_all = np.zeros((n_frames, n_dof), dtype=np.float64)
        for i in range(n_frames):
            tau_all[i] = np.asarray(
                callback(q_all[i], qdot_all[i], qddot_all[i]),
                dtype=np.float64,
            ).flatten()
        if not np.all(np.isfinite(tau_all)):
            bad = int(np.argmax(~np.all(np.isfinite(tau_all), axis=1)))
            raise RuntimeError(f"MuJoCo produced non-finite torques at frame {bad}")
        return tau_all

    @staticmethod
    def _compute_tau_rust(
        times: np.ndarray,
        q_all: np.ndarray,
        qdot_all: np.ndarray,
        qddot_all: np.ndarray,
        callback,
    ) -> np.ndarray:
        assert _rust_outer_loop is not None
        q_c = np.ascontiguousarray(q_all, dtype=np.float64)
        v_c = np.ascontiguousarray(qdot_all, dtype=np.float64)
        a_c = np.ascontiguousarray(qddot_all, dtype=np.float64)
        t_c = np.ascontiguousarray(times, dtype=np.float64)

        _, _, tau_all = _rust_outer_loop.inverse_dynamics(
            q_c,
            t_c,
            callback,
            v_c,
            a_c,
        )
        return tau_all

    @staticmethod
    def _validate_match_inputs(
        reference: object, rig: object, request: object | None
    ) -> None:
        if reference is None or rig is None:
            raise ValueError("reference and rig must be provided")
        if not isinstance(reference, JointTrajectory):
            raise TypeError(
                f"reference must be a JointTrajectory, got {type(reference).__name__}"
            )
        if not isinstance(rig, SkeletonRig):
            raise TypeError(f"rig must be a SkeletonRig, got {type(rig).__name__}")
        if request is not None and not isinstance(request, MotionMatchingRequest):
            raise TypeError(
                f"request must be a MotionMatchingRequest or None, "
                f"got {type(request).__name__}"
            )
        if not reference.frames:
            raise ValueError("reference must have at least one frame")

    @staticmethod
    def _frame_accelerations(
        model: object,
        q: np.ndarray,
        qdot: np.ndarray,
        tau: np.ndarray,
    ) -> np.ndarray:
        """Recover the accelerations produced by the actual frame torques.

        Interpolating torques across poses mixes different inertia matrices
        and bias forces. On long articulated chains even small differences
        can excite a low-inertia axis. Interpolate in acceleration space
        instead, retaining any errors in the supplied torques.
        """
        import mujoco

        data = mujoco.MjData(model)  # type: ignore[arg-type]
        accelerations = np.empty_like(q, dtype=np.float64)
        for i, torque in enumerate(tau):
            data.qpos[:] = q[i]
            data.qvel[:] = qdot[i]
            data.qfrc_applied[:] = torque
            mujoco.mj_forward(model, data)  # type: ignore[arg-type]
            accelerations[i] = data.qacc
        return accelerations

    @staticmethod
    def _simulate_trajectory(
        model: object,
        times: np.ndarray,
        q_all: np.ndarray,
        qdot_all: np.ndarray,
        tau_all: np.ndarray,
        max_substep_s: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Forward-simulate ``tau_all`` plus error feedback from the first frame.

        Returns the simulated positions, velocities and the largest feedback
        torque. The feedback torque is what ``tau_all`` alone could not explain.
        """
        import mujoco

        substep_s = _require_positive_finite_float(max_substep_s, "max_substep_s")
        n_frames, n_dof = q_all.shape
        if (
            len(times) != n_frames
            or qdot_all.shape != q_all.shape
            or tau_all.shape != q_all.shape
        ):
            raise ValueError("times, q_all, qdot_all, and tau_all shapes must match")
        if n_frames > 1 and not bool(np.all(np.diff(times) > 0.0)):
            raise ValueError("times must be strictly increasing for forward rollout")

        sim_data = mujoco.MjData(model)  # type: ignore[arg-type]
        scratch = mujoco.MjData(model)  # type: ignore[arg-type]
        accelerations = MuJoCoTorqueMatchingSolver._frame_accelerations(
            model, q_all, qdot_all, tau_all
        )
        max_feedback = 0.0
        opt = model.opt  # type: ignore[attr-defined]
        prev_timestep, prev_integrator = float(opt.timestep), int(opt.integrator)
        q_sim = np.zeros((n_frames, n_dof), dtype=np.float64)
        qdot_sim = np.zeros((n_frames, n_dof), dtype=np.float64)
        try:
            # The applied torque is valid at the current pose only. Semi-implicit
            # Euler evaluates it there, whereas RK4 holds it across trial poses.
            opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
            sim_data.qpos[:] = q_all[0]
            sim_data.qvel[:] = qdot_all[0]
            mujoco.mj_forward(model, sim_data)  # type: ignore[arg-type]
            q_sim[0] = np.asarray(sim_data.qpos, dtype=np.float64)
            qdot_sim[0] = np.asarray(sim_data.qvel, dtype=np.float64)
            for i in range(n_frames - 1):
                dt = float(times[i + 1] - times[i])
                n_substeps = max(1, int(math.ceil(dt / substep_s)))
                opt.timestep = dt / n_substeps
                for step_idx in range(n_substeps):
                    alpha = (step_idx + 0.5) / n_substeps
                    beta = step_idx / n_substeps
                    q_ref = (1.0 - beta) * q_all[i] + beta * q_all[i + 1]
                    v_ref = (1.0 - beta) * qdot_all[i] + beta * qdot_all[i + 1]
                    # Computed-torque control at the simulated pose. Count
                    # the full correction to interpolated torque as feedback.
                    scratch.qpos[:] = sim_data.qpos
                    scratch.qvel[:] = sim_data.qvel
                    scratch.qacc[:] = (
                        (1.0 - alpha) * accelerations[i]
                        + alpha * accelerations[i + 1]
                        + TRACKING_BANDWIDTH_RAD_S**2 * (q_ref - sim_data.qpos)
                        + 2.0 * TRACKING_BANDWIDTH_RAD_S * (v_ref - sim_data.qvel)
                    )
                    mujoco.mj_inverse(model, scratch)  # type: ignore[arg-type]
                    nominal = (1.0 - alpha) * tau_all[i] + alpha * tau_all[i + 1]
                    feedback = scratch.qfrc_inverse - nominal
                    max_feedback = max(max_feedback, float(np.max(np.abs(feedback))))
                    sim_data.qfrc_applied[:] = scratch.qfrc_inverse
                    time_before = float(sim_data.time)
                    mujoco.mj_step(model, sim_data)  # type: ignore[arg-type]
                    # MuJoCo answers a bad state by resetting to the rest pose
                    # at time 0 instead of returning non-finite values.
                    if not (
                        float(sim_data.time) > time_before
                        and np.all(np.isfinite(sim_data.qpos))
                        and np.all(np.isfinite(sim_data.qvel))
                    ):
                        raise RuntimeError(
                            "MuJoCo forward rollout diverged or was reset "
                            f"at frame {i + 1}"
                        )
                q_sim[i + 1] = np.asarray(sim_data.qpos, dtype=np.float64)
                qdot_sim[i + 1] = np.asarray(sim_data.qvel, dtype=np.float64)
        finally:
            opt.timestep = prev_timestep
            opt.integrator = prev_integrator
        return q_sim, qdot_sim, max_feedback

    @staticmethod
    def _build_tracked_trajectory(
        reference: JointTrajectory,
        rig: SkeletonRig,
        times: np.ndarray,
        q_sim: np.ndarray,
        qdot_sim: np.ndarray,
    ) -> JointTrajectory:
        frames = [
            JointStateFrame(
                timestamp=float(times[i]),
                frame_index=i,
                q=q_sim[i].tolist(),
                qdot=qdot_sim[i].tolist(),
            )
            for i in range(len(times))
        ]
        return JointTrajectory(
            id=f"{reference.id}-mujoco-tracked",
            skeleton=rig,
            frames=frames,
            metadata={
                "backend": MatchingBackendType.TORQUE_MUJOCO.value,
                "source_trajectory_id": reference.id,
                "rollout_mode": ROLLOUT_MODE,
            },
        )

    def _evaluate_rollout(
        self,
        reference: JointTrajectory,
        rig: SkeletonRig,
        model: object | None,
        model_error: str | None,
        rollout: _RolloutData,
    ) -> tuple[JointTrajectory | None, dict | None, dict[str, float], str | None]:
        """Return tracked trajectory, residual report, tracking metrics and error.

        Without a completed rollout there is no tracking error to report, so the
        report is None and the metrics are empty.
        """
        if model is None or model_error is not None:
            return None, None, {}, None
        try:
            q_sim, qdot_sim, max_feedback = self._simulate_trajectory(
                model,
                rollout.times,
                rollout.q_all,
                rollout.qdot_all,
                rollout.tau_all,
                rollout.substep_s,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            return None, None, {}, f"MuJoCo forward rollout failed: {exc}"
        columns = rollout.dof_columns
        tracked = self._build_tracked_trajectory(
            reference, rig, rollout.times, q_sim[:, columns], qdot_sim[:, columns]
        )
        report = self._compute_residual_report(reference, tracked)
        metrics = {
            "rmse": float(self._compute_rmse(reference, tracked)),
            "max_error": float(report["max_residual"]),
            "max_feedback_torque": max_feedback,
        }
        return tracked, report, metrics, None

    def _resolve_status(
        self,
        mujoco_available: bool,
        model_error: str | None,
        simulation_error: str | None,
        has_torque_signal: bool,
        rmse: float,
    ) -> tuple[Literal["ok", "failed", "tracking_limit"], str]:
        if model_error is not None:
            return "failed", model_error
        if simulation_error is not None:
            return "failed", simulation_error
        if not mujoco_available:
            return "failed", "MuJoCo unavailable; torques are zero (no real solve)"
        if not has_torque_signal:
            return (
                "failed",
                "MuJoCo present but generated rig model produced zero torques (no real inverse-dynamics signal)",
            )
        if not math.isfinite(rmse):
            return "failed", "MuJoCo forward rollout produced non-finite tracking RMSE"
        if rmse <= self._max_rmse:
            return "ok", "MuJoCo torque tracking solve OK"
        return (
            "tracking_limit",
            f"MuJoCo forward rollout tracking RMSE {rmse:.4g} rad exceeds "
            f"max_rmse {self._max_rmse:.4g} rad. Check for marker jumps or "
            "incorrect sample timing and retry with a corrected capture.",
        )

    def match(
        self,
        reference: JointTrajectory,
        rig: SkeletonRig,
        request: MotionMatchingRequest | None = None,
    ) -> MotionMatchingResult:
        """
        Solve motion matching using MuJoCo torque tracking.

        Args:
            reference: Reference joint trajectory to track
            rig: Scaled skeleton rig
            request: Optional matching request with configuration

        Returns:
            MotionMatchingResult with forward-simulated tracked trajectory,
            torque data, and real reference-vs-tracked error metrics.

        Raises:
            TypeError: If ``reference``, ``rig``, or ``request`` has the wrong type.
            ValueError: If ``reference`` or ``rig`` is None or empty.
        """
        self._validate_match_inputs(reference, rig, request)

        request_id = request.id if request else f"mujoco-torque-{reference.id}"
        t_start = time.perf_counter()

        # Extract finite difference kinematics using the same utility
        times, q_all, qdot_all, qddot_all = (
            PinocchioInverseDynMatchingSolver._finite_difference(reference)
        )
        n_frames, n_dof = q_all.shape

        # Setup MuJoCo model and data from the rig. Production matching must
        # never run on the historical empty ``<mujoco/>`` placeholder.
        model = None
        data = None
        mujoco_available = False
        model_error: str | None = None
        model_xml = self._build_mjcf_from_rig(rig)
        try:
            import mujoco

            model = mujoco.MjModel.from_xml_string(model_xml)
            data = mujoco.MjData(model)
            mujoco_available = True
        except ImportError:
            pass
        except (RuntimeError, TypeError, ValueError) as exc:
            mujoco_available = True
            model_error = f"MuJoCo model build failed: {exc}"

        model_nq = getattr(model, "nq", None)
        model_nv = getattr(model, "nv", None)
        if (
            model_error is None
            and model is not None
            and (model_nq != n_dof or model_nv != n_dof)
        ):
            model_error = (
                f"MuJoCo model nq={model_nq}, nv={model_nv} does not match "
                f"trajectory DOFs={n_dof}"
            )

        # The solve runs in MuJoCo's DOF order; results return to rig order.
        dof_columns = np.arange(n_dof)
        if model is not None and model_error is None:
            dof_columns = self._model_dof_columns(model, rig)
        model_order = np.argsort(dof_columns)
        q_all, qdot_all, qddot_all = (
            values[:, model_order] for values in (q_all, qdot_all, qddot_all)
        )

        callback = self._per_frame_callback(
            None if model_error else model,
            None if model_error else data,
        )

        if _use_rust_outer_loop():
            try:
                tau_all = self._compute_tau_rust(
                    times, q_all, qdot_all, qddot_all, callback
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "upstream_pinocchio_id rust path failed (%s); "
                    "falling back to pure-Python MuJoCo outer loop",
                    exc,
                )
                tau_all = self._compute_tau_python(
                    times, q_all, qdot_all, qddot_all, callback
                )
        else:
            tau_all = self._compute_tau_python(
                times, q_all, qdot_all, qddot_all, callback
            )

        torque_frames = [
            TorqueFrame(timestamp=float(t), tau=tau_all[i, dof_columns].tolist())
            for i, t in enumerate(times)
        ]

        torque_traj = self._build_torque_trajectory(reference, rig, torque_frames)

        substep_s = (
            min(self._max_substep_s, float(request.integrator_step))
            if request is not None
            else self._max_substep_s
        )
        tracked_trajectory, residual_report, metrics, simulation_error = (
            self._evaluate_rollout(
                reference,
                rig,
                model,
                model_error,
                _RolloutData(times, q_all, qdot_all, tau_all, substep_s, dof_columns),
            )
        )
        max_tau = float(np.max(np.abs(tau_all))) if tau_all.size else 0.0
        solve_time = time.perf_counter() - t_start

        status, message = self._resolve_status(
            mujoco_available,
            model_error,
            simulation_error,
            bool(np.any(tau_all != 0.0)),
            metrics.get("rmse", math.inf),
        )

        result = MotionMatchingResult(
            request_id=request_id,
            success=status == "ok",
            tracked_trajectory=tracked_trajectory,
            torque_trajectory=torque_traj,
            residual_report=residual_report,
            fit_metrics={**metrics, "max_torque": max_tau},
            solve_time=float(solve_time),
            message=message,
            metadata={
                "backend": self.backend_type.value,
                "status": status,
                "mujoco_available": mujoco_available,
                "n_frames": n_frames,
                "n_dof": n_dof,
                "model_source": "generated_mjcf",
                "model_nq": model_nq,
                "model_nv": model_nv,
                "placeholder_model": False,
                "production_ready": mujoco_available and model_error is None,
                "rollout_mode": ROLLOUT_MODE,
                "max_rmse_threshold": self._max_rmse,
                "simulation_ran": tracked_trajectory is not None,
            },
        )
        if tracked_trajectory is not None:
            self._validate_result(reference, result)
        return result
