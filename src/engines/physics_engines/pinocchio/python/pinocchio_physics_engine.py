"""Pinocchio Physics Engine wrapper implementation.

Wraps pinocchio to provide a compliant PhysicsEngine interface.

Inherits from BasePhysicsEngine to eliminate DRY violations for checkpoint
save/restore, model loading boilerplate, model name tracking, and
initialization patterns.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from src.shared.python.body_part_viz import AxialLoadFrame
from src.shared.python.core.contracts import (
    check_finite,
    invariant,
    postcondition,
    precondition,
)
from src.shared.python.engine_core import zvcf_adapter as zc
from src.shared.python.engine_core.base_physics_engine import (
    BasePhysicsEngine,
)
from src.shared.python.engine_core.capabilities import (
    CapabilityLevel,
    EngineCapabilities,
)
from src.shared.python.engine_core.engine_availability import (
    PINOCCHIO_AVAILABLE,
)
from src.shared.python.force_overlay import ForceTorqueFrame
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.motion_matching.contact_law import ContactSample
from src.shared.python.simulation_backends.zvcf_v2 import AdapterCapability

if TYPE_CHECKING:
    from .pinocchio_force_torque import PinocchioForceTorqueSource

# Pinocchio imports - only import if available
if PINOCCHIO_AVAILABLE:
    import pinocchio as pin

from src.shared.python.core import constants


def _require_pinocchio() -> None:
    """Precondition for model loading: the bindings imported with this module.

    ``pin`` is bound only when ``PINOCCHIO_AVAILABLE`` was true at import time
    (a ``MagicMock`` injected into ``sys.modules`` by a unit-test conftest is
    rejected there), or when a caller binds it explicitly. Loading without it
    must fail as a missing requirement, not as a ``NameError`` deep inside the
    loader.

    Raises:
        ImportError: If the Pinocchio bindings are not bound to ``pin``.
    """
    if "pin" not in globals():
        raise ImportError(
            "Pinocchio Python bindings are not available; install pin>=2.6.0"
        )


logger = get_logger(__name__)

DEFAULT_TIME_STEP = float(constants.DEFAULT_TIME_STEP)
PinocchioIntegrator = Literal["semi_implicit", "rk4"]


@invariant(
    lambda self: self.model is None or self.data is not None,
    "If model is loaded, data must also be initialized",
)
@invariant(
    lambda self: self.time >= 0.0,
    "Simulation time must be non-negative",
)
class PinocchioPhysicsEngine(BasePhysicsEngine):
    """Encapsulates Pinocchio model, data, and simulation control.

    Implements the shared PhysicsEngine protocol via BasePhysicsEngine.

    Inherits common functionality from BasePhysicsEngine:
    - Model loading with path validation and error handling
    - Checkpoint save/restore (protocol-compatible path)
    - Model name tracking (uses pinocchio model.name)
    - String representation
    """

    def __init__(self) -> None:
        """Initialize the Pinocchio physics engine."""
        super().__init__()

        # State arrays (pinocchio manages own state, not EngineState)
        self.q: np.ndarray = np.array([])
        self.v: np.ndarray = np.array([])
        self.a: np.ndarray = np.array([])
        self.tau: np.ndarray = np.array([])
        self._contact_samples: dict[str, ContactSample] = {}
        self._force_torque_source: PinocchioForceTorqueSource | None = None
        self.constraint_models: list[Any] = []
        self.time: float = 0.0
        self.integrator: PinocchioIntegrator = "rk4"

    @property
    def is_initialized(self) -> bool:
        """Check if the engine has a loaded model and data."""
        return self.model is not None and self.data is not None

    @property
    def engine_type(self) -> str:
        """Get engine type identifier."""
        return "pinocchio"

    @property
    def model_name(self) -> str:
        """Return the name of the currently loaded model."""
        if self.model:
            return cast(str, self.model.name)
        return self.model_name_str

    def _require_vector(
        self,
        name: str,
        value: np.ndarray,
        expected_length: int,
    ) -> np.ndarray:
        """Validate that an input is a one-dimensional vector of expected length."""
        if value is None:
            raise ValueError(f"{name} must be provided")

        value_arr = np.asarray(value, dtype=np.float64)
        if value_arr.ndim != 1:
            raise ValueError(
                f"{name} dimension mismatch: expected length {expected_length}, "
                f"got shape {value_arr.shape}"
            )

        actual_length = int(value_arr.shape[0])
        if actual_length != expected_length:
            raise ValueError(
                f"{name} dimension mismatch: expected length {expected_length}, "
                f"got {actual_length}"
            )

        return value_arr

    def get_capabilities(self) -> EngineCapabilities:
        """Report Pinocchio capabilities, including lack of contact GRF support."""
        return EngineCapabilities(
            engine_name="Pinocchio",
            mass_matrix=CapabilityLevel.FULL,
            jacobian=CapabilityLevel.FULL,
            contact_forces=CapabilityLevel.NONE,
            force_visualization=CapabilityLevel.FULL,
            inverse_dynamics=CapabilityLevel.FULL,
            drift_acceleration=CapabilityLevel.FULL,
            forward_sim=CapabilityLevel.FULL,
            extra={"spatial_jacobian_order": "angular_linear"},
        )

    def _load_from_path_impl(self, path: str) -> None:
        """Pinocchio-specific model loading from URDF file path.

        Args:
            path: Validated path to URDF model file.
        """
        if path is None:
            raise ValueError("path must be provided")
        _require_pinocchio()
        if not path.endswith(".urdf"):
            logger.warning("Pinocchio loader expects URDF, got: %s", path)

        self.model = pin.buildModelFromUrdf(path)
        self.constraint_models.clear()
        self.data = self.model.createData()
        self.model_name_str = self.model.name

        # Initialize state
        self.q = pin.neutral(self.model)
        self.v = np.zeros(self.model.nv)
        self.a = np.zeros(self.model.nv)
        self.tau = np.zeros(self.model.nv)
        self.time = 0.0

    def _load_from_string_impl(self, content: str, extension: str | None) -> None:
        """Pinocchio-specific model loading from XML string.

        Args:
            content: Model definition string (URDF/XML).
            extension: File extension hint.
        """
        if content is None:
            raise ValueError("content must be provided")
        _require_pinocchio()
        if extension != "urdf":
            logger.warning("Pinocchio load_from_string mostly supports URDF.")

        self.model = pin.buildModelFromXML(content)
        self.constraint_models.clear()
        self.data = self.model.createData()
        self.model_name_str = "StringLoadedModel"

        self.q = pin.neutral(self.model)
        self.v = np.zeros(self.model.nv)
        self.a = np.zeros(self.model.nv)
        self.tau = np.zeros(self.model.nv)
        self.time = 0.0

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def reset(self) -> None:
        """Reset the simulation to its initial state."""
        if self.model:
            self.q = pin.neutral(self.model)
            self.v = np.zeros(self.model.nv)
            self.a = np.zeros(self.model.nv)
            self.tau = np.zeros(self.model.nv)
            self.time = 0.0
            # Refresh data
            self.forward()

    @precondition(
        lambda self, dt=None, **kwargs: self.is_initialized,
        "Engine must be initialized",
    )
    def step(
        self,
        dt: float | None = None,
        *,
        integrator: PinocchioIntegrator | None = None,
    ) -> None:
        """Advance the simulation by one time step."""
        if self.model is None or self.data is None:
            return

        time_step = dt if dt is not None else DEFAULT_TIME_STEP
        if time_step <= 0.0:
            raise ValueError("dt must be positive")

        method = self.integrator if integrator is None else integrator
        if method == "rk4":
            self._step_rk4(time_step)
        elif method == "semi_implicit":
            self._step_semi_implicit(time_step)
        else:
            raise ValueError(f"Unsupported Pinocchio integrator: {method!r}")

        self.time += time_step
        self.forward()

    def _step_semi_implicit(self, dt: float) -> None:
        """Advance with velocity-first symplectic Euler integration."""
        if self.model is None or self.data is None:
            return

        tau_total = self.tau + self._joint_damping_torque(self.v)
        self.a = pin.aba(self.model, self.data, self.q, self.v, tau_total)
        self.v = self.v + self.a * dt
        self.q = pin.integrate(self.model, self.q, self.v * dt)

    def _step_rk4(self, dt: float) -> None:
        """Advance with fourth-order Runge-Kutta on Pinocchio tangent state."""
        if self.model is None or self.data is None:
            return

        q0 = self.q.copy()
        v0 = self.v.copy()
        tau = self.tau.copy()

        def acceleration(q: np.ndarray, v: np.ndarray) -> np.ndarray:
            tau_total = tau + self._joint_damping_torque(v)
            return cast(np.ndarray, pin.aba(self.model, self.data, q, v, tau_total))

        a1 = acceleration(q0, v0)
        v2 = v0 + 0.5 * dt * a1
        q2 = pin.integrate(self.model, q0, 0.5 * dt * v0)

        a2 = acceleration(q2, v2)
        v3 = v0 + 0.5 * dt * a2
        q3 = pin.integrate(self.model, q0, 0.5 * dt * v2)

        a3 = acceleration(q3, v3)
        v4 = v0 + dt * a3
        q4 = pin.integrate(self.model, q0, dt * v3)

        a4 = acceleration(q4, v4)

        weighted_velocity = (v0 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
        weighted_acceleration = (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0

        self.q = pin.integrate(self.model, q0, dt * weighted_velocity)
        self.v = v0 + dt * weighted_acceleration
        self.a = a4.copy()

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def forward(self) -> None:
        """Compute forward kinematics/dynamics without advancing time."""
        if self.model is None or self.data is None:
            return

        pin.forwardKinematics(self.model, self.data, self.q, self.v, self.a)
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

    def get_time(self) -> float:
        """Get the current simulation time."""
        return self.time

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current state (positions, velocities)."""
        return self.q.copy(), self.v.copy()

    def get_canonical_state(self):
        """Export ADR-0026 ``canonical-v2`` state (#14936)."""
        from src.shared.python.pose_interchange.canonical_state import CanonicalState

        state: CanonicalState = super().get_canonical_state()
        return state

    def set_canonical_state(self, state) -> None:
        """Import ADR-0026 ``canonical-v2`` state (#14936)."""
        super().set_canonical_state(state)

    def get_joint_names(self) -> list[str]:
        """Get list of joint names matching generalized velocity dimensions (nv).

        Returns:
            List of unique, non-empty joint names of length nv in model order.
            Empty list if no model is loaded.
        """
        if self.model is None:
            return []

        nv = int(self.model.nv)
        if nv == 0:
            return []

        names: list[str] = [""] * nv
        njoints = getattr(self.model, "njoints", len(getattr(self.model, "joints", [])))
        # Pinocchio joint 0 is Universe (fixed, 0 DOFs). Joints 1..njoints-1 are the model joints.
        for j in range(1, njoints):
            try:
                joint = self.model.joints[j]
                nv_j = int(joint.nv)
                if nv_j == 0:
                    continue
                idx_v = int(joint.idx_v)
                raw_name = ""
                if hasattr(self.model, "names") and j < len(self.model.names):
                    raw_name = str(self.model.names[j])
                j_name = raw_name if raw_name else f"joint_{j}"

                if nv_j == 1:
                    if 0 <= idx_v < nv:
                        names[idx_v] = j_name
                else:
                    for d in range(nv_j):
                        if 0 <= idx_v + d < nv:
                            names[idx_v + d] = f"{j_name}_{d}"
            except (
                RuntimeError,
                ValueError,
                AttributeError,
                TypeError,
                IndexError,
            ) as exc:
                logger.debug("Error processing Pinocchio joint %d: %s", j, exc)
                continue

        for i in range(nv):
            if not names[i]:
                names[i] = f"dof_{i}"

        return names

    def get_link_transforms(self) -> dict[str, np.ndarray]:
        """Return frame poses without advancing the Pinocchio model."""
        if not self.is_initialized:
            raise RuntimeError("Engine must be initialized")
        assert self.model is not None and self.data is not None
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        result: dict[str, np.ndarray] = {}
        for frame_id, frame in enumerate(self.model.frames):
            pose = self.data.oMf[frame_id]
            transform = np.eye(4)
            transform[:3, :3] = pose.rotation
            transform[:3, 3] = pose.translation
            result[frame.name] = transform
        return result

    def set_state(self, q: np.ndarray, v: np.ndarray) -> None:
        """Set the current state and refresh derived kinematics."""
        if q is None:
            raise ValueError("q must be provided")
        if self.model is None:
            return

        if len(q) != self.model.nq:
            raise ValueError(f"q size {len(q)} does not match model nq={self.model.nq}")
        if len(v) != self.model.nv:
            raise ValueError(f"v size {len(v)} does not match model nv={self.model.nv}")
        self.q = q.copy()
        self.v = v.copy()
        # Refresh derived kinematics so Jacobians and frame placements are current
        self.forward()

    def set_control(self, u: np.ndarray) -> None:
        """Apply control inputs (torques/forces)."""
        if not (u is not None):
            raise ValueError("u must be provided")

        if self.model is None:
            return

        u_arr = self._require_vector("u", u, self.model.nv)
        self.tau = u_arr.copy()

    @precondition(lambda self, qacc: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Inverse dynamics must contain finite values")
    def compute_inverse_dynamics(self, qacc: np.ndarray) -> np.ndarray:
        """Compute torques required to achieve a given joint acceleration.

        Args:
            qacc: Desired joint acceleration vector (nv,)

        Returns:
            tau: Required joint torque vector (nv,)
        """
        if not (qacc is not None):
            raise ValueError("qacc must be provided")

        if self.model is None or self.data is None:
            return np.array([])

        qacc_arr = self._require_vector("qacc", qacc, self.model.nv)
        tau = pin.rnea(self.model, self.data, self.q, self.v, qacc_arr)
        return cast(np.ndarray, tau).copy()

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(
        lambda result: result is not None and result.shape == (3,),
        "Contact forces must be a (3,) array",
    )
    def compute_contact_forces(self) -> np.ndarray:
        """Compute total contact forces (ground reaction force, GRF).

        Pinocchio's standard ABA dynamics do not compute contact forces
        without a constraint solver (e.g., RigidContactModel + ProximalContactSolver).
        This implementation returns a zero-force fallback to allow callers
        to degrade gracefully to static gravity approximations.

        For accurate contact-aware dynamics, use Drake, MuJoCo, or a
        constraint-enabled Pinocchio configuration.

        Returns:
            Zero force vector [N] (3,) as fallback for unsupported contact queries.
        """
        if self.model is None or self.data is None:
            return np.array([0.0, 0.0, 0.0])

        if not self._contact_samples:
            # No contact model: callers check norm and fall back to gravity
            return np.array([0.0, 0.0, 0.0])
        total = np.zeros(3)
        for sample in self._contact_samples.values():
            total += np.asarray(sample.normal_force_n) + np.asarray(
                sample.friction_force_n
            )
        return total

    def set_contact_samples(self, samples: Mapping[str, ContactSample]) -> None:
        """Attach world-frame contact records from an external contact model.

        Args:
            samples: Mapping of body (frame) name to its ``ContactSample``;
                replaces any previous set.

        Raises:
            TypeError: If ``samples`` is not a mapping of ``ContactSample``.
        """
        if not isinstance(samples, Mapping):
            raise TypeError("samples must be a mapping of body name to ContactSample")
        items = dict(samples)
        if not all(isinstance(s, ContactSample) for s in items.values()):
            raise TypeError("samples must contain ContactSample items")
        self._contact_samples = items

    def get_applied_torques(self) -> np.ndarray:
        """Return a read-only copy of the last applied generalized torque."""
        tau = self.tau.copy()
        tau.flags.writeable = False
        return tau

    def get_force_torque_frame(self) -> ForceTorqueFrame | None:
        """Return the current world-frame force/torque overlay frame.

        Uses the current ``q``, ``v`` and applied ``tau``; the acceleration is
        recomputed with ABA at that state because ``self.a`` goes stale after
        ``set_state``/``set_control``. External contact forces are not part of
        that acceleration.
        Returns None when no model is loaded.
        """
        if self.model is None or self.data is None:
            return None
        if self._force_torque_source is None or (
            self._force_torque_source.model is not self.model
        ):
            from .pinocchio_force_torque import PinocchioForceTorqueSource

            self._force_torque_source = PinocchioForceTorqueSource(self.model)
        source = self._force_torque_source
        return source.sample(
            self.q,
            self.v,
            source.acceleration(self.q, self.v, self.tau),
            self.tau,
            self._contact_samples,
            time_s=self.time,
        )

    def get_segment_axial_loads(self) -> AxialLoadFrame | None:
        """Return tension-positive proximal axial loads per joint segment."""
        frame = self.get_force_torque_frame()
        return None if frame is None else frame.axial_loads

    def get_body_names(self) -> list[str]:
        """Get names of all frames/bodies in the Pinocchio model."""
        if self.model is None:
            return []
        return [f.name for f in getattr(self.model, "frames", [])]

    @precondition(
        lambda self, body_name: self.is_initialized,
        "Engine must be initialized",
    )
    @postcondition(
        lambda res: res is None or all(check_finite(v) for v in res.values()),
        "Jacobian matrices must contain finite values",
    )
    def compute_jacobian(self, body_name: str) -> dict[str, np.ndarray] | None:
        """Compute spatial Jacobian for a specific body."""
        if not (body_name is not None):
            raise ValueError("body_name must be provided")
        if self.model is None or self.data is None:
            return None

        if not self.model.existFrame(body_name):
            valid_frames = self.get_body_names()
            logger.warning(f"Body/Frame '{body_name}' not found in Pinocchio model.")
            raise KeyError(
                f"Body/Frame '{body_name}' not found in Pinocchio model. "
                f"Valid frames: {valid_frames}"
            )

        frame_id = self.model.getFrameId(body_name)

        J = pin.getFrameJacobian(
            self.model,
            self.data,
            frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )

        # J is (6, nv): Linear, Angular ordering
        jac_linear = J[:3, :]
        jac_angular = J[3:, :]

        # Standardize on [Angular; Linear] for "spatial" key
        J_aligned = np.vstack([jac_angular, jac_linear])

        return {
            "linear": cast(np.ndarray, jac_linear),
            "angular": cast(np.ndarray, jac_angular),
            "spatial": cast(np.ndarray, J_aligned),
        }

    # -------- Section F: Drift-Control Decomposition --------

    def _joint_damping_torque(self, v: np.ndarray) -> np.ndarray:
        """Viscous joint torque ``-D v`` from URDF ``<dynamics damping>``.

        Pinocchio parses the coefficients into ``model.damping`` but ``aba``
        does not apply them, so the passive (zero-input) paths pass this as the
        ABA input. ADR-0062 places it in ZTCF only, as the D3 damping
        sub-component; it vanishes at ``v = 0``.
        """
        return cast(np.ndarray, -np.asarray(self.model.damping) * v)

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Drift acceleration must contain finite values")
    def compute_drift_acceleration(self) -> np.ndarray:
        """Compute passive (drift) acceleration with zero control.

        Uses Pinocchio's ABA with zero control and the joint damping
        torque ``-D v`` as its only input.

        Returns:
            q_ddot_drift: Drift acceleration vector (nv,)
        """
        if self.model is None or self.data is None:
            return np.array([])

        tau_passive = self._joint_damping_torque(self.v)
        a_drift = pin.aba(self.model, self.data, self.q, self.v, tau_passive)

        return cast(np.ndarray, a_drift)

    @precondition(
        lambda self, tau: self.is_initialized,
        "Engine must be initialized",
    )
    @postcondition(check_finite, "Control acceleration must contain finite values")
    def compute_control_acceleration(self, tau: np.ndarray) -> np.ndarray:
        """Compute control-attributed acceleration: M(q)^-1 * tau.

        Args:
            tau: Applied generalized forces (nv,)

        Returns:
            q_ddot_control: Control acceleration vector (nv,)
        """
        if not (tau is not None):
            raise ValueError("tau must be provided")
        if self.model is None or self.data is None:
            return np.array([])

        q_arr = self._require_vector("q", self.q, self.model.nq)
        v_arr = self._require_vector("v", self.v, self.model.nv)

        tau_passive = self._joint_damping_torque(v_arr)
        a_drift = pin.aba(self.model, self.data, q_arr, v_arr, tau_passive)
        a_full = pin.aba(self.model, self.data, q_arr, v_arr, tau + tau_passive)

        return cast(np.ndarray, a_full - a_drift)

    @precondition(lambda self, q: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Gravity-only acceleration must contain finite values")
    def compute_gravity_only_acceleration(self, q: np.ndarray) -> np.ndarray:
        """Legacy gravity-only diagnostic at ``v = u = 0`` (not SPEC §4 ZVCF)."""
        if not (q is not None):
            raise ValueError("q must be provided")
        if self.model is None or self.data is None:
            return np.array([])
        q_arr = self._require_vector("q", q, self.model.nq)
        v_zero = np.zeros(self.model.nv)
        tau = np.zeros(self.model.nv)
        try:
            return cast(
                np.ndarray,
                pin.aba(self.model, self.data, q_arr, v_zero, tau).copy(),
            )
        finally:
            pin.forwardKinematics(self.model, self.data, self.q, self.v)

    @precondition(
        lambda self, q, tau: self.is_initialized, "Engine must be initialized"
    )
    @postcondition(check_finite, "Control acceleration must contain finite values")
    def compute_control_acceleration_at_state(
        self, q: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """SPEC §4 ZVCF control term at fixed ``q`` with zero velocity (#14943)."""
        if not (q is not None and tau is not None):
            raise ValueError("q and tau must be provided")
        if self.model is None or self.data is None:
            return np.array([])
        q_arr = self._require_vector("q", q, self.model.nq)
        tau_arr = self._require_vector("tau", tau, self.model.nv)
        q_save, v_save = self.q.copy(), self.v.copy()
        try:
            self.q = q_arr
            self.v = np.zeros(self.model.nv)
            return self.compute_control_acceleration(tau_arr)
        finally:
            self.q, self.v = q_save, v_save
            pin.forwardKinematics(self.model, self.data, self.q, self.v)

    @precondition(lambda self, q: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "ZVCF baseline must contain finite values")
    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        """Return the deprecated rest diagnostic."""
        if q is None:
            raise ValueError("q must be provided")
        return zc.legacy(self.compute_zvbl, q)

    supports_closed_chain = True
    verified_force_elements = True

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        """Return zero-speed acceleration with controls off."""
        return self.compute_gravity_only_acceleration(q)

    def counterfactual_capability(self) -> AdapterCapability:
        """Report the certified ADR-0062 operator for this model."""
        return (
            AdapterCapability.DIRECT_OPERATOR
            if self.is_initialized
            else AdapterCapability.UNSUPPORTED
        )

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Return fixed-state acceleration attributable to the input."""
        from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
            constraint_operators,
        )

        zc.require_supported(self.counterfactual_capability())
        m = self.model
        # Pinocchio applies tau directly in joint space (B = I_nv); a model
        # that exposes a separate actuator dimension cannot certify that.
        nu = int(getattr(m, "nu", m.nv))
        if nu != m.nv:
            raise zc.ZvcfUnsupportedError(
                f"non-square actuation matrix: nu={nu}, nv={m.nv}"
            )
        q, v, tau = zc.inputs(q, v, tau, m.nq, m.nv, nu)
        d = m.createData()
        mass_upper = np.asarray(pin.crba(m, d, q))
        # CRBA fills only the upper triangle; symmetrise for downstream callers.
        mass = zc.checked_mass(np.triu(mass_upper) + np.triu(mass_upper, 1).T)
        if not self.constraint_models:
            return np.linalg.solve(mass, tau)
        pin.computeJointJacobians(m, d, q)
        constraints = self.constraint_models
        j = pin.getConstraintsJacobian(
            m, d, constraints, [c.createData() for c in constraints]
        )
        if np.linalg.matrix_rank(j) != j.shape[0]:
            raise zc.ZvcfUnsupportedError("rank deficient closure")
        h, _ = constraint_operators(mass, j)
        return h @ tau

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Affine drift must contain finite values")
    def compute_affine_drift(self) -> np.ndarray:
        """Compute the 'Drift' vector f(q, qdot).

        Legacy method - use compute_drift_acceleration() for Section F compliance.

        Returns acceleration when tau = 0 (and no active control).
        """
        return self.compute_drift_acceleration()

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def get_sensors(self) -> dict[str, float | np.ndarray]:
        """Get all sensor readings.

        Currently Pinocchio standard data doesn't map directly to sensor definitions.
        Returns empty dict for parity with unconfigured MuJoCo models.
        """
        return {}

    # -------- PhysicsEngine protocol implementations (CRBA-based) --------

    @postcondition(check_finite, "Mass matrix must contain finite values")
    def compute_mass_matrix(self) -> np.ndarray:
        """Compute the joint-space mass matrix M(q) via CRBA.

        Returns an empty array when no model has been loaded so callers can
        degrade gracefully.
        """
        if self.model is None or self.data is None:
            return np.array([])
        M = pin.crba(self.model, self.data, self.q)
        # CRBA fills only the upper triangle; symmetrise for downstream callers.
        M_arr = np.asarray(M)
        M_full = np.triu(M_arr) + np.triu(M_arr, 1).T
        return cast(np.ndarray, M_full)

    @postcondition(check_finite, "Bias forces must contain finite values")
    def compute_bias_forces(self) -> np.ndarray:
        """Compute bias forces C(q,v)v + g(q) via RNEA with zero acceleration."""
        if self.model is None or self.data is None:
            return np.array([])
        zero_acc = np.zeros(self.model.nv)
        nle = pin.rnea(self.model, self.data, self.q, self.v, zero_acc)
        return cast(np.ndarray, np.asarray(nle).copy())

    @postcondition(check_finite, "Gravity forces must contain finite values")
    def compute_gravity_forces(self) -> np.ndarray:
        """Compute generalised gravity forces g(q) via RNEA at v=a=0."""
        if self.model is None or self.data is None:
            return np.array([])
        zero_v = np.zeros(self.model.nv)
        zero_a = np.zeros(self.model.nv)
        g = pin.rnea(self.model, self.data, self.q, zero_v, zero_a)
        return cast(np.ndarray, np.asarray(g).copy())

    def compute_ztcf(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Zero-Torque Counterfactual: passive acceleration at (q, v).

        Includes the joint damping torque ``-D v`` (ADR-0062 D3). Restores the engine's stored (q, v) before returning so the engine
        state is untouched.
        """
        if not (q is not None):
            raise ValueError("q must be provided")
        if not (v is not None):
            raise ValueError("v must be provided")
        if self.model is None or self.data is None:
            return np.array([])
        q_arr = self._require_vector("q", q, self.model.nq)
        v_arr = self._require_vector("v", v, self.model.nv)
        tau_passive = self._joint_damping_torque(v_arr)
        a_ztcf = pin.aba(self.model, self.data, q_arr, v_arr, tau_passive)
        return cast(np.ndarray, np.asarray(a_ztcf).copy())

    def compute_coupled_ledger(
        self,
        q: np.ndarray,
        v: np.ndarray,
        tau: np.ndarray,
        *,
        shaft_springs: Any = None,
        contact_convention: Any = None,
        hand_wrench_frame: Any = None,
        wrench_convention: Any = None,
        time_s: float = 0.0,
    ) -> Any:
        """Compute canonical 7-term coupled acceleration & power ledger (#15824).

        Separates gravity, Coriolis, shaft elastic restoring + preload, joint/shaft
        viscous damping, and constraints without double-counting into ``zvcf/2``.
        """
        from src.shared.python.analysis.dynamics_query import (
            CoupledLedgerRequest,
        )
        from src.shared.python.analysis.dynamics_query import (
            compute_coupled_ledger as _compute_coupled_ledger,
        )
        from src.shared.python.analysis.ledger_types import (
            ContactConvention,
            HandWrenchFrame,
            WrenchConvention,
        )

        if self.model is None or self.data is None:
            raise ValueError("Pinocchio model must be initialized")
        q_arr = self._require_vector("q", q, self.model.nq)
        v_arr = self._require_vector("v", v, self.model.nv)
        tau_arr = self._require_vector("tau", tau, self.model.nv)

        d_local = self.model.createData()
        nv = self.model.nv
        mass_upper = np.asarray(pin.crba(self.model, d_local, q_arr), dtype=np.float64)
        mass = np.triu(mass_upper) + np.triu(mass_upper, 1).T

        zero_v = np.zeros(nv, dtype=np.float64)
        zero_a = np.zeros(nv, dtype=np.float64)
        g_vec = np.asarray(
            pin.rnea(self.model, d_local, q_arr, zero_v, zero_a), dtype=np.float64
        ).copy()
        nle = np.asarray(
            pin.rnea(self.model, d_local, q_arr, v_arr, zero_a), dtype=np.float64
        ).copy()
        c_vec = nle - g_vec

        tau_elastic, tau_damp = self._pinocchio_shaft_loads(
            q_arr, v_arr, shaft_springs, nv
        )

        j_mat: np.ndarray | None = None
        if self.constraint_models:
            pin.computeJointJacobians(self.model, d_local, q_arr)
            j_mat = np.asarray(
                pin.getConstraintsJacobian(
                    self.model,
                    d_local,
                    self.constraint_models,
                    [c.createData() for c in self.constraint_models],
                ),
                dtype=np.float64,
            )

        return _compute_coupled_ledger(
            CoupledLedgerRequest(
                q=q_arr,
                qdot=v_arr,
                u=tau_arr,
                M=mass,
                B=np.eye(nv, dtype=np.float64),
                c_vec=c_vec,
                g_vec=g_vec,
                Kx=-tau_elastic,
                Dx_dot=-tau_damp,
                J=j_mat,
                contact_convention=(
                    contact_convention
                    if contact_convention is not None
                    else ContactConvention.FROZEN_REACTION
                ),
                hand_wrench_frame=(
                    hand_wrench_frame
                    if hand_wrench_frame is not None
                    else HandWrenchFrame.WORLD_Z_UP
                ),
                wrench_convention=(
                    wrench_convention
                    if wrench_convention is not None
                    else WrenchConvention.FORCE_ON_CLUB_BY_HANDS
                ),
                time_s=time_s,
            )
        )

    def _pinocchio_shaft_loads(
        self,
        q_arr: np.ndarray,
        v_arr: np.ndarray,
        shaft_springs: Any,
        nv: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return shaft elastic torque and total joint-plus-shaft damping torque."""
        tau_damp_joint = np.asarray(
            self._joint_damping_torque(v_arr), dtype=np.float64
        ).copy()
        tau_elastic = np.zeros(nv, dtype=np.float64)
        tau_damp_shaft = np.zeros(nv, dtype=np.float64)
        if shaft_springs:
            v_idx = shaft_springs.v_index
            q_idx = shaft_springs.q_index
            tau_elastic[v_idx] = -shaft_springs.stiffness * (
                q_arr[q_idx] - shaft_springs.rest
            )
            tau_damp_shaft[v_idx] = -shaft_springs.damping * v_arr[v_idx]
            # Avoid double-counting damping on coordinates owned by ShaftSprings
            tau_damp_joint[v_idx] = 0.0
        return tau_elastic, tau_damp_joint + tau_damp_shaft
