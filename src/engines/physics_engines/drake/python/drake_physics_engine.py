# ARCHITECTURE_DEBT:
# This module historically exceeds standard length metrics and accumulates excessive domain responsibility.  # noqa: E501
# It requires domain-aware structural extraction to isolate its internal classes appropriately.  # noqa: E501

"""Drake Physics Engine wrapper implementation.

Wraps pydrake.multibody to provide a compliant PhysicsEngine interface.

Refactored to use shared engine availability module (DRY principle).

Design by Contract:
    Preconditions:
        - step/forward/reset: Engine must be finalized
        - compute_* methods: Engine must be finalized

    Postconditions:
        - compute_* methods: Results must be finite arrays
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np

from src.shared.python.core.contracts import (
    StateError,
    check_finite,
    invariant,
    postcondition,
    precondition,
)
from src.shared.python.engine_core import zvcf_adapter as zc
from src.shared.python.engine_core.engine_availability import DRAKE_AVAILABLE
from src.shared.python.force_overlay import WrenchKind
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.simulation_backends.zvcf_v2 import AdapterCapability

# Pydrake imports - only import if available
if DRAKE_AVAILABLE:
    import pydrake.math  # noqa: F401
    import pydrake.multibody.parsing as mbparsing  # noqa: F401
    import pydrake.multibody.plant as mbp  # noqa: F401
    import pydrake.systems.analysis as analysis
    import pydrake.systems.framework as framework
    from pydrake.all import (
        AddMultibodyPlantSceneGraph,
        DiagramBuilder,
        JacobianWrtVariable,
        LoadModelDirectives,  # noqa: F401
        MultibodyPlant,
        Parser,
        ProcessModelDirectives,  # noqa: F401
        RigidTransform,  # noqa: F401
        RotationMatrix,  # noqa: F401
    )
    from pydrake.multibody.tree import JointActuatorIndex

    try:
        from pydrake.multibody.tree import JointIndex
    except ImportError:
        JointIndex = getattr(pydrake.multibody.tree, "JointIndex", lambda i: i)  # type: ignore[misc,assignment]
else:
    DiagramBuilder: Any = None  # type: ignore[no-redef]
    MultibodyPlant: Any = None  # type: ignore[no-redef]
    JointActuatorIndex: Any = None  # type: ignore[no-redef]
    JointIndex: Any = None  # type: ignore[no-redef]
    AddMultibodyPlantSceneGraph: Any = None  # type: ignore[no-redef]

from src.engines.physics_engines.drake.python.drake_forces import (
    gravity_external_forces,
    passive_external_forces,
)
from src.shared.python.core import constants
from src.shared.python.engine_core.base_physics_engine import BasePhysicsEngine
from src.shared.python.engine_core.capabilities import (
    CapabilityLevel,
    EngineCapabilities,
)

logger = get_logger(__name__)

DEFAULT_TIME_STEP = float(constants.DEFAULT_TIME_STEP)


@invariant(
    lambda self: not self._is_finalized or self.plant_context is not None,
    "Finalized engine must have a valid plant context",
)
class DrakePhysicsEngine(BasePhysicsEngine):
    """Encapsulates Drake MultibodyPlant and simulation control.

    Implements the shared PhysicsEngine protocol via BasePhysicsEngine,
    gaining checkpoint save/restore (Checkpointable contract), path validation,
    and model name tracking from the base class.
    """

    def __init__(self, time_step: float = DEFAULT_TIME_STEP) -> None:
        """Initialize the Drake physics engine.

        Args:
            time_step: Simulation time step in seconds.
        """
        super().__init__()
        if time_step is None:
            raise ValueError("time_step must be provided")
        self.builder = DiagramBuilder()
        self.plant: MultibodyPlant
        self.scene_graph: Any
        # AddMultibodyPlantSceneGraph returns (plant, scene_graph)
        result = AddMultibodyPlantSceneGraph(self.builder, time_step)
        self.plant = result[0]
        self.scene_graph = result[1]

        self.diagram: framework.Diagram | None = None
        self.context: framework.Context | None = None
        self.plant_context: framework.Context | None = None

        self.model_name_str: str = ""
        self._is_finalized = False
        self.simulator: analysis.Simulator | None = None
        self._force_torque_source: Any = None
        self._force_torque_diagram: Any = None

    @property
    def engine_type(self) -> str:
        """Get engine type identifier (Checkpointable contract)."""
        return "drake"

    @property
    def is_initialized(self) -> bool:
        """Check if the engine has been finalized and is ready for simulation."""
        return self._is_finalized and self.plant_context is not None

    @property
    def model_name(self) -> str:
        """Return the name of the currently loaded model."""
        return self.model_name_str

    def _ensure_finalized(self) -> None:
        """Finalize the plant and build diagram if not already done."""
        if not self._is_finalized:
            self.plant.Finalize()
            self.diagram = self.builder.Build()
            self.context = self.diagram.CreateDefaultContext()
            self.plant_context = self.plant.GetMyContextFromRoot(self.context)
            # Create persistent simulator to avoid overhead
            self.simulator = analysis.Simulator(self.diagram, self.context)
            self.simulator.Initialize()
            self._is_finalized = True

    def _load_from_path_impl(self, path: str) -> None:
        """Engine-specific path loading (called by BasePhysicsEngine)."""
        parser = Parser(self.plant)
        model_name = path.split("/")[-1].split(".")[0]
        self.model_name_str = model_name
        parser.AddModels(Path(path))
        self._ensure_finalized()

    def _load_from_string_impl(self, content: str, extension: str | None) -> None:
        """Engine-specific string loading (called by BasePhysicsEngine)."""
        parser = Parser(self.plant)
        ext = extension if extension else "urdf"
        parser.AddModelsFromString(content, ext)
        self.model_name_str = "StringLoadedModel"
        self._ensure_finalized()

    def load_from_path(self, path: str) -> None:
        """Load model from file path (URDF, SDF, MJCF if supported)."""
        # Drake Parser supports SDF, URDF, MJCF (experimental)
        if path is None:
            raise ValueError("path must be provided")
        try:
            self._load_from_path_impl(path)
            self._is_initialized = True
        except (RuntimeError, TypeError, ValueError) as e:
            logger.error("Failed to load Drake model from path %s: %s", path, e)
            raise

    def load_from_string(self, content: str, extension: str | None = None) -> None:
        """Load model from string content."""
        if content is None:
            raise ValueError("content must be provided")
        try:
            self._load_from_string_impl(content, extension)
            self._is_initialized = True
        except (RuntimeError, TypeError, ValueError) as e:
            logger.error("Failed to load Drake model from string: %s", e)
            raise

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def reset(self) -> None:
        """Reset the simulation to its initial (post-load default) state.

        Raises:
            StateError: If the simulator/contexts have not been created.
        """
        if not (self.context and self.plant_context and self.simulator):
            raise StateError("Cannot reset Drake engine: simulator not initialized")

        self.context.SetTime(0.0)
        # ``SetDefaultState(context, state)`` is the real pydrake API; the
        # ``SetDefaultPositions`` overloads take positions, never a context.
        self.plant.SetDefaultState(
            self.plant_context, self.plant_context.get_mutable_state()
        )
        # Re-initialize the simulator with the reset state
        self.simulator.Initialize()
        logger.debug("Drake engine reset to initial state")

    @precondition(
        lambda self, dt=None: self.is_initialized, "Engine must be initialized"
    )  # noqa: E501
    def step(self, dt: float | None = None) -> None:
        """Advance the simulation by one time step."""
        self._ensure_finalized()

        if not self.simulator or not self.context:
            raise StateError("Cannot step Drake engine: simulator not initialized")

        current_time = self.context.get_time()
        step_size = dt if dt is not None else self.plant.time_step()
        self.simulator.AdvanceTo(current_time + step_size)

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def forward(self) -> None:
        """Compute forward kinematics/dynamics without advancing time."""
        if not self.plant_context:
            logger.warning(
                "Cannot compute forward dynamics: plant context not initialized"
            )  # noqa: E501
            return

        # Drake uses lazy evaluation, but we can force computation by accessing
        # derived quantities. This ensures all kinematic and dynamic quantities
        # are up-to-date
        try:
            # Force computation of mass matrix (triggers forward dynamics computation)
            _ = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)

            # Force computation of bias forces (ensures kinematics are updated)
            nv = self.plant.num_velocities()
            if nv > 0:
                vdot_zero = np.zeros(nv)
                _ = self.plant.CalcInverseDynamics(
                    self.plant_context,
                    vdot_zero,
                    self._gravity_external_forces(),
                )

            logger.debug("Drake forward dynamics computation completed")
        except (ValueError, TypeError, RuntimeError) as e:
            logger.error("Failed to compute forward dynamics: %s", e)
            raise

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current state (positions, velocities)."""
        if not self.plant_context:
            logger.debug("get_state called on uninitialized engine")
            return np.array([]), np.array([])

        q = self.plant.GetPositions(self.plant_context)
        v = self.plant.GetVelocities(self.plant_context)
        return q, v

    def get_link_transforms(self) -> dict[str, np.ndarray]:
        """Return every non-world body pose without advancing Drake."""
        if not self.plant_context:
            raise RuntimeError("Engine must be initialized")
        result: dict[str, np.ndarray] = {}
        indices = self.plant.GetBodyIndices(self.plant.world_model_instance())
        for index in indices:
            body = self.plant.get_body(index)
            pose = self.plant.EvalBodyPoseInWorld(self.plant_context, body)
            transform = np.eye(4)
            transform[:3, :3] = pose.rotation().matrix()
            transform[:3, 3] = pose.translation()
            result[body.name()] = transform
        return result

    def set_state(self, q: np.ndarray, v: np.ndarray) -> None:
        """Set the current state."""
        if q is None:
            raise ValueError("q must be provided")
        if not self.plant_context:
            logger.warning("set_state called on uninitialized engine")
            return

        self.plant.SetPositions(self.plant_context, q)
        self.plant.SetVelocities(self.plant_context, v)

    def set_control(self, u: np.ndarray) -> None:
        """Apply control inputs (torques/forces)."""
        if u is None:
            raise ValueError("u must be provided")
        if not self.plant_context:
            logger.warning("set_control called on uninitialized engine")
            return

        self.plant.get_actuation_input_port().FixValue(self.plant_context, u)

    def get_capabilities(self) -> EngineCapabilities:
        """Report Drake's verified canonical-core capability surface."""
        return EngineCapabilities(
            engine_name="Drake",
            mass_matrix=CapabilityLevel.FULL,
            jacobian=CapabilityLevel.FULL,
            contact_forces=CapabilityLevel.FULL,
            force_visualization=CapabilityLevel.FULL,
            inverse_dynamics=CapabilityLevel.FULL,
            drift_acceleration=CapabilityLevel.FULL,
            parameter_gradients=CapabilityLevel.PARTIAL,
            state_control_gradients=CapabilityLevel.FULL,
            forward_sim=CapabilityLevel.FULL,
            contact_step=CapabilityLevel.FULL,
            trajectory_opt=CapabilityLevel.FULL,
            extra={
                "gradient_scalar": "AutoDiffXd",
                "contact_model": "hydroelastic_or_point_contact",
                "model_exports": ("urdf", "sdf"),
            },
        )

    def get_time(self) -> float:
        """Get the current simulation time."""
        if self.context:
            return cast(float, self.context.get_time())
        return 0.0

    def get_joint_names(self) -> list[str]:
        """Get list of joint names matching generalized velocity dimensions (nv).

        Returns:
            List of unique, non-empty joint names of length nv in model order.
            Empty list if no model is loaded.
        """
        if not self.plant:
            return []

        # Drake forbids dimension queries (num_velocities, ...) before
        # Finalize(); a freshly constructed engine holds an unfinalized plant.
        is_finalized = getattr(self.plant, "is_finalized", None)
        if callable(is_finalized) and not is_finalized():
            return []

        nv = int(self.plant.num_velocities())
        if nv == 0:
            return []

        names: list[str] = [""] * nv
        num_joints = 0
        if hasattr(self.plant, "num_joints"):
            try:
                val = self.plant.num_joints()
                if isinstance(val, (int, np.integer)):
                    num_joints = int(val)
            except (RuntimeError, ValueError, AttributeError, TypeError) as e:
                logger.debug("Failed querying Drake num_joints: %s", e)
                num_joints = 0

        joint_index_fn = JointIndex if JointIndex is not None else lambda i: i

        for i in range(num_joints):
            try:
                joint = self.plant.get_joint(joint_index_fn(i))
                num_v_raw = (
                    joint.num_velocities() if hasattr(joint, "num_velocities") else None
                )
                if not isinstance(num_v_raw, (int, np.integer)):
                    continue
                num_v = int(num_v_raw)
                if num_v == 0:
                    continue
                start_v_raw = (
                    joint.velocity_start() if hasattr(joint, "velocity_start") else None
                )
                if not isinstance(start_v_raw, (int, np.integer)):
                    continue
                start_v = int(start_v_raw)

                name_raw = joint.name() if hasattr(joint, "name") else ""
                raw_name = str(name_raw) if isinstance(name_raw, str) else ""
                j_name = raw_name if raw_name else f"joint_{i}"
                if num_v == 1:
                    if 0 <= start_v < nv:
                        names[start_v] = j_name
                else:
                    for d in range(num_v):
                        if 0 <= start_v + d < nv:
                            names[start_v + d] = f"{j_name}_{d}"
            except (
                RuntimeError,
                ValueError,
                AttributeError,
                TypeError,
                IndexError,
            ) as e:
                logger.debug("Failed querying Drake joint %d: %s", i, e)
                continue

        for k in range(nv):
            if not names[k]:
                names[k] = f"dof_{k}"

        return names

    def get_full_state(self) -> dict[str, Any]:
        """Get complete state in a single batched call (performance optimization).

        PERFORMANCE FIX: Returns all commonly-needed state in one call to avoid
        multiple separate engine queries.

        Returns:
            Dictionary with 'q', 'v', 't', and 'M' (mass matrix).
        """
        if not self.plant_context:
            return {"q": np.array([]), "v": np.array([]), "t": 0.0, "M": None}

        # Get state
        q = self.plant.GetPositions(self.plant_context)
        v = self.plant.GetVelocities(self.plant_context)
        t = float(self.context.get_time()) if self.context else 0.0

        # Compute mass matrix
        # Note: CalcMassMatrixViaInverseDynamics is efficient in Drake
        M = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)

        return {"q": q, "v": v, "t": t, "M": M}

    # -------- Dynamics Interface --------

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Mass matrix must contain finite values")
    def compute_mass_matrix(self) -> np.ndarray:
        """Compute the dense inertia matrix M(q)."""
        if not self.plant_context:
            return np.array([])

        M = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)
        return cast(np.ndarray, M)

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Bias forces must contain finite values")
    def compute_bias_forces(self) -> np.ndarray:
        """Compute bias forces C(q,v) + g(q)."""
        if not self.plant_context:
            return np.array([])

        # C + g = InverseDynamics(q, v, 0)
        # Using CalcInverseDynamics(context, known_vdot, external_forces)
        # with known_vdot = 0.

        nv = self.plant.num_velocities()
        vdot_zero = np.zeros(nv)
        forces = self.plant.CalcInverseDynamics(
            self.plant_context,
            vdot_zero,
            self._gravity_external_forces(),
        )
        return cast(np.ndarray, forces)

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Gravity forces must contain finite values")
    def compute_gravity_forces(self) -> np.ndarray:
        """Compute gravity forces g(q) with ``bias = C(q,v) + g(q)``.

        Drake's ``CalcGravityGeneralizedForces`` returns the generalized force
        *applied by* gravity (right-hand side of ``M a + C = tau_g + tau``),
        i.e. ``-g(q)``; it is negated here so the sign matches MuJoCo and
        Pinocchio.
        """
        if not self.plant_context:
            return np.array([])

        return -cast(
            np.ndarray, self.plant.CalcGravityGeneralizedForces(self.plant_context)
        )

    @precondition(lambda self, qacc: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Inverse dynamics must contain finite values")
    def compute_inverse_dynamics(self, qacc: np.ndarray) -> np.ndarray:
        """Compute inverse dynamics tau = ID(q, v, a)."""
        if qacc is None:
            raise ValueError("qacc must be provided")
        if not self.plant_context:
            return np.array([])

        forces = self.plant.CalcInverseDynamics(
            self.plant_context,
            qacc,
            self._gravity_external_forces(),
        )
        return cast(np.ndarray, forces)

    def _gravity_external_forces(self) -> Any:
        """Return ``MultibodyForces`` carrying gravity at the current state.

        See :func:`drake_forces.gravity_external_forces`.
        """
        return gravity_external_forces(self.plant, self.plant_context)

    def _passive_external_forces(self) -> Any:
        """Return ``MultibodyForces`` with all passive force elements applied.

        Gravity plus joint damping and spring elements, i.e. the autonomous
        terms of the declared plant. See
        :func:`drake_forces.passive_external_forces`.
        """
        return passive_external_forces(self.plant, self.plant_context)

    def _get_force_torque_source(self) -> Any:
        """Return the cached ``DrakeForceTorqueSource`` for the current diagram."""
        if self._force_torque_source is None or self._force_torque_diagram is not (
            self.diagram
        ):
            from src.engines.physics_engines.drake.python.drake_force_torque import (
                DrakeForceTorqueSource,
            )

            self._force_torque_source = DrakeForceTorqueSource(self.plant, self.diagram)
            self._force_torque_diagram = self.diagram
        return self._force_torque_source

    def get_force_torque_frame(self) -> Any:
        """Return the current ``ForceTorqueFrame`` (ForceTorqueProvider).

        Returns None until the engine is finalized. Wrenches come from Drake's
        reaction, net-actuation and contact-results ports; unavailable channels
        are omitted, never zero-filled.
        """
        if not self.is_initialized:
            return None
        return self._get_force_torque_source().sample(self.plant_context)

    def get_segment_axial_loads(self) -> Any:
        """Return tension-positive segment axial loads (AxialLoadProvider)."""
        frame = self.get_force_torque_frame()
        return None if frame is None else frame.axial_loads

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def compute_contact_forces(self) -> np.ndarray:
        """Compute total contact force on the multibody system (GRF).

        Sums the point-pair AND hydroelastic contact wrenches that Drake's
        ContactResults reports on every non-world body, so the result is the
        ground reaction (a body resting on the ground gives +m*g along z).

        Returns:
            f: (3,) total contact force [N] in world coordinates. Zeros if no
                contacts exist or contact results cannot be queried.
        """
        if not self.plant_context or not self.diagram or not self.context:
            return np.zeros(3)
        try:
            frame = self.get_force_torque_frame()
        except (AttributeError, RuntimeError, TypeError) as e:
            logger.warning("Could not query ContactResults: %s", e)
            return np.zeros(3)
        total = np.zeros(3)
        if frame is not None:
            for wrench in frame.by_kind(WrenchKind.CONTACT):
                total += np.asarray(wrench.force_n)
        return total

    def get_body_names(self) -> list[str]:
        """Get names of all bodies in the Drake MultibodyPlant."""
        if not hasattr(self, "plant") or self.plant is None:
            return []
        if hasattr(self.plant, "num_bodies") and hasattr(self.plant, "get_body"):
            try:
                return [
                    self.plant.get_body(i).name()
                    for i in range(self.plant.num_bodies())
                ]
            except (RuntimeError, ValueError, IndexError):
                logger.debug("Could not enumerate Drake bodies", exc_info=True)
        return []

    def compute_jacobian(self, body_name: str) -> dict[str, np.ndarray] | None:
        """Compute spatial Jacobian for a specific body."""
        if body_name is None:
            raise ValueError("body_name must be provided")
        if not self.plant_context:
            return None

        if hasattr(self.plant, "HasBodyNamed") and not self.plant.HasBodyNamed(
            body_name
        ):
            valid_bodies = self.get_body_names()
            raise KeyError(
                f"Body '{body_name}' not found in Drake model. Valid bodies: {valid_bodies}"
            )

        # Find body frame
        try:
            body = self.plant.GetBodyByName(body_name)
            frame = body.body_frame()
        except (RuntimeError, ValueError, OSError) as exc:
            valid_bodies = self.get_body_names()
            raise KeyError(
                f"Body '{body_name}' not found in Drake model. Valid bodies: {valid_bodies}"
            ) from exc

        # CalcJacobianSpatialVelocity
        # J_spatial (6 x nq)? Or (6 x nv). Drake supports nv.

        # Typically we want Jacobian w.r.t velocities (v).
        J = self.plant.CalcJacobianSpatialVelocity(
            self.plant_context,
            JacobianWrtVariable.kV,
            frame,
            np.zeros(3),  # Offset in B?
            self.plant.world_frame(),
            self.plant.world_frame(),  # Expressed in world?
        )
        J = cast(np.ndarray, J)

        # J is (6, nv). Top 3 angular, bottom 3 linear?
        # Drake SpatialVelocity is (w, v) -> Angular, Linear.

        jacr = J[:3, :]
        jacp = J[3:, :]

        return {
            "linear": jacp,
            "angular": jacr,
            "spatial": J,  # Standard: Angular (0-3), Linear (3-6)
        }

    # -------- Section F: Drift-Control Decomposition --------

    def compute_drift_acceleration(self) -> np.ndarray:
        """Compute passive (drift) acceleration with zero control inputs.

        Section F Implementation: Uses Drake's CalcInverseDynamics with zero
        applied forces and then solves for acceleration via M^-1 * (bias forces).

        Returns:
            q_ddot_drift: Drift acceleration vector (nv,) [rad/s² or m/s²]
        """
        if not self.plant_context:
            return np.array([])

        return self._passive_acceleration()

    def _passive_acceleration(self) -> np.ndarray:
        """Return ``-M(q)⁻¹ (C(q,v)v + g(q) + D v + k(q))`` at the plant context.

        With tau = 0, M*a + C + g + D v + k(q) = 0, so a = -M⁻¹ * bias, where the
        bias is inverse dynamics at zero acceleration under *every* passive force
        element: gravity, joint viscous damping and spring elements. Drake keeps
        damping and springs out of ``CalcInverseDynamics`` and out of
        ``CalcGravityGeneralizedForces``; they enter only through
        ``CalcForceElementsContribution`` (SPEC.md §4 — ZTCF retains the
        velocity-dependent and other autonomous terms of the declared plant).
        Contact and constraint forces are not included.
        """
        M = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)
        bias = self.plant.CalcInverseDynamics(
            self.plant_context,
            np.zeros(self.plant.num_velocities()),
            self._passive_external_forces(),
        )
        return cast(np.ndarray, -np.linalg.solve(M, bias))

    def compute_control_acceleration(self, tau: np.ndarray) -> np.ndarray:
        """Compute control-attributed acceleration from applied torques only.

        Section F Implementation: Computes M(q)^-1 * tau to isolate control component.

        Args:
            tau: Applied generalized forces (nv,) [N·m or N]

        Returns:
            q_ddot_control: Control acceleration vector (nv,) [rad/s² or m/s²]
        """
        if tau is None:
            raise ValueError("tau must be provided")
        if not self.plant_context:
            return np.array([])

        # Get mass matrix
        M = self.plant.CalcMassMatrixViaInverseDynamics(self.plant_context)

        # Control component: M^-1 * tau
        a_control = np.linalg.solve(M, tau)

        return cast(np.ndarray, a_control)

    def compute_ztcf(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Zero-Torque Counterfactual (ZTCF) - Guideline G1.

        Compute acceleration with applied torques set to zero, preserving state.
        This isolates drift (gravity + Coriolis) from control effects.

        **Purpose**: Answer "What would happen if all actuators turned off?"

        **Physics**: With τ=0, acceleration is purely passive:
            q̈_ZTCF = M(q)⁻¹ · (-C(q,v) - g(q))

        Args:
            q: Joint positions (n_q,) [rad or m]
            v: Joint velocities (n_v,) [rad/s or m/s]

        Returns:
            q̈_ZTCF: Acceleration under zero applied torque (n_v,) [rad/s² or m/s²]
        """
        if q is None:
            raise ValueError("q must be provided")
        if not self.plant_context:
            return np.array([])

        # Save current state
        saved_q = self.plant.GetPositions(self.plant_context)
        saved_v = self.plant.GetVelocities(self.plant_context)

        try:
            # Set to counterfactual state
            self.plant.SetPositions(self.plant_context, q)
            self.plant.SetVelocities(self.plant_context, v)

            # ZTCF: τ = 0, so M*a + bias = 0 → a = -M^-1 * bias
            return self._passive_acceleration()

        finally:
            # Restore original state
            self.plant.SetPositions(self.plant_context, saved_q)
            self.plant.SetVelocities(self.plant_context, saved_v)

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        """Return the deprecated rest diagnostic."""
        return zc.legacy(self.compute_zvbl, q)

    supports_closed_chain = False

    @property
    def verified_force_elements(self) -> bool:
        """Check that the loaded force laws permit control isolation."""
        from pydrake.multibody.tree import ForceElementIndex

        p = self.plant
        springs = {"RevoluteSpring", "PrismaticSpring", "LinearSpringDamper"}
        allowed = springs | {"UniformGravityFieldElement"}
        indices = map(ForceElementIndex, range(p.num_force_elements()))
        return all(type(p.get_force_element(i)).__name__ in allowed for i in indices)

    def counterfactual_capability(self) -> AdapterCapability:
        """Report the certified ADR-0062 operator for this model."""
        p = self.plant
        if (
            not self._is_finalized
            or p.time_step()
            or p.num_constraints()
            or p.num_loop_constraints()
            or p.num_collision_geometries()
            or not self.verified_force_elements
        ):
            return AdapterCapability.UNSUPPORTED
        return AdapterCapability.DIRECT_OPERATOR

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Return fixed-state acceleration attributable to the input."""
        if not self.verified_force_elements:
            raise zc.ZvcfUnverifiedForceElementError("unaudited Drake force element")
        zc.require_supported(self.counterfactual_capability())
        p = self.plant
        q, v, tau = zc.inputs(
            q, v, tau, p.num_positions(), p.num_velocities(), p.num_actuators()
        )
        ctx = p.CreateDefaultContext()
        p.SetPositions(ctx, q)
        mass = zc.checked_mass(p.CalcMassMatrixViaInverseDynamics(ctx))
        return np.linalg.solve(mass, p.MakeActuationMatrix() @ tau)

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        """Rest acceleration including static spring and gravity forces."""
        from pydrake.multibody.tree import MultibodyForces

        if q is None:
            raise ValueError("q must be provided")
        if not self.is_initialized:
            raise StateError(
                "compute_zvbl: plant is not initialized",
                current_state="uninitialized",
                required_state="initialized",
            )
        p = self.plant
        ctx = p.CreateDefaultContext()
        p.SetPositions(ctx, q)
        zero = np.zeros(p.num_velocities())
        p.SetVelocities(ctx, zero)
        forces = MultibodyForces(p)
        p.CalcForceElementsContribution(ctx, forces)
        residual = p.CalcInverseDynamics(ctx, zero, forces)
        return np.linalg.solve(p.CalcMassMatrixViaInverseDynamics(ctx), -residual)
