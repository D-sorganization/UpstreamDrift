# ARCHITECTURE_DEBT:
# This module historically exceeds standard length metrics and accumulates excessive domain responsibility.
# It requires domain-aware structural extraction to isolate its internal classes appropriately.

"""OpenSim Physics Engine implementation.

Refactored to use shared engine availability module (DRY principle).
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np
from src.shared.python.engine_core import zvcf_adapter as zc
from src.shared.python.simulation_backends.zvcf_v2 import AdapterCapability

from src.engines.tiers import warn_if_experimental
from src.shared.python.core.contracts import (
    StateError,
    check_finite,
    postcondition,
    precondition,
)
from src.shared.python.engine_core.engine_availability import OPENSIM_AVAILABLE
from src.shared.python.engine_core.base_physics_engine import BasePhysicsEngine
from src.shared.python.engine_core.capabilities import (
    CapabilityLevel,
    EngineCapabilities,
)
from src.shared.python.body_part_viz import AxialLoadFrame
from src.shared.python.force_overlay import ForceTorqueFrame, WrenchKind
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.engine_core.opensim_runtime import import_opensim

if TYPE_CHECKING:
    from .opensim_force_torque import OpenSimForceTorqueSource

# Configure logging
logger = get_logger(__name__)

# Import OpenSim if available
if OPENSIM_AVAILABLE:
    opensim = import_opensim()
else:
    opensim = None  # type: ignore[assignment]
    logger.warning(
        "OpenSim python package not found. OpenSimPhysicsEngine will not function fully."
    )


def _simtk_vector(values: np.ndarray) -> Any:
    """Return ``values`` as a ``SimTK::Vector``.

    OpenSim 4.x only binds Vector(), Vector(Vector), Vector(int, double) and
    Vector(list): there is no single-argument size constructor (#12983).
    """
    return opensim.Vector([float(x) for x in values])


def _numpy_vector(vector: Any, size: int) -> np.ndarray:
    """Return the first ``size`` entries of a ``SimTK::Vector`` as an array."""
    return np.array([vector.get(i) for i in range(size)])


class OpenSimPhysicsEngine(BasePhysicsEngine):
    """OpenSim Physics Engine Implementation.

    Inherits checkpoint save/restore (Checkpointable contract), path validation,
    and model name tracking from BasePhysicsEngine.
    """

    def __init__(self) -> None:
        super().__init__()
        warn_if_experimental("opensim", "OpenSim")
        self._model = None
        self._state = None
        self._manager = None
        # Controls written through set_control; None while the model's own
        # controllers drive the actuators.
        self._controls: np.ndarray | None = None
        self._model_path = ""
        self._time_step = 0.01
        self._force_torque_source: OpenSimForceTorqueSource | None = None
        self._kinematics: Any = None
        self._opencap_session: Any = None
        self._joint_names: list[str] | None = None

        if opensim is None:
            logger.error("OpenSim library is not installed.")

    @property
    def engine_type(self) -> str:
        """Get engine type identifier (Checkpointable contract)."""
        return "opensim"

    def get_capabilities(self) -> EngineCapabilities:
        """Report OpenSim's verified canonical-core capability surface (#7050).

        OpenSim exposes Simbody's analytic mass matrix
        (``SimbodyMatterSubsystem.calcM``), recursive Newton-Euler inverse
        dynamics (``InverseDynamicsSolver``), the analytic station Jacobian
        (``calcStationJacobian``, wired in #7051), muscle-driven forward
        dynamics, and a drift counterfactual. OpenSim's strength is muscle
        actuation, so ``muscles`` is ``FULL``. Mass matrix, inverse dynamics,
        bias and gravity match MuJoCo and Pinocchio to 1e-10 on OpenSim 4.6
        (``tests/integration/cross_engine/test_opensim_engine_dynamics_parity.py``,
        #12983). Drift is ``PARTIAL``: it removes controls but keeps the model's
        forces at the state's muscle activations. Joint-torque ZVCF and native
        contact-force reporting are not first-class engine methods, so they
        stay ``NONE``. Contact forces and force overlays come from the state-based
        provider (FTO-15, #11300) and are ``PARTIAL``: only sphere/half-space
        contacts, joint reactions and rotational coordinate-actuator torques
        are produced; other contact models and actuators are omitted.
        """
        return EngineCapabilities(
            engine_name="OpenSim",
            mass_matrix=CapabilityLevel.FULL,
            jacobian=CapabilityLevel.FULL,
            contact_forces=CapabilityLevel.PARTIAL,
            force_visualization=CapabilityLevel.PARTIAL,
            inverse_dynamics=CapabilityLevel.FULL,
            drift_acceleration=CapabilityLevel.PARTIAL,
            forward_sim=CapabilityLevel.FULL,
            muscles=CapabilityLevel.FULL,
            extra={
                "jacobian_method": "simbody_calcStationJacobian",
                "spatial_jacobian_order": "angular_linear",
                "control_mode": "muscle_or_torque",
            },
        )

    @property
    def model_name(self) -> str:
        """Return the OpenSim model name."""
        if self._model:
            return self._model.getName()
        return "OpenSim_NoModel"

    @property
    def is_initialized(self) -> bool:
        """Check if the engine has a loaded model."""
        return self._model is not None and self._state is not None

    def _load_from_path_impl(self, path: str) -> None:
        """Engine-specific path loading (called by BasePhysicsEngine)."""
        if opensim is None:
            raise ImportError("OpenSim library not installed")

        self._model = opensim.Model(path)
        self._model_path = path
        if self._model is None:
            raise ValueError("Failed to create OpenSim Model object")
        # Initialize the system and state
        self._state = self._model.initSystem()
        self._manager = opensim.Manager(self._model)
        logger.info("Loaded OpenSim model from %s", path)

    def _load_from_string_impl(self, content: str, extension: str | None) -> None:
        """Engine-specific string loading (called by BasePhysicsEngine)."""
        import tempfile

        suffix = f".{extension}" if extension else ".osim"
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, delete=False
            ) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            self._load_from_path_impl(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except (RuntimeError, ValueError, OSError) as cleanup_error:
                    logger.warning(
                        "Failed to remove temporary file %s: %s",
                        tmp_path,
                        cleanup_error,
                    )

    def load_from_path(self, path: str) -> None:
        """Load an OpenSim model from a file path."""
        if self.is_initialized:
            raise RuntimeError(
                "Engine already has a loaded model. Re-loading is not supported."
            )

        if opensim is None:
            raise ImportError("OpenSim library not installed")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        try:
            self._load_from_path_impl(path)
            self._is_initialized = True
        except ImportError as e:
            logger.error("Failed to load OpenSim model: %s", e)
            raise

    def load_from_string(self, content: str, extension: str | None = None) -> None:
        """Load model from XML string using a temporary file."""
        if opensim is None:
            raise ImportError("OpenSim library not installed")

        try:
            self._load_from_string_impl(content, extension)
            self._is_initialized = True
        except (PermissionError, OSError) as e:
            logger.error("Failed to load OpenSim model from string: %s", e)
            raise

    @property
    def kinematics(self) -> Any:
        """Get currently assigned kinematics trajectory."""
        return self._kinematics

    @kinematics.setter
    def kinematics(self, value: Any) -> None:
        """Set the kinematics trajectory."""
        self._kinematics = value

    @property
    def opencap_session(self) -> Any:
        """Get currently assigned OpenCap session."""
        return self._opencap_session

    @opencap_session.setter
    def opencap_session(self, value: Any) -> None:
        """Set the OpenCap session."""
        self._opencap_session = value

    def load_opencap_session(self, session: Any) -> None:
        """Load an OpenCap session: model file and kinematics trajectory."""
        if getattr(session, "model_file", None) is not None:
            self.load_from_path(str(session.model_file))
        self._kinematics = getattr(session, "kinematics", None)
        self._opencap_session = session

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def reset(self) -> None:
        """Reinitialize the model state and equilibrate muscles.

        Postconditions:
            The state holds the model defaults at time 0, set_control values are
            cleared and a fresh ``Manager`` integrates from it. OpenSim 4.x has
            no ``Manager.setSessionTime``; ``step`` seeds the new manager with
            ``Manager.initialize`` (#12983).
        """
        if self._model and self._state:
            self._state = self._model.initializeState()
            self._controls = None
            self._model.equilibrateMuscles(self._state)
            self._manager = opensim.Manager(self._model)

    @precondition(
        lambda self, dt=None: self.is_initialized, "Engine must be initialized"
    )
    def step(self, dt: float | None = None) -> None:
        """Integrate the simulation forward by one time step."""
        if not self._model or not self._state:
            return

        step_size = dt if dt is not None else self._time_step
        current_time = self._state.getTime()

        # Integrate to new time
        if hasattr(self._manager, "initialize"):
            # OpenSim 4.x Manager API: seed the manager with the current state.
            self._manager.initialize(self._state)
        else:
            self._manager.setInitialTime(current_time)
            self._manager.setFinalTime(current_time + step_size)

        # The manager owns the advanced state: keep a copy as the engine state.
        advanced = self._manager.integrate(current_time + step_size)
        self._state = opensim.State(advanced)

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    def forward(self) -> None:
        """Realize the model to the dynamics stage."""
        if self._model and self._state:
            self._model.realizeDynamics(self._state)

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return coordinate positions and speeds as numpy arrays."""
        if not self._model or not self._state:
            return np.array([]), np.array([])

        q = _numpy_vector(self._state.getQ(), self._model.getNumCoordinates())
        v = _numpy_vector(self._state.getU(), self._model.getNumSpeeds())
        return q, v

    def set_state(self, q: np.ndarray, v: np.ndarray) -> None:
        """Set coordinate positions and speeds on the model state.

        Preconditions:
            ``q`` has one entry per coordinate and ``v`` one per speed.
        Postconditions:
            The state holds ``q`` and ``v``, its time is unchanged and it is
            realized to the Velocity stage.

        Raises:
            ValueError: If ``q`` or ``v`` is missing or has the wrong length.
        """
        if q is None:
            raise ValueError("q must be provided")
        if v is None:
            raise ValueError("v must be provided")
        if not self._model or not self._state:
            return

        n_q = self._model.getNumCoordinates()
        if len(q) != n_q:
            raise ValueError(f"q must have {n_q} entries, got {len(q)}")
        n_u = self._model.getNumSpeeds()
        if len(v) != n_u:
            raise ValueError(f"v must have {n_u} entries, got {len(v)}")

        self._state.setQ(_simtk_vector(q))
        self._state.setU(_simtk_vector(v))
        # Changing q or u drops controls already realized on the state, so put
        # back the ones set_control wrote.
        self._apply_controls()
        self._model.realizeVelocity(self._state)

    def _apply_controls(self) -> None:
        """Write the retained set_control values onto the current state."""
        if self._controls is None or self._model is None or self._state is None:
            return
        # Model.setControls writes the controls, marks them valid (else the
        # next realization recomputes them from the controllers) and
        # invalidates already-realized Dynamics, which a bare
        # updControls + markControlsAsValid does not. It requires the state to
        # be realized at least to Position.
        self._model.realizePosition(self._state)
        self._model.setControls(self._state, _simtk_vector(self._controls))

    def _restore_controls(self, saved: np.ndarray | None) -> None:
        """Re-establish the controls captured before a counterfactual."""
        self._controls = saved
        if self._model is None or self._state is None:
            return
        if saved is None:
            self._model.markControlsAsInvalid(self._state)
        else:
            self._apply_controls()

    def set_control(self, u: np.ndarray) -> None:
        """Set the controls the model reads at the current state.

        Preconditions:
            ``u`` has one entry per model control.
        Postconditions:
            The controls are marked valid, so actuators realized from this
            state report ``u`` instead of the controller output (zeros when the
            model has no controller).

        The values are retained and re-applied by ``set_state`` (changing q or
        u otherwise drops them) until ``reset`` clears them.

        Limitation:
            ``step`` integrates
            through the Manager, which recomputes controls from the model's
            controllers, so a control set here does not persist across steps
            unless the model carries a controller that reproduces it.

        Raises:
            ValueError: If ``u`` is missing or has the wrong length.
        """
        if u is None:
            raise ValueError("u must be provided")
        if not self._model or not self._state:
            return

        n_controls = self._model.getNumControls()
        if len(u) != n_controls:
            raise ValueError(f"u must have {n_controls} entries, got {len(u)}")

        try:
            self._controls = np.array([float(x) for x in u])
            self._apply_controls()
        except (RuntimeError, ValueError, OSError) as e:
            logger.error(f"Failed to set OpenSim controls: {e}")

    def get_time(self) -> float:
        """Return the current simulation time in seconds."""
        if self._state:
            return self._state.getTime()
        return 0.0

    def get_joint_names(self) -> list[str]:
        """Return the coordinate names in state order: entry k names ``q[k]``.

        The CoordinateSet is in declaration order, which generally differs from
        the multibody-tree order of the state's Q, so each coordinate's Q index
        is found by writing it on a scratch state. Empty when no model is
        loaded.
        """
        if self._model is None or self._state is None:
            return []
        if self._joint_names is None:
            try:
                self._joint_names = self._coordinate_names_in_q_order()
            except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
                logger.warning("Failed determining OpenSim coordinate order: %s", exc)
                try:
                    cset = self._model.getCoordinateSet()
                    cnames = [cset.get(i).getName() for i in range(cset.getSize())]
                    if len(cnames) == self._model.getNumSpeeds():
                        self._joint_names = cnames
                    else:
                        self._joint_names = [
                            f"dof_{i}" for i in range(self._model.getNumSpeeds())
                        ]
                except (RuntimeError, ValueError, AttributeError, TypeError):
                    self._joint_names = [
                        f"dof_{i}" for i in range(self._model.getNumSpeeds())
                    ]
        return list(self._joint_names)

    def _coordinate_names_in_q_order(self) -> list[str]:
        model, state = self._loaded()
        scratch = opensim.State(state)
        n_q = scratch.getNQ()
        coordinates = model.getCoordinateSet()
        names: list[str | None] = [None] * n_q
        for i in range(coordinates.getSize()):
            scratch.setQ(opensim.Vector(n_q, 0.0))
            coordinates.get(i).setValue(scratch, 1.0, False)
            moved = np.flatnonzero(_numpy_vector(scratch.getQ(), n_q))
            if moved.size != 1:
                raise ValueError(
                    f"coordinate {coordinates.get(i).getName()!r} does not map to "
                    f"exactly one generalized coordinate (moved {moved.tolist()})"
                )
            names[int(moved[0])] = coordinates.get(i).getName()
        if any(name is None for name in names):
            raise ValueError("OpenSim state has generalized coordinates without names")
        return [str(name) for name in names]

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Mass matrix must contain finite values")
    def compute_mass_matrix(self) -> np.ndarray:
        """Compute the joint-space mass matrix via MatterSubsystem."""
        if not self._model or not self._state:
            return np.array([])

        matter = self._model.getMatterSubsystem()
        n_u = self._model.getNumSpeeds()
        m_mat = opensim.Matrix()
        # Ensure state is realizable to Position
        self._model.realizePosition(self._state)
        matter.calcM(self._state, m_mat)

        # Convert opensim Matrix to numpy
        res = np.zeros((n_u, n_u))
        for r in range(n_u):
            for c in range(n_u):
                res[r, c] = m_mat.get(r, c)
        return res

    def _loaded(self) -> tuple[Any, Any]:
        """Return the model and state, raising when no model is loaded."""
        if self._model is None or self._state is None:
            raise StateError(
                "OpenSim model is not loaded",
                current_state="uninitialized",
                required_state="initialized",
            )
        return self._model, self._state

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Bias forces must contain finite values")
    def compute_bias_forces(self) -> np.ndarray:
        """Compute C(q,u) + G(q), shape ``(nv,)``.

        Inverse dynamics at zero acceleration: ``ID(q, u, 0) = C + G`` less the
        model's own forces (springs, passive muscle forces) at the state.
        """
        model, _ = self._loaded()
        return self.compute_inverse_dynamics(np.zeros(model.getNumSpeeds()))

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Gravity forces must contain finite values")
    def compute_gravity_forces(self) -> np.ndarray:
        """Compute gravity forces g(q), shape ``(nv,)``.

        The bias at zero velocity; the caller's velocities are restored even if
        the computation raises.
        """
        model, _ = self._loaded()
        q, v = self.get_state()
        self.set_state(q, np.zeros(model.getNumSpeeds()))
        try:
            return self.compute_bias_forces()
        finally:
            self.set_state(q, v)

    @precondition(lambda self, qacc: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Inverse dynamics torques must contain finite values")
    def compute_inverse_dynamics(self, qacc: np.ndarray) -> np.ndarray:
        """Compute the generalized forces that produce ``qacc`` at the state.

        Uses ``InverseDynamicsSolver``, which includes the model's own forces.

        Preconditions:
            ``qacc`` has one entry per speed.
        Postconditions:
            Returns a finite array of shape ``(nv,)``.

        Raises:
            ValueError: If ``qacc`` is missing or has the wrong length.
        """
        if qacc is None:
            raise ValueError("qacc must be provided")
        model, state = self._loaded()
        n_u = model.getNumSpeeds()
        if len(qacc) != n_u:
            raise ValueError(f"qacc must have {n_u} entries, got {len(qacc)}")

        model.realizeVelocity(state)
        tau = opensim.InverseDynamicsSolver(model).solve(state, _simtk_vector(qacc))
        return _numpy_vector(tau, n_u)

    def compute_jacobian(self, body_name: str) -> dict[str, np.ndarray] | None:
        """Compute the spatial Jacobian for a body in OpenSim (#7051).

        Uses Simbody's **analytic** ``SimbodyMatterSubsystem.calcStationJacobian``
        about the body origin to obtain the exact ``3 × nv`` translational
        Jacobian, and ``calcSystemJacobian`` for the ``6 × nbody`` system
        Jacobian whose angular block gives the exact rotational Jacobian. This
        replaces the previous O(nv) central-difference approximation, which was
        both slow (2·nv position realizations per call) and only first-order
        accurate.

        If the analytic Simbody calls are unavailable (older bindings), the
        method transparently falls back to the central-difference estimate.

        Args:
            body_name: Name of the body in the model.

        Returns:
            Dictionary with:
            - 'linear': Position Jacobian (3 × nv) [m/rad or m/m]
            - 'angular': Rotation Jacobian (3 × nv) [rad/rad or rad/m]
            - 'spatial': Combined [angular; linear] (6 × nv)
        """
        if body_name is None:
            raise ValueError("body_name must be provided")
        if not self._model or not self._state or opensim is None:
            return None

        body_set = self._model.getBodySet()
        body = body_set.get(body_name)
        self._model.realizePosition(self._state)

        analytic = self._compute_jacobian_analytic(body)
        if analytic is not None:
            return analytic

        logger.debug(
            "Simbody analytic Jacobian unavailable for '%s'; "
            "falling back to finite differences.",
            body_name,
        )
        return self._compute_jacobian_finite_difference(body)

    def _compute_jacobian_analytic(self, body: Any) -> dict[str, np.ndarray] | None:
        """Exact Simbody station/system Jacobian for ``body`` (#7051).

        Returns ``None`` (so the caller falls back to finite differences) when
        the underlying Simbody analytic API is not exposed by the installed
        OpenSim bindings.
        """
        if self._model is None or self._state is None or opensim is None:
            return None
        try:
            matter = self._model.getMatterSubsystem()
            nv = self._state.getNU()
            mobod = body.getMobilizedBodyIndex()
            station = opensim.Vec3(0, 0, 0)

            # Translational Jacobian: 3 x nv, analytic.
            js = opensim.Matrix()
            matter.calcStationJacobian(self._state, mobod, station, js)
            jacp = self._opensim_matrix_to_numpy(js, 3, nv)

            # Angular Jacobian from the 6*nbody x nv system Jacobian. Rows for
            # mobod are [3*mobod : 3*mobod+3] (angular) over the angular block.
            jsys = opensim.Matrix()
            matter.calcSystemJacobian(self._state, jsys)
            nbody = matter.getNumBodies()
            jacr = self._extract_angular_block(jsys, int(mobod), nbody, nv)

            return {
                "linear": jacp,
                "angular": jacr,
                "spatial": np.vstack([jacr, jacp]),  # [Angular; Linear]
            }
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Analytic Simbody Jacobian failed: %s", exc)
            return None

    @staticmethod
    def _opensim_matrix_to_numpy(mat: Any, n_rows: int, n_cols: int) -> np.ndarray:
        """Copy an ``opensim.Matrix`` into a dense ``(n_rows, n_cols)`` array."""
        out = np.zeros((n_rows, n_cols))
        for r in range(n_rows):
            for c in range(n_cols):
                out[r, c] = mat.get(r, c)
        return out

    @staticmethod
    def _extract_angular_block(
        jsys: Any, mobod: int, nbody: int, nv: int
    ) -> np.ndarray:
        """Extract a body's 3×nv angular Jacobian from the system Jacobian.

        Simbody's ``calcSystemJacobian`` returns a ``6*nbody × nv`` matrix
        stacked per mobilized body as ``[angular(3); linear(3)]``. The angular
        rows for ``mobod`` start at ``6*mobod``.
        """
        if not 0 <= mobod < nbody:
            raise RuntimeError(
                f"mobilized body index {mobod} out of range [0, {nbody})"
            )
        base = 6 * mobod
        out = np.zeros((3, nv))
        for r in range(3):
            for c in range(nv):
                out[r, c] = jsys.get(base + r, c)
        return out

    def _compute_jacobian_finite_difference(
        self, body: Any
    ) -> dict[str, np.ndarray] | None:
        """Central-difference Jacobian fallback (legacy path, #7051).

        Retained only for OpenSim bindings that do not expose the analytic
        Simbody station/system Jacobian. Second-order accurate but O(nv)
        position realizations per call.
        """
        if self._model is None or self._state is None:
            return None
        try:
            self._model.realizePosition(self._state)
            nq = self._state.getNQ()
            nv = self._state.getNU()

            jacp = np.zeros((3, nv))
            jacr = np.zeros((3, nv))
            eps = 1e-4

            q_orig = np.zeros(nq)
            for i in range(nq):
                q_orig[i] = self._state.getQ()[i]

            for i in range(nv):
                local_eps = eps * max(1.0, abs(q_orig[i]))
                q_plus = q_orig.copy()
                q_minus = q_orig.copy()
                q_plus[i] += local_eps
                q_minus[i] -= local_eps

                for j in range(nq):
                    self._state.updQ()[j] = q_plus[j]
                self._model.realizePosition(self._state)
                transform_plus = body.getTransformInGround(self._state)
                pos_plus = np.array(
                    [
                        transform_plus.p()[0],
                        transform_plus.p()[1],
                        transform_plus.p()[2],
                    ]
                )
                rotation_plus = transform_plus.R()

                for j in range(nq):
                    self._state.updQ()[j] = q_minus[j]
                self._model.realizePosition(self._state)
                transform_minus = body.getTransformInGround(self._state)
                pos_minus = np.array(
                    [
                        transform_minus.p()[0],
                        transform_minus.p()[1],
                        transform_minus.p()[2],
                    ]
                )
                rotation_minus = transform_minus.R()

                jacp[:, i] = (pos_plus - pos_minus) / (2.0 * local_eps)
                jacr[:, i] = self._rotation_difference(
                    rotation_minus, rotation_plus
                ) / (2.0 * local_eps)

            for i in range(nq):
                self._state.updQ()[i] = q_orig[i]
            self._model.realizePosition(self._state)

            return {
                "linear": jacp,
                "angular": jacr,
                "spatial": np.vstack([jacr, jacp]),  # [Angular; Linear]
            }
        except (ImportError, RuntimeError, ValueError) as e:
            logger.error("Finite-difference Jacobian failed: %s", e)
            return None

    def _rotation_difference(self, R0: Any, R1: Any) -> np.ndarray:
        """Compute rotation difference as angular velocity vector.

        Args:
            R0: Initial rotation (SimTK Rotation)
            R1: Final rotation (SimTK Rotation)

        Returns:
            Angular velocity approximation (3,) [rad]
        """
        try:
            # Convert rotations to matrices
            mat0 = np.array(
                [
                    [R0[0][0], R0[0][1], R0[0][2]],
                    [R0[1][0], R0[1][1], R0[1][2]],
                    [R0[2][0], R0[2][1], R0[2][2]],
                ]
            )
            mat1 = np.array(
                [
                    [R1[0][0], R1[0][1], R1[0][2]],
                    [R1[1][0], R1[1][1], R1[1][2]],
                    [R1[2][0], R1[2][1], R1[2][2]],
                ]
            )

            # Compute relative rotation
            mat_diff = mat0.T @ mat1

            # Extract axis-angle from rotation matrix
            # Using Rodrigues formula inverse
            trace = np.trace(mat_diff)
            angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))

            if abs(angle) < 1e-10:
                return np.zeros(3)

            # Axis from skew-symmetric part
            axis = np.array(
                [
                    mat_diff[2, 1] - mat_diff[1, 2],
                    mat_diff[0, 2] - mat_diff[2, 0],
                    mat_diff[1, 0] - mat_diff[0, 1],
                ]
            )
            axis_arr = np.asarray(axis, dtype=float).reshape(-1)
            axis_norm = float(0.0 if axis_arr.size == 0 else math.hypot(*axis_arr))
            if axis_norm > 1e-10:
                axis = axis / axis_norm

            return np.asarray(axis * angle)

        except ImportError:
            return np.zeros(3)

    # -------- Section F: Drift-Control Decomposition --------

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Drift acceleration must contain finite values")
    def compute_drift_acceleration(self) -> np.ndarray:
        """Compute passive (drift) acceleration with zero control inputs.

        Section F Implementation: Computes acceleration with all muscle activations
        and control forces set to zero.

        Returns:
            q_ddot_drift: Drift acceleration vector (nv,) [rad/s² or m/s²]
        """
        self._loaded()
        M = self.compute_mass_matrix()
        bias = self.compute_bias_forces()

        # Drift acceleration = -M^-1 * bias
        # (bias includes Coriolis + gravity with zero muscle forces)
        a_drift = -np.linalg.solve(M, bias)

        return a_drift

    @precondition(lambda self, tau: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Control acceleration must contain finite values")
    def compute_control_acceleration(self, tau: np.ndarray) -> np.ndarray:
        """Compute control-attributed acceleration from applied torques/muscles.

        Section F Implementation: Computes M(q)^-1 * tau to isolate control component.

        Args:
            tau: Applied generalized forces (nv,) [N·m or N]

        Returns:
            q_ddot_control: Control acceleration vector (nv,) [rad/s² or m/s²]
        """
        if tau is None:
            raise ValueError("tau must be provided")
        self._loaded()
        M = self.compute_mass_matrix()

        # Control component: M^-1 * tau
        a_control = np.linalg.solve(M, tau)

        return a_control

    # -------- Section J: Muscle Model Integration --------

    def get_force_torque_frame(self) -> ForceTorqueFrame | None:
        """Return the world-frame (Z-up) force/torque overlay frame.

        Realizes the engine state to the Acceleration stage (the provider needs
        accelerations for joint reactions). Returns None when no model is loaded.
        """
        if not self.is_initialized:
            return None
        source = self._force_torque_source
        if source is None or source.model is not self._model:
            from .opensim_force_torque import OpenSimForceTorqueSource

            source = OpenSimForceTorqueSource(self._model)
            self._force_torque_source = source
        return source.sample(self._state)

    def get_segment_axial_loads(self) -> AxialLoadFrame | None:
        """Return tension-positive proximal axial loads per joint segment."""
        frame = self.get_force_torque_frame()
        return None if frame is None else frame.axial_loads

    def compute_contact_forces(self) -> np.ndarray:
        """Return the world-frame (Z-up) sum of all contact forces, shape ``(3,)``.

        Sums the ``CONTACT`` wrenches of :meth:`get_force_torque_frame`. Models
        with no supported contact force (or no loaded model) give zeros.
        """
        frame = self.get_force_torque_frame()
        total = np.zeros(3)
        if frame is not None:
            for wrench in frame.by_kind(WrenchKind.CONTACT):
                total += np.asarray(wrench.force_n)
        return total

    def get_muscle_analyzer(self) -> Any | None:
        """Get muscle analyzer for biomechanical analysis.

        Section J: Provides access to muscle-specific analysis capabilities.

        Returns:
            OpenSimMuscleAnalyzer instance or None if model/state not ready
        """
        if not self._model or not self._state:
            logger.warning("Cannot create muscle analyzer - model not initialized")
            return None

        try:
            from .muscle_analysis import OpenSimMuscleAnalyzer

            return OpenSimMuscleAnalyzer(self._model, self._state)
        except ImportError as e:
            logger.error(f"Failed to import muscle analyzer: {e}")
            return None

    def create_grip_model(self) -> Any | None:
        """Create grip modeling interface.

        Section J1: Provides grip wrapping geometry and force analysis.

        Returns:
            OpenSimGripModel instance or None if model not ready
        """
        if not self._model:
            logger.warning("Cannot create grip model - model not initialized")
            return None

        try:
            from .muscle_analysis import OpenSimGripModel

            return OpenSimGripModel(self._model)
        except ImportError as e:
            logger.error(f"Failed to import grip model: {e}")
            return None

    def compute_muscle_induced_accelerations(self) -> dict[str, np.ndarray]:
        """Compute acceleration contributions from each muscle.

        Section J Requirement: Muscle contribution to joint accelerations.

        Returns:
            Dictionary mapping muscle names to induced accelerations [rad/s²]
        """
        analyzer = self.get_muscle_analyzer()
        if analyzer is None:
            return {}

        return dict(analyzer.compute_muscle_induced_accelerations())

    def compute_iaa_decomposition(self) -> dict[str, np.ndarray]:
        """Update the IAA decomposition to separate active vs. passive muscle contributions."""
        analyzer = self.get_muscle_analyzer()
        if not analyzer or not self.is_initialized:
            return {}

        assert self._model is not None  # guaranteed by is_initialized check above

        # M * a = tau  =>  a = M^-1 * tau
        M = self.compute_mass_matrix()

        cond = np.linalg.cond(M)
        if cond > 1e8:
            lambda_reg = 1e-6 * np.trace(M) / M.shape[0]
            M_solve = M + lambda_reg * np.eye(M.shape[0])
        else:
            M_solve = M

        # Gravity and Velocity
        gravity = self.compute_gravity_forces()
        bias = self.compute_bias_forces()
        velocity_forces = bias - gravity

        gravity_accel = -np.linalg.solve(M_solve, gravity)
        velocity_accel = -np.linalg.solve(
            M_solve, velocity_forces
        )  # Since bias = C*v + G

        # Muscle Active vs Passive
        active_forces = analyzer.get_muscle_forces()
        passive_forces = analyzer.get_passive_muscle_forces()
        moment_arms = analyzer.get_moment_arms()

        n_u = self._model.getNumSpeeds()
        from .muscle_analysis import accumulate_muscle_generalized_forces

        active_tau, passive_tau = accumulate_muscle_generalized_forces(
            moment_arms,
            active_forces,
            passive_forces,
            analyzer.coordinate_speed_indices(),
            n_u,
        )

        active_muscle_accel = np.linalg.solve(M_solve, active_tau)
        passive_muscle_accel = np.linalg.solve(M_solve, passive_tau)

        external_accel = np.zeros(n_u)
        total_accel = (
            gravity_accel
            + velocity_accel
            + active_muscle_accel
            + passive_muscle_accel
            + external_accel
        )

        return {
            "gravity": gravity_accel,
            "velocity": velocity_accel,
            "active_muscle": active_muscle_accel,
            "passive_muscle": passive_muscle_accel,
            "external": external_accel,
            "total": total_accel,
        }

    def analyze_muscle_contributions(self) -> Any | None:
        """Full muscle contribution analysis.

        Section J Requirement: Comprehensive muscle reports (forces, moments, power).

        Returns:
            MuscleAnalysis object with all muscle metrics
        """
        analyzer = self.get_muscle_analyzer()
        if analyzer is None:
            logger.warning("Cannot analyze muscles - analyzer not available")
            return None

        return analyzer.analyze_all()

    def compute_ztcf(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Zero-Torque Counterfactual (ZTCF) - Guideline G1.

        Compute acceleration with applied torques set to zero, preserving current state.
        This isolates drift (gravity + Coriolis + constraints) from control effects.

        Args:
            q: Joint positions (n_v,)
            v: Joint velocities (n_v,)

        Returns:
            q̈_ZTCF: Acceleration under zero applied torque (n_v,)
        """
        if q is None:
            raise ValueError("q must be provided")
        return self._zero_control_udot(q, v)

    def _zero_control_udot(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Return udot at (q, v) with zero control, always restoring the caller's state.

        Restoration runs in ``finally`` so a failure mid-counterfactual cannot
        leave the temporary state or zeroed controls installed.
        """
        model, state = self._loaded()
        q_saved, v_saved = self.get_state()
        controls_saved = None if self._controls is None else self._controls.copy()
        try:
            self.set_state(q, v)
            self.set_control(np.zeros(model.getNumControls()))
            # udot is computed at the Acceleration stage; after realizeDynamics
            # it still holds stale (initially zero) values (#12983).
            model.realizeAcceleration(state)
            return _numpy_vector(state.getUDot(), model.getNumSpeeds())
        finally:
            self.set_state(q_saved, v_saved)
            self._restore_controls(controls_saved)

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        """Return the deprecated rest diagnostic."""
        return zc.legacy(self.compute_zvbl, q)

    supports_closed_chain = True

    @property
    def verified_force_elements(self) -> bool:
        """Check that the loaded force laws permit control isolation.

        Every ForceSet element must downcast to a stateless
        ``CoordinateActuator`` (springs, dampers and clutches carry state the
        control difference cannot account for) and the ControllerSet must be
        empty so no control bypasses the actuator allowlist.
        """
        if not self.is_initialized:
            return False
        model, _ = self._loaded()
        forces = model.getForceSet()
        return (
            model.getNumControls() > 0
            and not model.getControllerSet().getSize()
            and all(
                opensim.CoordinateActuator.safeDownCast(forces.get(i)) is not None
                for i in range(forces.getSize())
            )
        )

    def counterfactual_capability(self) -> AdapterCapability:
        """Report the certified ADR-0062 operator for this model."""
        return zc.same_branch(self.verified_force_elements)

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Return fixed-state acceleration attributable to the input."""
        zc.require_supported(self.counterfactual_capability())
        m, live = self._loaded()
        q, v, tau = zc.inputs(q, v, tau, live.getNQ(), live.getNU(), m.getNumControls())

        def evaluate(u: np.ndarray) -> np.ndarray:
            state = opensim.State(live)
            state.setQ(_simtk_vector(q))
            state.setU(_simtk_vector(v))
            if m.getConstraintSet().getSize():
                m.assemble(state)
                if not np.array_equal(
                    _numpy_vector(state.getQ(), len(q)), q
                ) or not np.array_equal(_numpy_vector(state.getU(), len(v)), v):
                    raise zc.ZvcfActiveSetMismatchError(
                        "assembly changed the fixed state"
                    )
            m.realizePosition(state)
            for i in range(m.getActuators().getSize()):
                drive = opensim.CoordinateActuator.safeDownCast(m.getActuators().get(i))
                if drive.getCoordinate().getLocked(
                    state
                ) or drive.isActuationOverridden(state):
                    raise zc.ZvcfUnsupportedError("locked or overridden drive")
            m.setControls(state, _simtk_vector(u))
            m.realizeAcceleration(state)
            return _numpy_vector(state.getUDot(), len(v))

        return evaluate(tau) - evaluate(np.zeros_like(tau))

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        """Rest baseline (zvbl/1).

        Compute acceleration at fixed configuration with joint velocities and
        declared applied controls set to zero.

        Args:
            q: Joint positions (n_v,)

        Returns:
            q̈_ZVCF: Acceleration with v=0 (n_v,)
        """
        if q is None:
            raise ValueError("q must be provided")
        model, _ = self._loaded()
        return self._zero_control_udot(q, np.zeros(model.getNumSpeeds()))
