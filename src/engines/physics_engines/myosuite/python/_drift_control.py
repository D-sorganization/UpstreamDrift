from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from src.shared.python.engine_core import zvcf_adapter as zc
from src.shared.python.simulation_backends.zvcf_v2 import AdapterCapability

from src.shared.python.core.contracts import (
    StateError,
    check_finite,
    postcondition,
    precondition,
)
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)


class DriftControlMixin:
    # Attributes provided by EngineInitMixin.__init__; declared here for type checking.
    if TYPE_CHECKING:
        sim: Any

        is_initialized: bool
        get_state: Callable[[], tuple[np.ndarray, np.ndarray]]
        set_state: Callable[[np.ndarray, np.ndarray], None]
        compute_mass_matrix: Callable[[], np.ndarray]

    @precondition(lambda self: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Drift acceleration must contain finite values")
    def compute_drift_acceleration(self) -> np.ndarray:
        """Evaluate the live state with controls off."""
        if not self.sim:
            logger.warning("Simulation not initialized")
            return np.array([])

        data = self.sim.data
        ctrl_saved = data.ctrl.copy()
        try:
            data.ctrl[:] = 0.0
            self.sim.forward()
            a_drift: np.ndarray = np.array(data.qacc)
        finally:
            data.ctrl[:] = ctrl_saved
            self.sim.forward()
        return a_drift

    @precondition(lambda self, tau: self.is_initialized, "Engine must be initialized")
    @postcondition(check_finite, "Control acceleration must contain finite values")
    def compute_control_acceleration(self, tau: np.ndarray) -> np.ndarray:
        """Solve for acceleration from generalized torque."""
        if tau is None:
            raise ValueError("tau must be provided")
        if not self.sim:
            logger.warning("Simulation not initialized")
            return np.array([])

        M = self.compute_mass_matrix()
        if M.size == 0:
            return np.array([])
        a_control = np.linalg.solve(M, tau)
        return a_control

    def compute_ztcf(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Evaluate zero-input acceleration at the requested state."""
        if not self.sim:
            raise StateError("compute_ztcf: no simulation loaded")
        if q is None:
            raise ValueError("q must be provided")

        q_saved, v_saved = self.get_state()
        ctrl_saved = self.sim.data.ctrl.copy()
        try:
            self.set_state(q, v)
            self.sim.data.ctrl[:] = 0.0
            self.sim.forward()
            a_ztcf = np.array(self.sim.data.qacc)
        finally:
            self.sim.data.ctrl[:] = ctrl_saved
            self.set_state(q_saved, v_saved)
        return a_ztcf

    def compute_zvcf(self, q: np.ndarray) -> np.ndarray:
        """Return the deprecated rest diagnostic."""
        return zc.legacy(self.compute_zvbl, q)

    supports_closed_chain = True

    @property
    def verified_force_elements(self) -> bool:
        """Check that the loaded force laws permit control isolation."""
        import mujoco as mj

        if not self.sim:
            return False
        m = self.sim.model
        return bool(
            m.nu
            and not m.na
            and not m.jnt_actfrclimited.any()
            and not m.actuator_ctrllimited.any()
            and not m.actuator_forcelimited.any()
            and (m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT).all()
            and (m.actuator_dyntype == mj.mjtDyn.mjDYN_NONE).all()
            and (m.actuator_gaintype == mj.mjtGain.mjGAIN_FIXED).all()
            and (m.actuator_biastype == mj.mjtBias.mjBIAS_NONE).all()
        )

    def counterfactual_capability(self) -> AdapterCapability:
        """Report the certified ADR-0062 operator for this model."""
        return zc.same_branch(self.verified_force_elements)

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Return fixed-state acceleration attributable to the input.

        MuJoCo's solver inverts the regularised constraint inertia
        ``(W + R)^-1`` rather than the hard pseudoinverse ``W^+`` used by
        ``constraint_operators``, so the difference is only ``O(1 - d)``
        accurate in the solver's regularisation ratio ``d``. Both evaluations
        must therefore share one active set, which the branch tuple check
        below enforces.
        """
        import copy
        import mujoco as mj

        zc.require_supported(self.counterfactual_capability())
        sim = self.sim
        m = sim.model.ptr
        q, v, tau = zc.inputs(q, v, tau, m.nq, m.nv, m.nu)

        def evaluate(u: np.ndarray) -> tuple[np.ndarray, tuple]:
            d = copy.copy(sim.data.ptr)
            d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
            mj.mj_forward(m, d)
            rows = zip(d.efc_type, d.efc_id, d.efc_state, strict=True)
            return d.qacc.copy(), (d.ncon, d.nefc, tuple(rows))

        active, branch = evaluate(tau)
        passive, reference = evaluate(np.zeros_like(tau))
        if branch != reference:
            raise zc.ZvcfActiveSetMismatchError("MuJoCo constraint branch changed")
        return active - passive

    def compute_zvbl(self, q: np.ndarray) -> np.ndarray:
        """Return zero-speed acceleration with controls off."""
        if not self.sim:
            raise StateError("compute_zvcf: no simulation loaded")
        if q is None:
            raise ValueError("q must be provided")

        q_saved, v_saved = self.get_state()
        ctrl_saved = self.sim.data.ctrl.copy()

        try:
            n_v = len(v_saved) if hasattr(v_saved, "__len__") else 1
        except TypeError:
            n_v = 1

        try:
            self.set_state(q, np.zeros(n_v))
            self.sim.data.ctrl[:] = 0.0
            self.sim.forward()
            a_zvcf = np.array(self.sim.data.qacc)
        finally:
            self.sim.data.ctrl[:] = ctrl_saved
            self.set_state(q_saved, v_saved)
        return a_zvcf

    def get_acceleration(self) -> np.ndarray:
        """Copy the latest acceleration."""
        if not self.sim:
            return np.array([])
        return np.array(self.sim.data.qacc)

    def compute_coupled_ledger(
        self,
        q: np.ndarray,
        v: np.ndarray,
        tau: np.ndarray,
        *,
        contact_convention: Any = None,
        hand_wrench_frame: Any = None,
        wrench_convention: Any = None,
        time_s: float = 0.0,
    ) -> Any:
        """Compute canonical 7-term coupled acceleration & power ledger (#15824)."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.drift_control import (
            DriftControlDecomposer,
        )
        from src.shared.python.analysis.ledger_types import (
            ContactConvention,
            HandWrenchFrame,
            WrenchConvention,
        )

        if not self.sim:
            raise StateError("compute_coupled_ledger: no simulation loaded")
        model_ptr = getattr(self.sim.model, "ptr", self.sim.model)
        decomposer = DriftControlDecomposer(model_ptr)
        return decomposer.compute_coupled_ledger(
            q,
            v,
            tau,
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
