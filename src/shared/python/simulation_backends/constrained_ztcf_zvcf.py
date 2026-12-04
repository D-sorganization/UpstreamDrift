"""Constrained ZTCF / ZVCF on the closed loop (NSX-30, #12570).

The unconstrained primitives in :mod:`.ztcf_zvcf` use ``M`` and ``h`` only,
which on a closed loop lets the reaction vanish.  For a
:class:`~.protocol.ConstrainedEquationsOfMotionProvider` the reaction is
re-solved for every counterfactual through the KKT projector
(:func:`~src.shared.python.loop_nullspace.constrained_dynamics.constrained_acceleration`),
never held::

    ZTCF: tau = 0, state (q, v) kept            -> a_ZTCF (drift)
    ZVCF: control component, a(tau) - a_ZTCF = P_c tau
          = M^-1 (tau + J^T (lambda - lambda_0))   (#14494)
    zero-velocity, zero-torque: v = 0 and tau = 0  -> explicit diagnostic

Names follow ``model_aware_matching.tex`` (Section "ZTCF and ZVCF as exact
projections"): both are *pointwise*; ZVCF is the applied-control acceleration
with velocity and gravity off. Allocation dependence follows
``loop_nullspace.tex``: the accelerations and the control-induced total depend
only on measured motion (``INVARIANT``); the per-actuator split
``P_c e_i tau_i`` depends on the individual torques and is
``FAMILY_DEPENDENT``.  The report is a measured-state diagnostic, not a
rollout.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.loop_nullspace.constrained_dynamics import (
    _PINV_RTOL,
    constrained_acceleration,
)
from src.shared.python.loop_nullspace.evidence import AllocationDependence, Array
from src.shared.python.simulation_backends.protocol import (
    ConstrainedEquationsOfMotionProvider,
)

__all__ = [
    "ConstrainedCounterfactuals",
    "constrained_acceleration_at",
    "constrained_counterfactual_report",
    "constraint_operators",
    "drift_and_control_reactions",
    "is_constrained_provider",
]

_PER_ACTUATOR_HYPOTHESIS = (
    "per-actuator attribution P_c e_i tau_i depends on the individual torques, "
    "which vary across the admissible allocation family"
)
_GAUGE_HYPOTHESIS = (
    "closure reaction is unique only up to the null space of J_c^T when J_c "
    "is rank deficient"
)


def constraint_operators(mass: ArrayLike, jacobian: ArrayLike) -> tuple[Array, Array]:
    """ADR-0062 D1 locked operators ``(H, G)`` at one configuration (#16152).

    ``W = J M^-1 J^T``, ``G = M^-1 J^T W^+`` and ``H = M^-1 - G J M^-1``
    (equivalently ``M^-1 P_c``). ``G`` maps the input-independent closure
    drift (``Jdot v`` and Baumgarte) to acceleration as ``-G (.)``.

    Preconditions (``ValueError``): ``mass`` is a finite symmetric ``(n, n)``
    matrix; ``jacobian`` is finite ``(m, n)`` with ``m >= 0``.
    Postconditions: ``H`` is ``(n, n)`` and depends only on ``(M, J)``, never
    on velocity or input; ``J H = 0`` up to the shared ``W^+`` truncation
    ``_PINV_RTOL`` (the same cutoff as ``kkt_projector``; rank deficiency is
    admitted through that pseudoinverse); with ``m = 0``, ``H = M^-1`` and
    ``G`` is ``(n, 0)``.
    """
    m_arr = np.asarray(mass, dtype=np.float64)
    if m_arr.ndim != 2 or m_arr.shape[0] != m_arr.shape[1]:
        raise ValueError(f"mass must be square (n, n), got {m_arr.shape}")
    n = m_arr.shape[0]
    if not np.isfinite(m_arr).all() or not np.allclose(m_arr, m_arr.T):
        raise ValueError("mass must be finite and symmetric")
    j_arr = np.asarray(jacobian, dtype=np.float64).reshape(-1, n)
    if not np.isfinite(j_arr).all():
        raise ValueError("constraint jacobian must be finite")
    minv = np.linalg.inv(m_arr)
    minv = 0.5 * (minv + minv.T)
    minv_jt = minv @ j_arr.T
    w_pinv = np.linalg.pinv(j_arr @ minv_jt, rcond=_PINV_RTOL, hermitian=True)
    g_op = minv_jt @ w_pinv
    return minv - g_op @ j_arr @ minv, g_op


def is_constrained_provider(
    provider: Any,
) -> TypeGuard[ConstrainedEquationsOfMotionProvider]:
    """Whether ``provider`` also supplies the closure rows."""
    return isinstance(provider, ConstrainedEquationsOfMotionProvider)


def _state(name: str, value: ArrayLike, n: int | None = None) -> Array:
    """Return value as a finite 1-D float array, optionally checking its length n."""
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite vector")
    if n is not None and arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    return arr


def _require_constrained(provider: Any) -> None:
    """Raise TypeError unless the provider supplies the closure rows."""
    if not is_constrained_provider(provider):
        raise TypeError(
            "provider must satisfy ConstrainedEquationsOfMotionProvider "
            f"(closure_jacobian, closure_drift); got {type(provider).__name__}"
        )


def _measured_load(
    provider: ConstrainedEquationsOfMotionProvider,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
) -> tuple[Array, Array, Array, int, Array]:
    """Return validated ``(q, v, mass, n, tau)`` for one constrained evaluation.

    Preconditions: ``provider`` is constrained (``TypeError``); ``q`` and ``v``
    are finite and ``tau`` is a finite generalised load of length ``n``
    (``ValueError``).
    """
    _require_constrained(provider)
    q_arr = _state("q", q)
    v_arr = _state("v", v)
    mass = np.asarray(provider.mass_matrix(q_arr), dtype=np.float64)
    n = mass.shape[0]
    tau_arr = _state("tau", tau, n)
    return q_arr, v_arr, mass, n, tau_arr


def constrained_acceleration_at(
    provider: ConstrainedEquationsOfMotionProvider,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
) -> tuple[Array, Array]:
    """``(a, lambda)`` at ``(q, v)`` under generalised load ``tau``.

    One provider evaluation then the single KKT projector.  ``tau`` is the
    generalised load (``S^T tau_a``).  Raises ``TypeError`` for a provider
    without closure rows and ``ValueError`` for malformed state.
    """
    q_arr, v_arr, mass, _, tau_arr = _measured_load(provider, q, v, tau)
    return constrained_acceleration(
        mass,
        provider.bias_forces(q_arr, v_arr),
        tau_arr,
        provider.closure_jacobian(q_arr),
        provider.closure_drift(q_arr, v_arr),
    )


def drift_and_control_states(
    provider: ConstrainedEquationsOfMotionProvider,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    """``((a, lambda) drift, (a, lambda) control)`` at one state (#15150 Z2).

    Drift (ZTCF) is the constrained solve at ``tau = 0`` with ``q``, ``v``,
    gravity and passive terms kept. Control (ZVCF) solves the same KKT system
    with the load ``tau`` alone: no bias, no closure drift, so gravity is
    counted once, in the drift (owner decision #14497, restated 2026-11-24).
    Postcondition: each part's ``a`` and ``lambda`` sum to the solve under
    ``tau``, to rounding. Preconditions as :func:`drift_and_control_reactions`.
    """
    _require_constrained(provider)
    q_arr = _state("q", q)
    mass = np.asarray(provider.mass_matrix(q_arr), dtype=np.float64)
    n = mass.shape[0]
    tau_arr = _state("tau", tau, n)
    drift = constrained_acceleration_at(provider, q_arr, v, np.zeros(n))
    jacobian = np.asarray(provider.closure_jacobian(q_arr), dtype=np.float64)
    control = constrained_acceleration(
        mass, np.zeros(n), tau_arr, jacobian, np.zeros(jacobian.shape[0])
    )
    return drift, control


def drift_and_control_reactions(
    provider: ConstrainedEquationsOfMotionProvider,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
) -> tuple[Array, Array]:
    """Split the closure reaction into drift and control parts (#14492).

    The KKT system is linear in the load at a fixed state, so the reaction
    splits like the acceleration (ZTCF drift + ZVCF control, Dieter's
    2026-11-03 decision on #14497)::

        lambda(q, v, tau) = lambda_drift(q, v) + lambda_control(q, tau)

    ``lambda_drift`` is the reaction at ``tau = 0`` and carries gravity and the
    velocity terms.  ``lambda_control`` solves the KKT system with the load
    ``tau`` alone (no bias, no closure drift), so gravity is counted once, in
    the drift.  On the two-hand closure these are the wrist interaction forces.
    The split is pointwise; reactions along integrated counterfactual
    trajectories do not sum.

    Preconditions: ``provider`` is constrained (``TypeError``); ``q``, ``v``
    finite and ``tau`` a finite generalised load of length ``n`` (``ValueError``).
    Postcondition: ``lambda_drift + lambda_control`` equals the reaction under
    ``tau`` to rounding (minimum-norm multipliers if ``J_c`` is rank deficient).
    """
    (_, drift), (_, control) = drift_and_control_states(provider, q, v, tau)
    return drift, control


@dataclass(frozen=True)
class ConstrainedCounterfactuals:
    """Pointwise constrained counterfactuals with their allocation dependence.

    Attributes:
        ztcf: ``a`` with ``tau = 0`` at the measured ``(q, v)``.
        zero_velocity_zero_torque: ``a`` with ``v = 0`` and ``tau = 0`` at the
            measured ``q``; a gravity-only diagnostic, not ZVCF.
        zvcf: alias for ``control_total``, the applied-control component.
        control_total: ``a(tau) - a_ZTCF = P_c tau`` (``INVARIANT``), equal to
            ``ztcf_zvcf.zvcf_acceleration(provider, q, tau)``.
        per_actuator: column ``i`` is ``P_c e_i tau_i`` (``FAMILY_DEPENDENT``);
            rows sum to ``control_total``.
        reaction_ztcf, reaction_zvcf: re-solved closure reactions.
        dependence: ``AllocationDependence`` per quantity name.
        hypotheses: the stated assumptions of each family-dependent quantity.
    """

    ztcf: Array
    zero_velocity_zero_torque: Array
    control_total: Array
    per_actuator: Array
    reaction_ztcf: Array
    reaction_zvcf: Array
    dependence: Mapping[str, AllocationDependence]
    hypotheses: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        """Freeze each report array as a finite, read-only copy."""
        for name in (
            "ztcf",
            "zero_velocity_zero_torque",
            "control_total",
            "per_actuator",
            "reaction_ztcf",
            "reaction_zvcf",
        ):
            arr = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} must be finite")
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)

    @property
    def zvcf(self) -> Array:
        """Applied-control component; kept as the canonical ZVCF name."""
        return self.control_total


def constrained_counterfactual_report(
    provider: ConstrainedEquationsOfMotionProvider,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
) -> ConstrainedCounterfactuals:
    """ZTCF, ZVCF and the control-induced split at one measured state.

    Preconditions: ``provider`` is constrained (``TypeError``); ``q``, ``v``
    finite and ``tau`` a finite generalised load of length ``n`` (``ValueError``).
    Postconditions: ``ztcf + control_total`` equals the closed-loop acceleration
    under ``tau`` to rounding; ``per_actuator.sum(axis=1) == control_total`` at
    the measured ``(q, v)`` under the q-only ``closure_jacobian`` contract (KKT
    linear in torque; active-set changes need a future contact-mode hook);
    every acceleration satisfies the closure at acceleration level.  Per-actuator
    columns use the same ``(q, v)`` and ZTCF baseline as ``control_total``.  The
    reactions are re-solved, so no quantity assumes a held ``lambda``.
    """
    q_arr, v_arr, mass, n, tau_arr = _measured_load(provider, q, v, tau)
    zeros = np.zeros(n)
    ztcf, lam0 = constrained_acceleration_at(provider, q_arr, v_arr, zeros)
    zvcf, _ = constrained_acceleration_at(provider, q_arr, zeros, zeros)
    full, _ = constrained_acceleration_at(provider, q_arr, v_arr, tau_arr)
    control_total = full - ztcf
    jacobian = np.asarray(provider.closure_jacobian(q_arr), dtype=np.float64)
    _, lam_control = constrained_acceleration(
        mass, zeros, tau_arr, jacobian, np.zeros(jacobian.shape[0])
    )
    columns = [
        constrained_acceleration_at(provider, q_arr, v_arr, tau_arr[i] * np.eye(n)[i])[
            0
        ]
        - ztcf
        for i in range(n)
    ]
    dependence = {
        "ztcf": AllocationDependence.INVARIANT,
        "zero_velocity_zero_torque": AllocationDependence.INVARIANT,
        "zvcf": AllocationDependence.INVARIANT,
        "control_total": AllocationDependence.INVARIANT,
        "per_actuator": AllocationDependence.FAMILY_DEPENDENT,
    }
    return ConstrainedCounterfactuals(
        ztcf=ztcf,
        zero_velocity_zero_torque=zvcf,
        control_total=control_total,
        per_actuator=np.stack(columns, axis=1),
        reaction_ztcf=lam0,
        reaction_zvcf=lam_control,
        dependence=dependence,
        hypotheses={
            "per_actuator": (_PER_ACTUATOR_HYPOTHESIS,),
            "reaction": (_GAUGE_HYPOTHESIS,),
        },
    )
