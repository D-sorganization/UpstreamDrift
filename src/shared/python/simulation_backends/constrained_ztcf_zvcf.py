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

from .zvcf_v2 import (
    AffineDecompositionResult,
    ZvcfContractError,
    ZvcfNonSPDError,
    ZvcfShapeMismatchError,
    real_array,
    validate_affine_inputs,
)

__all__ = [
    "AffineOperators",
    "decompose_affine_constrained",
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
    m_arr = real_array(mass, "mass")
    if m_arr.ndim != 2 or not m_arr.size or m_arr.shape[0] != m_arr.shape[1]:
        raise ZvcfShapeMismatchError("mass must be nonempty and square")
    if np.linalg.norm(m_arr - m_arr.T, np.inf) > 1e-12:
        raise ZvcfNonSPDError("mass must be symmetric")
    try:
        np.linalg.cholesky(m_arr)
    except np.linalg.LinAlgError as exc:
        raise ZvcfNonSPDError("mass must be positive definite") from exc
    j_arr = real_array(jacobian, "jacobian")
    if j_arr.ndim != 2 or j_arr.shape[1] != len(m_arr):
        raise ZvcfShapeMismatchError("jacobian must have shape (m, n)")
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


def _check_residual(residual: Array, name: str, limit: float = 1e-13) -> None:
    """Reject a failed identity even when runtime contracts are disabled."""
    if residual.size and (
        not np.isfinite(residual).all() or np.linalg.norm(residual, np.inf) > limit
    ):
        raise ZvcfContractError(f"{name} residual exceeds {limit}")


@dataclass(frozen=True)
class AffineOperators:
    """Configuration-dependent linear operators of one constrained state.

    Attributes:
        mass_matrix: Symmetric positive-definite ``(n, n)`` mass matrix ``M``.
        actuation_matrix: ``(n, k)`` input map ``B``.
        constraint_jacobian: ``(m, n)`` closure Jacobian ``J``.
    """

    mass_matrix: ArrayLike
    actuation_matrix: ArrayLike
    constraint_jacobian: ArrayLike


def decompose_affine_constrained(
    *,
    q: ArrayLike,
    v: ArrayLike,
    tau: ArrayLike,
    operators: AffineOperators,
    bias_and_passive_forces: ArrayLike,
    static_bias_forces: ArrayLike,
    jdot_v: ArrayLike,
) -> AffineDecompositionResult:
    """Split M a = B tau - h + J.T lambda at one state on a fixed branch.

    Supply h(q,v) and h(q,0) including all input-independent force elements.
    All of ``operators`` must be evaluated at the same configuration ``q``.
    Coordinates are minimal (nq=nv).
    """
    mass = real_array(operators.mass_matrix, "mass")
    jac = real_array(operators.constraint_jacobian, "jacobian")
    h, g = constraint_operators(mass, jac)
    n = len(mass)
    velocity, actuation, control = validate_affine_inputs(
        q, v, tau, operators.actuation_matrix, n
    )
    bias = real_array(bias_and_passive_forces, "bias", (n,))
    static = real_array(static_bias_forces, "static bias", (n,))
    curve = real_array(jdot_v, "Jdot v", (len(jac),))
    _check_residual(jac @ velocity, "J v")
    _check_residual(h - h.T, "symmetry", 1e-14)
    _check_residual(jac @ h, "J H")
    _check_residual(h @ mass @ h - h, "H M H")
    load = actuation @ control
    curvature = -g @ curve
    drift = curvature - h @ bias
    response = h @ load
    baseline = -h @ static
    _check_residual(jac @ drift + curve, "drift closure")
    _check_residual(jac @ response, "control closure")
    full, _ = constrained_acceleration(mass, bias, load, jac, curve)
    _check_residual(
        drift + response - full,
        "affine",
        1e-13 * max(1.0, float(np.linalg.norm(full, np.inf))),
    )
    preserved = h @ (load - static)
    _check_residual(baseline + response - preserved, "static affine")
    return AffineDecompositionResult(
        drift, response, baseline, preserved, full, curvature
    )
