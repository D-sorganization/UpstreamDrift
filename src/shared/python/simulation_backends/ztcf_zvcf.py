"""ZTCF / ZVCF counterfactual-acceleration primitives (epic task M7).

This module reproduces the **ZTCF** (zero-torque counterfactual) and **ZVCF**
(zero-velocity counterfactual) decompositions of the golf double-pendulum's
acceleration, expressed entirely in terms of the backend-agnostic
:class:`~simulation_backends.protocol.EquationsOfMotionProvider` primitives
(``mass_matrix`` and ``bias_forces``). Because the ODE reference backend and the
MuJoCo CPU backend both implement that Protocol, the *same* functions evaluate
on either engine and must agree (cross-validation, epic task M7).

Definitions (pointwise, at a single measured state ``(q, v)`` with control
``tau``)::

    ZTCF accel:  qddot = solve(M(q), -bias(q, v))   # drift f(x), tau = 0
    ZVCF accel:  qddot = solve(M(q), tau)           # control: v and gravity off

so ``ZTCF + ZVCF`` is the actual acceleration with gravity counted once. The
identity is pointwise only; integrated counterfactual trajectories do not
generally sum. The gravity-only term ``solve(M(q), -bias(q, 0))`` is
``zero_velocity_zero_torque_acceleration``.

The distinct control-preserved diagnostic is named
``zero_velocity_control_preserved_acceleration``. It must not be abbreviated
as ZVCF because it answers a different intervention question, and it is a
diagnostic that is never summed with ZTCF (gravity would count twice).

For the planar double pendulum the bias force is ``C(q, v) v + g(q) + d(v)``.
At ``v = 0`` the Coriolis term (quadratic in velocity) and the viscous damping
term (linear in velocity) both vanish, so ``bias(q, 0) == g(q)`` and the
zero-velocity, zero-torque acceleration reduces to ``solve(M, -g(q))``.

This module holds the repository's single ZVCF definition (issue #14494,
reversing #11553 by owner decision): the control component, matching the
original MATLAB. On a closed loop it carries the reaction change
``M^-1 (tau + J^T (lambda - lambda_0))``. ``motion_matching.counterfactual``
delegates to it.

# AGENT-NOTE: These are POINTWISE / INSTANTANEOUS decompositions evaluated at
# each measured state along a trajectory -- they are NOT forward-integrated
# counterfactual rollouts. ``evaluate_ztcf_along_trajectory`` maps the ZTCF
# operator over the *measured* (q, v) samples and returns the instantaneous
# drift acceleration at each one; it does NOT integrate a zero-torque system
# forward in time. Do not "fix" this into a time integration -- the pointwise
# semantics are the whole point (epic task M7.3). The same caveat applies to
# every function in this module.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any
from typing import TYPE_CHECKING

import numpy as np

from src.shared.python.core.contracts import check_finite, ensure, require
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.loop_nullspace.constrained_dynamics import (
    constrained_acceleration,
)
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constrained_acceleration_at,
    constraint_operators,
    is_constrained_provider,
)

if TYPE_CHECKING:
    from .protocol import EquationsOfMotionProvider

logger = get_logger(__name__)

__all__ = [
    "DRIFT_COMPONENTS",
    "AdapterCapability",
    "AffineCounterfactuals",
    "AffinePlantState",
    "CanonicalDynamicsTrajectory",
    "CounterfactualId",
    "UnsupportedCounterfactualError",
    "affine_counterfactuals",
    "read_counterfactual_id",
    "require_counterfactual_capability",
    "ZtcfZvcfResult",
    "drift_and_control_split",
    "evaluate_ztcf_along_trajectory",
    "evaluate_ztcf_zvcf_on_canonical_trajectory",
    "persist_ztcf_zvcf_analysis",
    "zero_velocity_control_preserved_acceleration",
    "zero_velocity_zero_torque_acceleration",
    "ztcf_acceleration",
    "zvcf_acceleration",
]

_CANONICAL_V2 = "canonical-v2"
_WORLD_Z_UP = "world_Zup"
_SI_UNITS = "SI"
_ANALYSIS_SCHEMA_VERSION = "4.0.0"


@dataclass(frozen=True)
class CanonicalDynamicsTrajectory:
    """Pointwise canonical-v2 state samples for ZTCF/ZVCF analysis.

    This is an analysis-boundary adapter: engine adapters convert native state
    layouts to ``canonical-v2`` before constructing this value, and the math in
    this module still runs only through ``EquationsOfMotionProvider`` primitives.

    ``q`` is configuration-space data and may be longer than ``v`` in
    canonical-v2 because a floating-base quaternion has one redundant
    coordinate (``nq = nv + 1``). ``v`` and ``tau`` live in tangent space.
    """

    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    tau: np.ndarray | None = None
    convention: str = _CANONICAL_V2
    frame: str = _WORLD_Z_UP
    units: str = _SI_UNITS
    meta: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float).reshape(-1)
        q = np.asarray(self.q, dtype=float)
        v = np.asarray(self.v, dtype=float)
        require(t.size > 0, "t must be non-empty", value=t.shape)
        require(q.ndim == 2, "q must be 2-D (T, nq)", value=q.shape)
        require(v.ndim == 2, "v must be 2-D (T, nv)", value=v.shape)
        require(
            q.shape[0] == t.size and v.shape[0] == t.size,
            "t, q, and v must share the same sample count",
            value=(t.shape, q.shape, v.shape),
        )
        require(q.shape[1] > 0, "q must have at least one coordinate", value=q.shape)
        require(v.shape[1] > 0, "v must have at least one velocity", value=v.shape)
        require(
            check_finite(t) and check_finite(q) and check_finite(v),
            "t, q, and v must contain only finite values",
        )

        tau = None
        if self.tau is not None:
            tau = np.asarray(self.tau, dtype=float)
            require(tau.ndim == 2, "tau must be 2-D (T, nv)", value=tau.shape)
            require(
                tau.shape == v.shape,
                f"tau must match v shape {v.shape}; got {tau.shape}",
                value=tau.shape,
            )
            require(check_finite(tau), "tau must contain only finite values")

        require(
            self.convention == _CANONICAL_V2,
            f"convention must be {_CANONICAL_V2!r}",
            value=self.convention,
        )
        require(
            self.frame == _WORLD_Z_UP,
            f"frame must be {_WORLD_Z_UP!r}",
            value=self.frame,
        )
        require(self.units == _SI_UNITS, f"units must be {_SI_UNITS!r}")

        object.__setattr__(self, "t", t)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "meta", dict(self.meta or {}))

    @property
    def num_steps(self) -> int:
        """Number of sampled states."""
        return int(self.t.shape[0])

    @property
    def tangent_dim(self) -> int:
        """Dimension of tangent-space vectors (``nv``)."""
        return int(self.v.shape[1])

    def controls_or_zeros(self) -> np.ndarray:
        """Return applied controls, defaulting passive samples to zeros."""
        if self.tau is None:
            return np.zeros_like(self.v)
        return self.tau.copy()


@dataclass(frozen=True)
class ZtcfZvcfResult:
    """Pointwise ZTCF/ZVCF and affine drift/control analysis result."""

    t: np.ndarray
    ztcf_acceleration: np.ndarray
    zvcf_acceleration: np.ndarray
    zero_velocity_control_preserved_acceleration: np.ndarray
    drift_acceleration: np.ndarray
    control_acceleration: np.ndarray
    convention: str = _CANONICAL_V2
    frame: str = _WORLD_Z_UP
    units: str = _SI_UNITS

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float).reshape(-1)
        arrays = {
            "ztcf_acceleration": np.asarray(self.ztcf_acceleration, dtype=float),
            "zvcf_acceleration": np.asarray(self.zvcf_acceleration, dtype=float),
            "zero_velocity_control_preserved_acceleration": np.asarray(
                self.zero_velocity_control_preserved_acceleration, dtype=float
            ),
            "drift_acceleration": np.asarray(self.drift_acceleration, dtype=float),
            "control_acceleration": np.asarray(self.control_acceleration, dtype=float),
        }
        require(t.size > 0, "t must be non-empty", value=t.shape)
        for name, value in arrays.items():
            require(value.ndim == 2, f"{name} must be 2-D (T, nv)", value=value.shape)
            require(
                value.shape[0] == t.size,
                f"{name} sample count must match t",
                value=(value.shape, t.shape),
            )
            require(check_finite(value), f"{name} must contain only finite values")
        expected_shape = arrays["ztcf_acceleration"].shape
        for name, value in arrays.items():
            require(
                value.shape == expected_shape,
                f"{name} must share shape {expected_shape}; got {value.shape}",
                value=value.shape,
            )
        require(
            self.convention == _CANONICAL_V2,
            f"convention must be {_CANONICAL_V2!r}",
            value=self.convention,
        )
        require(
            self.frame == _WORLD_Z_UP,
            f"frame must be {_WORLD_Z_UP!r}",
            value=self.frame,
        )
        require(self.units == _SI_UNITS, f"units must be {_SI_UNITS!r}")

        object.__setattr__(self, "t", t)
        for name, value in arrays.items():
            object.__setattr__(self, name, value)


def _as_state_vector(name: str, value: np.ndarray) -> np.ndarray:
    """Coerce ``value`` to a finite 1-D float vector (shared precondition guard).

    Args:
        name: Argument name, used in diagnostic messages.
        value: Array-like to validate and coerce.

    Returns:
        A contiguous 1-D ``float`` :class:`numpy.ndarray`.

    Raises:
        ValueError: If ``value`` is not 1-D or contains non-finite entries.
    """
    arr = np.asarray(value, dtype=float).reshape(-1)
    require(arr.size > 0, f"{name} must be non-empty", value=arr.shape)
    require(check_finite(arr), f"{name} must contain only finite values", value=value)
    return arr


def _solve_mass(
    provider: EquationsOfMotionProvider, q: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Solve ``M(q) x = rhs`` using the provider's inertia matrix.

    Args:
        provider: Any object satisfying :class:`EquationsOfMotionProvider` (LOD: only its
            ``mass_matrix`` method is touched here).
        q: Joint positions ``(n,)`` at which to evaluate ``M``.
        rhs: Right-hand side ``(n,)``.

    Returns:
        The solution ``x = M(q)^-1 rhs``, shape ``(n,)``.

    Raises:
        ValueError: If ``M(q)`` is not an ``(n, n)`` matrix matching ``rhs`` or
            the resulting acceleration is non-finite (e.g. singular inertia).
    """
    mass = np.asarray(provider.mass_matrix(q), dtype=float)
    n = rhs.shape[0]
    require(
        mass.shape == (n, n),
        f"mass_matrix(q) must be ({n}, {n}); got {mass.shape}",
        value=mass.shape,
    )
    qddot = np.linalg.solve(mass, rhs)
    # Postcondition: a finite acceleration (a singular/ill-conditioned M would
    # surface here rather than silently propagating NaN downstream).
    require(
        check_finite(qddot),
        "solve(M(q), rhs) produced non-finite acceleration (singular inertia?)",
        value=qddot,
    )
    return qddot


def _require_compatible_configuration_shape(
    *, q: np.ndarray, tangent: np.ndarray, tangent_name: str
) -> None:
    """Validate pointwise configuration/tangent dimensions.

    Canonical-v2 may carry one redundant configuration coordinate (``nq = nv + 1``)
    for floating-base layouts. For that case, require the extra coordinate to be
    populated so a plain wrong-length zero vector does not pass silently.
    """
    if q.shape == tangent.shape:
        return
    canonical_redundant_coordinate = q.shape[0] == tangent.shape[
        0
    ] + 1 and not np.isclose(q[-1], 0.0)
    require(
        canonical_redundant_coordinate,
        f"q and {tangent_name} must share shape unless q has one populated "
        f"canonical-v2 redundant coordinate; got q={q.shape}, "
        f"{tangent_name}={tangent.shape}",
        value=(q.shape, tangent.shape),
    )


def ztcf_acceleration(
    provider: EquationsOfMotionProvider, q: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Zero-torque counterfactual (ZTCF) acceleration at a single state.

    Computes the *instantaneous* drift-field acceleration ``f(x)`` -- the
    acceleration the mechanism would experience at this exact ``(q, v)`` with
    **zero applied torque**::

        qddot = solve(M(q), -bias(q, v))

    # AGENT-NOTE: Pointwise / instantaneous, evaluated at the supplied measured
    # state. This is NOT a forward-integrated zero-torque rollout.

    Args:
        provider: Backend exposing ``mass_matrix`` and ``bias_forces`` (the
            :class:`EquationsOfMotionProvider` Protocol; ODE or MuJoCo CPU backend).
        q: Joint positions ``(n,)`` [rad].
        v: Joint velocities ``(n,)`` [rad/s].

    Returns:
        Drift acceleration ``(n,)`` [rad/s^2].

    Postcondition:
        Result has shape ``(n,)`` and is finite.

    Raises:
        ValueError: If ``q``/``v`` are empty, non-finite, or differ in length.
    """
    q_arr = _as_state_vector("q", q)
    v_arr = _as_state_vector("v", v)
    _require_compatible_configuration_shape(q=q_arr, tangent=v_arr, tangent_name="v")
    if is_constrained_provider(provider):
        return constrained_acceleration_at(
            provider, q_arr, v_arr, np.zeros_like(v_arr)
        )[0]
    bias = np.asarray(provider.bias_forces(q_arr, v_arr), dtype=float)
    require(
        bias.shape == v_arr.shape,
        f"bias_forces(q, v) must be {v_arr.shape}; got {bias.shape}",
        value=bias.shape,
    )
    return _solve_mass(provider, q_arr, -bias)


def zvcf_acceleration(
    provider: EquationsOfMotionProvider,
    q: np.ndarray,
    tau: np.ndarray | None = None,
) -> np.ndarray:
    """Canonical ZVCF acceleration: the control component at ``q``.

    ZVCF keeps the applied control and turns velocity and gravity off::

        qddot = solve(M(q), tau)

    so ``ztcf_acceleration(q, v) + zvcf_acceleration(q, tau)`` is the actual
    acceleration with gravity counted once. The identity is pointwise only;
    integrated counterfactual trajectories do not generally sum. On a
    ``ConstrainedEquationsOfMotionProvider`` the control component carries the
    reaction change, ``M^-1 (tau + J^T (lambda - lambda_0))`` (the KKT
    projection ``P_c tau``); bare ``M^-1 tau`` is never used there.

    Calling without ``tau`` is deprecated for one release: it warns and
    returns :func:`zero_velocity_zero_torque_acceleration`, the former
    gravity-only meaning of this name (#11553).

    Postcondition:
        Equals ``drift_and_control_split(provider, q, v, tau)[1]`` for any ``v``.
    """
    if tau is None:
        warnings.warn(
            "zvcf_acceleration(provider, q) is deprecated: ZVCF is now the "
            "control component and needs tau (#14494). Use "
            "zero_velocity_zero_torque_acceleration(provider, q) for the "
            "former gravity-only value.",
            DeprecationWarning,
            stacklevel=2,
        )
        return zero_velocity_zero_torque_acceleration(provider, q)
    tau_arr = _as_state_vector("tau", tau)
    return drift_and_control_split(provider, q, np.zeros_like(tau_arr), tau_arr)[1]


def zero_velocity_zero_torque_acceleration(
    provider: EquationsOfMotionProvider, q: np.ndarray
) -> np.ndarray:
    """Acceleration at one configuration with velocity and control both zero.

    ::

        qddot = solve(M(q), -bias(q, 0))

    Passive elements and internal states retained in the declared effective
    plant remain in ``bias``. This is not a forward trajectory and not ZVCF
    (it was named ZVCF under #11553).  On a
    ``ConstrainedEquationsOfMotionProvider`` the closure reaction is re-solved
    at ``v = 0`` (NSX-30).
    """
    q_arr = _as_state_vector("q", q)
    mass = np.asarray(provider.mass_matrix(q_arr), dtype=float)
    require(
        mass.ndim == 2 and mass.shape[0] == mass.shape[1],
        "mass_matrix(q) must be square",
        value=mass.shape,
    )
    zero_velocity = np.zeros(mass.shape[0])
    _require_compatible_configuration_shape(
        q=q_arr, tangent=zero_velocity, tangent_name="zero velocity"
    )
    if is_constrained_provider(provider):
        return constrained_acceleration_at(
            provider, q_arr, zero_velocity, zero_velocity
        )[0]
    bias_zero_v = np.asarray(provider.bias_forces(q_arr, zero_velocity), dtype=float)
    require(
        bias_zero_v.shape == zero_velocity.shape,
        f"bias_forces(q, 0) must be {zero_velocity.shape}; got {bias_zero_v.shape}",
        value=bias_zero_v.shape,
    )
    return _solve_mass(provider, q_arr, -bias_zero_v)


def zero_velocity_control_preserved_acceleration(
    provider: EquationsOfMotionProvider, q: np.ndarray, tau: np.ndarray
) -> np.ndarray:
    """Evaluate zero-velocity acceleration while preserving applied control.

    A diagnostic, never summed with ZTCF (gravity would count twice)::

        qddot = solve(M(q), tau - bias(q, 0))
    """
    q_arr = _as_state_vector("q", q)
    tau_arr = _as_state_vector("tau", tau)
    _require_compatible_configuration_shape(
        q=q_arr, tangent=tau_arr, tangent_name="tau"
    )
    if is_constrained_provider(provider):
        return constrained_acceleration_at(
            provider, q_arr, np.zeros_like(tau_arr), tau_arr
        )[0]
    bias_zero_v = np.asarray(
        provider.bias_forces(q_arr, np.zeros_like(tau_arr)), dtype=float
    )
    require(
        bias_zero_v.shape == tau_arr.shape,
        f"bias_forces(q, 0) must be {tau_arr.shape}; got {bias_zero_v.shape}",
        value=bias_zero_v.shape,
    )
    return _solve_mass(provider, q_arr, tau_arr - bias_zero_v)


def evaluate_ztcf_along_trajectory(
    provider: EquationsOfMotionProvider, q_traj: np.ndarray, v_traj: np.ndarray
) -> np.ndarray:
    """Evaluate the ZTCF acceleration pointwise at every sampled state.

    Maps :func:`ztcf_acceleration` over each ``(q_traj[t], v_traj[t])`` sample
    and stacks the results. The output row ``t`` is the *instantaneous* drift
    acceleration at measured sample ``t``.

    # AGENT-NOTE: This is a POINTWISE evaluation along an ALREADY-MEASURED
    # trajectory -- each row is the instantaneous zero-torque drift acceleration
    # at that measured state. It is NOT a forward integration of a zero-torque
    # system, and must not be "fixed" into one (epic task M7.3). The measured
    # trajectory is the input; the drift field sampled on it is the output.

    Args:
        provider: Backend exposing ``mass_matrix`` and ``bias_forces``.
        q_traj: Position history, shape ``(T, n)`` [rad].
        v_traj: Velocity history, shape ``(T, n)`` [rad/s].

    Returns:
        ZTCF accelerations, shape ``(T, n)`` [rad/s^2].

    Postcondition:
        Output shape equals ``q_traj``'s shape and every entry is finite.

    Raises:
        ValueError: If ``q_traj``/``v_traj`` are not 2-D, disagree in shape, or
            contain non-finite entries.
    """
    q_mat = np.asarray(q_traj, dtype=float)
    v_mat = np.asarray(v_traj, dtype=float)
    require(q_mat.ndim == 2, "q_traj must be 2-D (T, n)", value=q_mat.shape)
    require(v_mat.ndim == 2, "v_traj must be 2-D (T, n)", value=v_mat.shape)
    require(
        q_mat.shape[0] == v_mat.shape[0],
        "q_traj and v_traj must share sample count",
        value=(q_mat.shape, v_mat.shape),
    )
    require(
        check_finite(q_mat) and check_finite(v_mat),
        "q_traj and v_traj must contain only finite values",
    )

    out = np.empty_like(v_mat)
    for idx in range(q_mat.shape[0]):
        out[idx] = ztcf_acceleration(provider, q_mat[idx], v_mat[idx])
    return out


def drift_and_control_split(
    provider: EquationsOfMotionProvider,
    q: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the acceleration into its drift and control contributions.

    Because the equation of motion is affine in the control, the total
    acceleration ``solve(M, tau - bias(q, v))`` decomposes additively into:

    * the **drift** term ``f = solve(M(q), -bias(q, v))`` -- identical to
      :func:`ztcf_acceleration`; and
    * the **control** term ``solve(M(q), tau)``.

    Their sum is the actual acceleration under ``tau``, so this is the
    instantaneous ``qddot = f(x) + G(x) u`` decomposition at the measured state.

    For a ``ConstrainedEquationsOfMotionProvider`` (NSX-30) the reaction is
    re-solved by the KKT projector: ``drift`` is the constrained ZTCF and
    ``control`` is ``P_c tau``, which is allocation-invariant.

    # AGENT-NOTE: Pointwise / instantaneous decomposition at a single measured
    # state -- NOT a forward-integrated counterfactual. Do not turn this into a
    # time integration (epic task M7.3).

    Args:
        provider: Backend exposing ``mass_matrix`` and ``bias_forces``.
        q: Joint positions ``(n,)`` [rad].
        v: Joint velocities ``(n,)`` [rad/s].
        tau: Applied generalised control/torque ``(n,)`` [N*m].

    Returns:
        A ``(drift, control)`` tuple, each shape ``(n,)`` [rad/s^2], where
        ``drift`` is the ZTCF acceleration and ``control`` is ``M(q)^-1 tau``.

    Postcondition:
        ``drift + control`` equals ``solve(M(q), tau - bias(q, v))``.

    Raises:
        ValueError: If ``q``/``v``/``tau`` are empty, non-finite, or differ in
            length.
    """
    drift = ztcf_acceleration(provider, q, v)
    q_arr = _as_state_vector("q", q)
    tau_arr = _as_state_vector("tau", tau)
    if is_constrained_provider(provider):
        total, _ = constrained_acceleration_at(
            provider, q_arr, _as_state_vector("v", v), tau_arr
        )
        return drift, total - drift
    control = _solve_mass(provider, q_arr, tau_arr)
    return drift, control


def evaluate_ztcf_zvcf_on_canonical_trajectory(
    provider: EquationsOfMotionProvider,
    trajectory: CanonicalDynamicsTrajectory,
) -> ZtcfZvcfResult:
    """Evaluate pointwise ZTCF/ZVCF on canonical-v2 state samples.

    Args:
        provider: Backend exposing ``mass_matrix`` and ``bias_forces`` in the
            same canonical-v2 coordinates as ``trajectory.q``/``trajectory.v``.
        trajectory: Canonical-v2 state samples and optional controls.

    Returns:
        Pointwise accelerations and affine split arrays, all shape ``(T, nv)``.

    Postcondition:
        ``drift_acceleration`` equals ``ztcf_acceleration`` sample-by-sample.
    """
    require(
        isinstance(trajectory, CanonicalDynamicsTrajectory),
        "trajectory must be a CanonicalDynamicsTrajectory",
        value=type(trajectory).__name__,
    )
    tau = trajectory.controls_or_zeros()
    ztcf = np.empty_like(trajectory.v)
    zvcf = np.empty_like(trajectory.v)
    control_preserved = np.empty_like(trajectory.v)
    drift = np.empty_like(trajectory.v)
    control = np.empty_like(trajectory.v)

    for idx in range(trajectory.num_steps):
        q_i = trajectory.q[idx]
        v_i = trajectory.v[idx]
        tau_i = tau[idx]
        ztcf[idx] = ztcf_acceleration(provider, q_i, v_i)
        zvcf[idx] = zvcf_acceleration(provider, q_i, tau_i)
        control_preserved[idx] = zero_velocity_control_preserved_acceleration(
            provider, q_i, tau_i
        )
        drift[idx], control[idx] = drift_and_control_split(provider, q_i, v_i, tau_i)

    return ZtcfZvcfResult(
        t=trajectory.t,
        ztcf_acceleration=ztcf,
        zvcf_acceleration=zvcf,
        zero_velocity_control_preserved_acceleration=control_preserved,
        drift_acceleration=drift,
        control_acceleration=control,
        convention=trajectory.convention,
        frame=trajectory.frame,
        units=trajectory.units,
    )


def _validate_path(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a filesystem string after basic DbC validation."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be str or os.PathLike, got {type(path).__name__}")
    path_str = os.fspath(path)
    require(bool(path_str.strip()), "path must be a non-empty filesystem path")
    return path_str


def _write_scalar_meta(handle: Any, meta: Mapping[str, object]) -> None:
    """Persist scalar metadata as root attributes using the CC-4 meta prefix."""
    for key, value in meta.items():
        if isinstance(value, (str, bool, int, float)):
            handle.attrs[f"meta_{key}"] = value


def persist_ztcf_zvcf_analysis(
    trajectory: CanonicalDynamicsTrajectory,
    result: ZtcfZvcfResult,
    path: str | os.PathLike[str],
    *,
    backend: str,
) -> None:
    """Persist canonical-v2 ZTCF/ZVCF arrays into a CC-4-style HDF5 file.

    The file uses the shared CC-4 root attributes and required ``t``/``q``/``v``
    datasets, then adds the analysis datasets ``ztcf_acceleration``,
    ``zvcf_acceleration``, ``zero_velocity_control_preserved_acceleration``,
    ``drift_acceleration``, and ``control_acceleration``. It is intentionally
    an analysis artifact rather than a forward rollout trace.
    """
    require(
        isinstance(trajectory, CanonicalDynamicsTrajectory),
        "trajectory must be a CanonicalDynamicsTrajectory",
        value=type(trajectory).__name__,
    )
    require(
        isinstance(result, ZtcfZvcfResult),
        "result must be a ZtcfZvcfResult",
        value=type(result).__name__,
    )
    require(
        bool(backend.strip()),
        "backend must be a non-empty backend identifier",
        value=backend,
    )
    require(
        result.t.shape == trajectory.t.shape
        and result.ztcf_acceleration.shape == trajectory.v.shape,
        "result must match trajectory sample count and tangent dimension",
        value=(result.t.shape, result.ztcf_acceleration.shape, trajectory.v.shape),
    )
    path_str = _validate_path(path)
    import h5py

    with h5py.File(path_str, "w") as handle:
        handle.attrs["schema_version"] = _ANALYSIS_SCHEMA_VERSION
        handle.attrs["backend"] = backend
        handle.attrs["dt"] = (
            float(np.median(np.diff(trajectory.t))) if trajectory.t.size > 1 else 0.0
        )
        handle.attrs["kind"] = "ztcf_zvcf_analysis"
        handle.attrs["convention"] = trajectory.convention
        handle.attrs["frame"] = trajectory.frame
        handle.attrs["units"] = trajectory.units
        _write_scalar_meta(handle, trajectory.meta or {})

        handle.create_dataset("t", data=trajectory.t)
        handle.create_dataset("q", data=trajectory.q)
        handle.create_dataset("v", data=trajectory.v)
        handle.create_dataset("u", data=trajectory.controls_or_zeros())
        handle.create_dataset("ztcf_acceleration", data=result.ztcf_acceleration)
        handle.create_dataset("zvcf_acceleration", data=result.zvcf_acceleration)
        handle.create_dataset(
            "zero_velocity_control_preserved_acceleration",
            data=result.zero_velocity_control_preserved_acceleration,
        )
        handle.create_dataset("drift_acceleration", data=result.drift_acceleration)
        handle.create_dataset("control_acceleration", data=result.control_acceleration)


# ADR-0062 (#16152 P1): versioned ids, capabilities, ``zvcf/2 = H B tau``.


class CounterfactualId(str, Enum):
    """ADR-0062 D2 identifier carried by every persisted counterfactual array."""

    ZTCF_V1 = "ztcf/1"
    ZVCF_V2 = "zvcf/2"
    ZVBL_V1 = "zvbl/1"
    ZVCP_V1 = "zvcp/1"
    ZVCF_V1_LEGACY = "zvcf/1"

    @property
    def writable(self) -> bool:
        """Whether new code may write this identifier (``zvcf/1`` is read-only)."""
        return self is not CounterfactualId.ZVCF_V1_LEGACY


def read_counterfactual_id(tag: str | None) -> CounterfactualId:
    """Resolve a persisted tag; an untagged legacy array reads as ``zvcf/1``.

    Never reads an untagged array as ``zvcf/2`` (ADR-0062 D2). Raises
    ``ValueError`` for an unknown tag.
    """
    if tag is None:
        return CounterfactualId.ZVCF_V1_LEGACY
    try:
        return CounterfactualId(tag)
    except ValueError as exc:
        raise ValueError(f"unknown counterfactual identifier {tag!r}") from exc


class AdapterCapability(str, Enum):
    """ADR-0062 D5: exactly one capability per adapter model configuration."""

    DIRECT_OPERATOR = "direct_operator"
    SAME_BRANCH = "same_branch"
    UNSUPPORTED = "unsupported"


class UnsupportedCounterfactualError(TypeError):
    """An adapter cannot certify the requested counterfactual; never a fallback."""


def require_counterfactual_capability(
    capability: AdapterCapability, *, sub_components: bool = False
) -> None:
    """Fail closed unless ``capability`` can certify the request (D5).

    ``unsupported`` never yields a value; only ``direct_operator`` may publish
    the D3/D4 sub-components beyond the ZTCF and ZVCF totals.
    """
    if capability is AdapterCapability.UNSUPPORTED:
        raise UnsupportedCounterfactualError(
            "adapter declares 'unsupported': no zvcf/1, M^-1 tau or zero fallback"
        )
    if sub_components and capability is not AdapterCapability.DIRECT_OPERATOR:
        raise UnsupportedCounterfactualError(
            f"sub-components need 'direct_operator', adapter is {capability.value!r}"
        )


_FORCE_TERMS = ("gravity", "coriolis", "elastic", "damping", "preload")
DRIFT_COMPONENTS = (*_FORCE_TERMS, "baumgarte", "constraint_curvature")
_CLOSURE_TERMS = ("constraint_curvature", "baumgarte", "baumgarte_static")


@dataclass(frozen=True)
class AffinePlantState:
    """Direct-operator plant terms at one state ``(q, v)`` (ADR-0062 D1).

    Force terms are generalised vectors as they appear on the left of
    ``M a + C v + g + k + D v - p = B tau + J^T lambda``: ``gravity`` is
    ``g(q)``, ``coriolis`` is ``C(q, v) v``, ``elastic`` is ``k(q)``,
    ``damping`` is ``D v`` and ``preload`` is ``p``. Closure terms are
    ``constraint_curvature`` (``Jdot v``), ``baumgarte`` (``beta(q, v)``) and
    ``baumgarte_static`` (``beta(q, 0)``). Omitted terms are zero.

    Preconditions (``ValueError``): ``mass`` finite square ``(n, n)``,
    ``actuation`` ``(n, n_act)``, force terms ``(n,)``, jacobian ``(m, n)``
    and closure terms ``(m,)``, all finite. ``C v``, ``D v`` and ``Jdot v``
    must vanish at ``v = 0`` (they are omitted from the static baseline).
    """

    mass: Any
    actuation: Any
    gravity: Any = None
    coriolis: Any = None
    elastic: Any = None
    damping: Any = None
    preload: Any = None
    constraint_jacobian: Any = None
    constraint_curvature: Any = None
    baumgarte: Any = None
    baumgarte_static: Any = None

    def __post_init__(self) -> None:
        """Normalise every term to a finite read-only array of checked shape."""
        mass = self._freeze("mass", self.mass, None)
        n = mass.shape[0] if mass.ndim else 0
        require(mass.shape == (n, n), "mass must be square (n, n)", mass.shape)
        act = np.asarray(self.actuation, dtype=float)
        require(act.ndim == 2 and act.shape[0] == n, "actuation must be (n, k)", n)
        self._freeze("actuation", act, act.shape)
        for name in _FORCE_TERMS:
            self._freeze(name, getattr(self, name), (n,))
        jac = self.constraint_jacobian
        m = 0 if jac is None else np.asarray(jac).reshape(-1, n).shape[0]
        self._freeze("constraint_jacobian", jac, (m, n))
        for name in _CLOSURE_TERMS:
            self._freeze(name, getattr(self, name), (m,))

    def _freeze(self, name: str, value: Any, shape: tuple[int, ...] | None) -> Any:
        """Store ``value`` (zeros if ``None``) as a finite read-only array."""
        arr = np.zeros(shape or ()) if value is None else np.array(value, dtype=float)
        require(shape in (None, arr.shape), f"{name} must be {shape}", arr.shape)
        require(check_finite(arr), f"{name} must be finite", value=arr)
        arr.flags.writeable = False
        object.__setattr__(self, name, arr)
        return arr


@dataclass(frozen=True)
class AffineCounterfactuals:
    """Canonical pointwise split at one state (ADR-0062 D2-D4).

    Postconditions (checked by :func:`affine_counterfactuals`):
    ``ztcf + zvcf == full``, ``zvbl + zvcf == zvcp``, the ``drift`` values sum
    to ``ztcf`` and ``per_actuator`` columns sum to ``zvcf``. Per-actuator
    columns are allocation-dependent under redundant closure actuation
    (``FAMILY_DEPENDENT``); only the totals are invariant.
    """

    ztcf: Any
    zvcf: Any
    zvbl: Any
    zvcp: Any
    full: Any
    drift: Mapping[str, Any]
    per_actuator: Any

    @property
    def tags(self) -> dict[str, CounterfactualId]:
        """The ADR-0062 identifier of each canonical array."""
        return {
            "ztcf": CounterfactualId.ZTCF_V1,
            "zvcf": CounterfactualId.ZVCF_V2,
            "zvbl": CounterfactualId.ZVBL_V1,
            "zvcp": CounterfactualId.ZVCP_V1,
        }


def affine_counterfactuals(
    plant: AffinePlantState, tau: np.ndarray
) -> AffineCounterfactuals:
    """Evaluate ``ztcf/1``, ``zvcf/2``, ``zvbl/1`` and ``zvcp/1`` (ADR-0062).

    ``zvcf/2 = H B tau``; every passive, velocity, Baumgarte and curvature
    term lives only in ZTCF, booked per :data:`DRIFT_COMPONENTS` through the
    same ``H``. ``full`` is re-solved independently by the KKT projector and
    the affine identity is asserted against it.

    Preconditions (``ValueError``): ``tau`` finite with length ``n_act``.
    Postconditions: see :class:`AffineCounterfactuals`.
    """
    tau_arr = np.asarray(tau, dtype=float).reshape(-1)
    n_act = plant.actuation.shape[1]
    require(tau_arr.shape == (n_act,), f"tau must have shape ({n_act},)", tau_arr)
    require(check_finite(tau_arr), "tau must be finite", value=tau_arr)
    h_op, g_op = constraint_operators(plant.mass, plant.constraint_jacobian)
    drift = {
        "gravity": h_op @ -plant.gravity,
        "coriolis": h_op @ -plant.coriolis,
        "elastic": h_op @ -plant.elastic,
        "damping": h_op @ -plant.damping,
        "preload": h_op @ plant.preload,
        "baumgarte": -g_op @ plant.baumgarte,
        "constraint_curvature": -g_op @ plant.constraint_curvature,
    }
    per_actuator = (h_op @ plant.actuation) * tau_arr
    zvcf = per_actuator.sum(axis=1)
    ztcf = np.sum(list(drift.values()), axis=0)
    static_force = plant.preload - plant.gravity - plant.elastic
    zvbl = h_op @ static_force - g_op @ plant.baumgarte_static
    bias = plant.gravity + plant.coriolis + plant.elastic + plant.damping
    full, _ = constrained_acceleration(
        plant.mass,
        bias - plant.preload,
        plant.actuation @ tau_arr,
        plant.constraint_jacobian,
        plant.constraint_curvature + plant.baumgarte,
    )
    err = float(np.max(np.abs(ztcf + zvcf - full)))
    scale = 1e-9 * (1.0 + float(np.max(np.abs(full))))
    ensure(err <= scale, f"a_ZTCF + a_ZVCF != a_full by {err:.3e}", value=err)
    zvcp = zvbl + zvcf
    return AffineCounterfactuals(ztcf, zvcf, zvbl, zvcp, full, drift, per_actuator)
