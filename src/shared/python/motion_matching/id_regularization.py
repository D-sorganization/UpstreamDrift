"""Optional capacity metric for the actuated affine inverse (#18079)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from src.shared.python.loop_nullspace.capacity import (
    CapacitySubject,
    CapacityVector,
    capacity_for,
)

if TYPE_CHECKING:
    from src.shared.python.motion_matching.full_body_forward_dynamics import (
        FullBodySimulator,
    )

Array = NDArray[np.float64]
MIN_SINGULAR_VALUE = 1e-2


@dataclass(frozen=True)
class IDOptions:
    """Supply a registry subject or a posture- and rate-dependent capacity model."""

    subject: CapacitySubject | None = None
    capacity_provider: Callable[[Array, Array], CapacityVector] | None = None
    projection: str = "euclidean"
    damping: float = 1e-6
    rcond: float = 1e-12

    def __post_init__(self) -> None:
        for value in (self.damping, self.rcond):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    "Damping and relative cutoff must be finite and positive"
                )
        if self.rcond >= 1 or self.projection not in ("euclidean", "mass"):
            raise ValueError("Expected rcond < 1 and euclidean or mass projection")
        if self.subject is not None and not isinstance(self.subject, CapacitySubject):
            raise TypeError("Expected a CapacitySubject")
        if self.capacity_provider is not None and (
            not callable(self.capacity_provider) or self.subject is not None
        ):
            raise ValueError("Specify one capacity source")


class InverseDynamicsPolicy:
    """Default to the historical inverse without loading capacities or a mass metric."""

    _id_options: IDOptions | None = None

    @property
    def id_regularization(self) -> str:
        """Return the active inverse mode for simulation metadata."""
        return "legacy" if self._id_options is None else "capacity_weighted"

    def configure_inverse_dynamics(
        self, *, id_regularization: str = "legacy", options: IDOptions | None = None
    ) -> None:
        """Select the inverse for subsequent calls. Invalid settings leave it unchanged."""
        if id_regularization == "legacy" and options is None:
            self._id_options = None
        elif id_regularization == "capacity_weighted" and isinstance(
            options, IDOptions
        ):
            if options.subject is None and options.capacity_provider is None:
                raise ValueError(
                    "Weighted inverse requires subject or capacity provider"
                )
            self._id_options = options
        else:
            raise ValueError("Expected legacy or capacity_weighted with IDOptions")


def _factor(options: IDOptions, mass: Array | None, n: int) -> Array:
    if options.projection == "euclidean":
        return np.eye(n)
    if mass is None or mass.shape != (n, n) or not np.isfinite(mass).all():
        raise ValueError("Expected finite symmetric actuated mass matrix")
    scale = float(np.max(np.abs(mass)))
    if scale == 0.0:
        raise ValueError("Singular mass matrix")
    if not np.allclose(mass, mass.T, rtol=1e-12, atol=1e-12 * scale):
        raise ValueError("Expected finite symmetric actuated mass matrix")
    if np.linalg.matrix_rank(mass, hermitian=True) < n:
        raise ValueError("Singular mass matrix")
    try:
        return np.asarray(np.linalg.cholesky(mass).T, dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Expected positive definite mass matrix") from exc


def solve_weighted(
    response: Array,
    delta: Array,
    scale: Array,
    options: IDOptions,
    mass: Array | None = None,
) -> tuple[Array, Array]:
    """Return damped actuator torques and the exact retained-space projection of delta.

    All arguments are in actuated spec order. Mass is the actuated inertia block.
    The undamped projected acceleration increment excludes the affine bias.
    """
    n = delta.size
    if (
        not n
        or delta.shape != (n,)
        or response.shape != (n, n)
        or scale.shape != (n,)
        or not all(np.isfinite(x).all() for x in (response, delta, scale))
        or np.any(scale <= 0)
    ):
        raise ValueError("Expected finite square response, vector and positive scales")
    r = _factor(options, mass, n)
    u, s, vt = np.linalg.svd((r @ response) * scale, full_matrices=False)
    cutoff = options.rcond * s[0]
    keep = s > cutoff
    basis = u[:, keep]
    coords = basis.T @ (r @ delta)
    sigma = s[keep]
    gain = sigma / (sigma**2 + options.damping**2)
    if cutoff > 0:
        # Ease the damped gain out at the numerical weld-nullspace boundary.
        t = (np.minimum(sigma, 2 * cutoff) - cutoff) / cutoff
        gain *= t * t * (3 - 2 * t)
    tau = scale * (vt[keep].T @ (gain * coords))
    projected = np.linalg.solve(r, basis @ coords)
    if not np.isfinite(tau).all() or not np.isfinite(projected).all():
        raise FloatingPointError("Nonfinite weighted inverse")
    return tau, np.asarray(projected, dtype=np.float64)


@lru_cache(maxsize=16)
def _registry(
    names: tuple[str, ...], subject: CapacitySubject, active: tuple[str, ...]
) -> CapacityVector:
    return capacity_for(names, subject, actuated=active)


def _scales(sim: FullBodySimulator, options: IDOptions, q: Array, v: Array) -> Array:
    from src.shared.python.loop_nullspace.allocation import torque_scale_from_capacity

    names = tuple(sim.names[i] for i in sim.actuated)
    if options.capacity_provider is not None:
        cap = options.capacity_provider(q.copy(), v.copy())
    else:
        assert options.subject is not None
        cap = _registry(sim.names, options.subject, names)
    if not isinstance(cap, CapacityVector):
        raise TypeError("Expected a CapacityVector")
    if (
        cap.actuated_names != names
        or cap.coordinate_order != sim.names
        or cap.actuated_indices != tuple(sim.actuated)
    ):
        raise ValueError("Capacity order must match actuated coordinates")
    for limit in (cap.tau_max_negative_nm, cap.tau_max_positive_nm):
        if (
            limit.shape != (len(names),)
            or not np.isfinite(limit).all()
            or np.any(limit <= 0)
        ):
            raise ValueError("Capacity magnitudes must be positive finite vectors")
    return torque_scale_from_capacity(cap)


def _actuated_mass(sim: FullBodySimulator, q: Array) -> Array:
    adapter = sim.adapter
    if hasattr(adapter, "affine_dynamics"):
        if not hasattr(adapter, "mass_matrix"):
            raise ValueError(
                "Mass projection requires adapter.mass_matrix(q) in spec order"
            )
        mass = np.asarray(adapter.mass_matrix(q), dtype=float)
        indices = sim.actuated
    else:
        # affine_dynamics has just positioned the native plant at q.
        mass, _, _ = sim._mass_and_weld()
        indices = sim.dof_indices[sim.actuated]
    if mass.shape != (sim.nv, sim.nv):
        raise ValueError("Mass matrix must cover the whole plant")
    return mass[np.ix_(indices, indices)]


def inverse_torques(sim: FullBodySimulator, q: Array, v: Array, target: Array) -> Array:
    """Solve the affine response in spec order with zero root and passive efforts."""
    affine, offset = sim.affine_dynamics(q, v)
    rows = sim.actuated
    tau = np.zeros(sim.nv)
    options = sim._id_options
    if options is None:
        u, sv, vt = np.linalg.svd(affine[rows], full_matrices=False)
        keep = sv > MIN_SINGULAR_VALUE
        inverse = (vt[keep].T / sv[keep]) @ u[:, keep].T
        tau[rows] = inverse @ (target - offset[rows])
    else:
        mass = _actuated_mass(sim, q) if options.projection == "mass" else None
        scales = _scales(sim, options, q, v)
        tau[rows], _ = solve_weighted(
            affine[rows], target - offset[rows], scales, options, mass
        )
    return tau
