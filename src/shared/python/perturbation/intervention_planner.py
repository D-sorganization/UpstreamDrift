"""Null-space constrained torque intervention planner (#16159 P1).

Minimum-change inversion of a linearized delivery model around a qualified
anchor: ``min ||delta||`` subject to ``J delta = target`` and ``B^T delta = 0``,
where ``B`` spans the ``#12593`` null-space directions of the motion features the
intervention must preserve. Every coefficient carries its unit and swing phase;
an unreachable or over-bound target is reported, never silently clipped, and a
plan is only accepted after native simulator replay clears both tolerances.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

INTERVENTION_PLANNER_ID = "torque-intervention-planner/v1"

PlanStatus = Literal["reachable", "unreachable", "infeasible"]

_ORTHONORMAL_TOL = 1e-8
_RANK_RTOL = 1e-12


def _finite_array(
    values: object, name: str, ndim: int, length: int | None = None
) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != ndim or (length is not None and array.shape[0] != length):
        raise ValueError(f"{name} must be a {ndim}-D array of the pinned shape")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class CoefficientAxis:
    """One phase-local torque coefficient: name, unit and swing phase."""

    name: str
    unit: str
    swing_phase: str

    def __post_init__(self) -> None:
        for field in ("name", "unit", "swing_phase"):
            value = getattr(self, field)
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(f"axis {field} must be a stripped non-empty string")


@dataclass(frozen=True)
class CoefficientChange:
    """One planned coefficient change with the units and phase it is applied in."""

    name: str
    delta: float
    unit: str
    swing_phase: str


@dataclass(frozen=True)
class InterventionPlan:
    """Outcome of one constrained inversion; a proposal until replayed.

    ``status`` is ``"reachable"`` when the target lies in the attainable delivery
    subspace within every torque bound, ``"unreachable"`` when it cannot be
    produced, and ``"infeasible"`` when it can but only beyond a bound. The
    changes are minimum-norm either way, so a blocked plan still reports its ask
    and its leakage.
    """

    status: PlanStatus
    changes: tuple[CoefficientChange, ...]
    achieved_delivery: tuple[float, ...]
    delivery_residual: float
    preserved_leakage: float
    detail: str | None


def _preserved_complement(basis: np.ndarray, n_coeff: int) -> np.ndarray:
    """Orthonormal basis ``Z`` of the complement of ``span(B)``."""
    if basis.shape[1] == 0:
        return np.eye(n_coeff)
    _, singular, vt = np.linalg.svd(basis.T, full_matrices=True)
    rank = int((singular > _RANK_RTOL * max(float(singular[0]), 1.0)).sum())
    return vt[rank:].T


def plan_torque_intervention(
    *,
    axes: Sequence[CoefficientAxis],
    delivery_jacobian: ArrayLike,
    preservation_basis: ArrayLike,
    target_delivery: Sequence[float],
    torque_bounds: Sequence[float],
    tolerance: float = 1e-9,
) -> InterventionPlan:
    """Minimum-change constrained inversion around the qualified anchor.

    Args:
        axes: Per-coefficient name, unit and swing phase (defines the order).
        delivery_jacobian: ``J`` ``(n_delivery, n_coeff)`` at the anchor.
        preservation_basis: ``B`` ``(n_coeff, k)`` orthonormal preserved features.
        target_delivery: Requested delivery-state change ``(n_delivery,)``.
        torque_bounds: Per-coefficient absolute torque authority ``(n_coeff,)``.
        tolerance: Delivery-space acceptance tolerance, strictly positive.

    Raises:
        TypeError: A sequence argument is not a sequence.
        ValueError: Shape mismatch, non-finite entry, non-orthonormal basis,
            non-positive bound or non-positive tolerance.

    Postconditions: ``B^T delta = 0``, the change is minimum-norm among all
    changes meeting both constraints, and ``status == "reachable"`` implies the
    achieved delivery matches the target within ``tolerance``.
    """
    if not isinstance(axes, Sequence) or isinstance(axes, (str, bytes)):
        raise TypeError("axes must be a sequence of CoefficientAxis")
    if any(not isinstance(axis, CoefficientAxis) for axis in axes):
        raise TypeError("axes must contain CoefficientAxis")
    jacobian = _finite_array(delivery_jacobian, "delivery_jacobian", 2)
    n_coeff = jacobian.shape[1]
    if len(axes) != n_coeff:
        raise ValueError(f"axes must bind every delivery_jacobian column ({n_coeff})")
    basis = _finite_array(preservation_basis, "preservation_basis", 2, n_coeff)
    gram = basis.T @ basis
    if not np.allclose(gram, np.eye(basis.shape[1]), atol=_ORTHONORMAL_TOL, rtol=0.0):
        raise ValueError("preservation_basis columns must be orthonormal")
    target = _finite_array(target_delivery, "target_delivery", 1, jacobian.shape[0])
    bounds = _finite_array(torque_bounds, "torque_bounds", 1, n_coeff)
    if np.any(bounds <= 0.0):
        raise ValueError("torque_bounds must be strictly positive")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("tolerance must be a number")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive")

    free = _preserved_complement(basis, n_coeff)
    reduced = jacobian @ free
    solution, _, _, _ = np.linalg.lstsq(reduced, target, rcond=_RANK_RTOL)
    delta = free @ solution
    achieved = jacobian @ delta
    residual = float(np.linalg.norm(achieved - target))
    leakage = float(np.linalg.norm(basis.T @ delta))
    changes = tuple(
        CoefficientChange(axis.name, float(delta[index]), axis.unit, axis.swing_phase)
        for index, axis in enumerate(axes)
    )

    over = np.flatnonzero(np.abs(delta) > bounds)
    status: PlanStatus
    detail: str | None
    if residual > tolerance:
        status = "unreachable"
        detail = (
            "target is outside the attainable delivery subspace "
            f"(residual={residual:.6g} > tolerance={tolerance:.6g})"
        )
    elif over.size:
        index = int(over[0])
        status = "infeasible"
        detail = (
            f"coefficient {axes[index].name!r} needs |delta|={abs(delta[index]):.6g}"
            f" {axes[index].unit} > bound={bounds[index]:.6g}"
        )
    else:
        status, detail = "reachable", None
    return InterventionPlan(
        status=status,
        changes=changes,
        achieved_delivery=tuple(float(value) for value in achieved),
        delivery_residual=residual,
        preserved_leakage=leakage,
        detail=detail,
    )


def accept_after_native_replay(
    plan: InterventionPlan,
    *,
    replay_delivery_residual: float,
    replay_feasible: bool,
    tolerance: float = 1e-9,
) -> bool:
    """Accept only when native replay clears target and feasibility tolerances.

    Raises ValueError for a non-reachable plan or a non-finite replay residual.
    """
    if not isinstance(plan, InterventionPlan):
        raise TypeError("plan must be an InterventionPlan")
    if plan.status != "reachable":
        raise ValueError(f"only a reachable plan can be accepted, got {plan.status!r}")
    if (
        isinstance(replay_delivery_residual, bool)
        or not isinstance(replay_delivery_residual, (int, float))
        or not np.isfinite(replay_delivery_residual)
        or replay_delivery_residual < 0.0
    ):
        raise ValueError("replay_delivery_residual must be finite and non-negative")
    if type(replay_feasible) is not bool:
        raise TypeError("replay_feasible must be bool")
    return bool(replay_feasible and replay_delivery_residual <= tolerance)
