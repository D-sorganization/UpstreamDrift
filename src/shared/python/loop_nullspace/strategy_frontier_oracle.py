"""Solver-free Pareto oracle for the null-space strategy frontier (#14917, slice 2).

An independent reference for strategy fronts, deliberately sharing no code with
the epsilon-constraint solver in :mod:`~.pareto` that it is meant to audit:

* :func:`admitted_points` drops every infeasible or abstained point, so a
  candidate that failed admission can never reach a front;
* :func:`nondominated_front` returns the exact non-dominated set (every
  objective minimised), ordered by objective vector then label, so the front
  does not depend on input order;
* :func:`check_relaxation_monotone` checks the feasible-set inclusion property:
  relaxing a constraint can only enlarge the admitted set, so every point on
  the tight front must be weakly dominated by some point on the relaxed front.

Preconditions fail closed: objective values that are ``bool``, NaN or infinite
are rejected *before* conversion to ``float``, labels must be unique and all
objective vectors must share one dimension.

Non-claims: the oracle checks set-theoretic front properties of the points it
is given. It does not certify that a point is physically feasible, that the
admission decision was correct, or that a front ranks real athlete strategies.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

__all__ = [
    "FrontierOracleError",
    "FrontierPoint",
    "RelaxationCheck",
    "admitted_points",
    "check_relaxation_monotone",
    "nondominated_front",
    "require_relaxation_monotone",
]


class FrontierOracleError(ValueError):
    """A front property the oracle checks was violated."""


def _finite_real(value: object, name: str) -> float:
    """Return ``value`` as a finite ``float``; reject bool, non-real, NaN and inf.

    An integer too large for a ``float`` makes ``float()`` raise
    ``OverflowError``; it is re-raised as ``ValueError`` so every non-finite
    input fails closed with the same exception type.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got an out-of-range value") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _finite_objective(value: object) -> float:
    """Return ``value`` as ``float``; reject bool, non-real, NaN and inf first."""
    return _finite_real(value, "objectives")


@dataclass(frozen=True)
class FrontierPoint:
    """One evaluated strategy: a unique label and minimised objective values.

    ``feasible`` is the admission verdict and ``abstained`` marks an evaluator
    that declined to report (for example near grazing or a rank change).
    Postcondition: ``objectives`` is a non-empty tuple of finite ``float``.
    """

    label: str
    objectives: tuple[float, ...]
    feasible: bool = True
    abstained: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label must be a non-empty string")
        if not isinstance(self.objectives, tuple) or not self.objectives:
            raise ValueError("objectives must be a non-empty tuple")
        for name in ("feasible", "abstained"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        values = tuple(_finite_objective(v) for v in self.objectives)
        object.__setattr__(self, "objectives", values)

    @property
    def admitted(self) -> bool:
        """True when the point is feasible and its evaluator did not abstain."""
        return self.feasible and not self.abstained


@dataclass(frozen=True)
class RelaxationCheck:
    """Result of :func:`check_relaxation_monotone`.

    ``violations`` lists, in tight-front order, the labels of tight-front
    points that no relaxed-front point weakly dominates within ``atol``.
    """

    holds: bool
    violations: tuple[str, ...]
    tight_front: tuple[FrontierPoint, ...]
    relaxed_front: tuple[FrontierPoint, ...]


def _validated(points: Iterable[FrontierPoint]) -> tuple[FrontierPoint, ...]:
    pts = tuple(points)
    for p in pts:
        if not isinstance(p, FrontierPoint):
            raise TypeError(f"expected FrontierPoint, got {type(p).__name__}")
    labels = [p.label for p in pts]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate strategy labels in one point set")
    if len({len(p.objectives) for p in pts}) > 1:
        raise ValueError("all points must share one objective dimension")
    return pts


def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """Strict Pareto dominance for minimisation."""
    return all(x <= y for x, y in zip(a, b, strict=True)) and tuple(a) != tuple(b)


def _covers(a: Sequence[float], b: Sequence[float], atol: float) -> bool:
    """Weak dominance of ``b`` by ``a`` within an absolute tolerance."""
    return all(x <= y + atol for x, y in zip(a, b, strict=True))


def admitted_points(points: Iterable[FrontierPoint]) -> tuple[FrontierPoint, ...]:
    """Return the feasible, non-abstained points in input order."""
    return tuple(p for p in _validated(points) if p.admitted)


def nondominated_front(points: Iterable[FrontierPoint]) -> tuple[FrontierPoint, ...]:
    """Return the admitted non-dominated points sorted by (objectives, label).

    Points with identical objective vectors do not dominate each other, so
    every one of them stays on the front; the label breaks the tie in order.
    """
    pool = admitted_points(points)
    front = [
        p for p in pool if not any(_dominates(q.objectives, p.objectives) for q in pool)
    ]
    return tuple(sorted(front, key=lambda p: (p.objectives, p.label)))


def _validated_atol(atol: object) -> float:
    tol = _finite_real(atol, "atol")
    if tol < 0:
        raise ValueError(f"atol must be finite and non-negative, got {atol!r}")
    return tol


def check_relaxation_monotone(
    tight: Iterable[FrontierPoint],
    relaxed: Iterable[FrontierPoint],
    *,
    atol: float = 0.0,
) -> RelaxationCheck:
    """Check that the relaxed front is nowhere worse than the tight front.

    Every tight-front point must be weakly dominated, within ``atol``, by a
    relaxed-front point. ``atol`` declares solver noise only; it defaults to an
    exact comparison. An empty tight front holds against any relaxed set.
    """
    tol = _validated_atol(atol)
    tight_pts, relaxed_pts = _validated(tight), _validated(relaxed)
    if len({len(p.objectives) for p in tight_pts + relaxed_pts}) > 1:
        raise ValueError("tight and relaxed points must share one objective dimension")
    tight_front = nondominated_front(tight_pts)
    relaxed_front = nondominated_front(relaxed_pts)
    violations = tuple(
        t.label
        for t in tight_front
        if not any(_covers(r.objectives, t.objectives, tol) for r in relaxed_front)
    )
    return RelaxationCheck(not violations, violations, tight_front, relaxed_front)


def require_relaxation_monotone(
    tight: Iterable[FrontierPoint],
    relaxed: Iterable[FrontierPoint],
    *,
    atol: float = 0.0,
) -> RelaxationCheck:
    """Like :func:`check_relaxation_monotone` but raise when the property fails."""
    report = check_relaxation_monotone(tight, relaxed, atol=atol)
    if not report.holds:
        raise FrontierOracleError(
            f"relaxing the constraint made the front worse at {list(report.violations)!r}"
        )
    return report
