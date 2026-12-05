"""Bounded least-squares objectives with explicit projected equality rows."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize

Array: TypeAlias = NDArray[np.float64]


class _EvaluationBudgetExceeded(Exception):
    """Stop before evaluating an additional physical residual."""


@dataclass(frozen=True)
class EqualityLeastSquaresOptions:
    """Equality rows, projection, budgets, tolerance and optional variable scales.

    Construction rejects a non-finite or rank-deficient projection, a negative or
    non-int equality start, non-positive int budgets and a non-positive tolerance.
    """

    equality_start: int
    projection: Array
    max_iterations: int
    max_evaluations: int
    constraint_tolerance: float = 1e-8
    variable_scales: Array | None = None

    def __post_init__(self) -> None:
        p = np.array(self.projection, dtype=float, copy=True)
        if (
            p.ndim != 2
            or not 0 < p.shape[0] <= p.shape[1]
            or not np.isfinite(p).all()
            or np.linalg.matrix_rank(p) != p.shape[0]
        ):
            raise ValueError("Invalid or rank-deficient equality projection")
        equality_start = self.equality_start
        constraint_tolerance = self.constraint_tolerance
        if (
            isinstance(equality_start, bool)
            or not isinstance(equality_start, int)
            or equality_start < 0
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v <= 0
                for v in (self.max_iterations, self.max_evaluations)
            )
            or not np.isfinite(constraint_tolerance)
            or constraint_tolerance <= 0
        ):
            raise ValueError("Invalid equality location, budget or tolerance")
        object.__setattr__(self, "projection", p)


class _EqualityCallbacks(NamedTuple):
    """Callbacks sharing one budgeted residual/Jacobian evaluation cache."""

    objective: Callable[[Array], float]
    gradient: Callable[[Array], Array]
    constraint: Callable[[Array], Array]
    constraint_jacobian: Callable[[Array], Array]
    fallback: Callable[[], OptimizeResult]
    evaluations: Callable[[], int]


def _validated_bounds(
    initial: Array, lower: Array, upper: Array
) -> tuple[Array, Array, Array]:
    x0, lo, hi = (np.array(v, dtype=float, copy=True) for v in (initial, lower, upper))
    if (
        x0.ndim != 1
        or not x0.size
        or lo.shape != x0.shape
        or hi.shape != x0.shape
        or not all(np.isfinite(v).all() for v in (x0, lo, hi))
        or np.any(lo >= hi)
        or np.any(x0 < lo)
        or np.any(x0 > hi)
    ):
        raise ValueError("Invalid bounded initial variables")
    return x0, lo, hi


def _variable_scaling(
    x0: Array, lo: Array, hi: Array, variable_scales: Array | None
) -> tuple[Array, Array, tuple[Array, Array, Array]]:
    """Return scale, offset and scaled (initial, lower, upper) for x=offset+scale*y."""
    scale = (
        np.ones_like(x0)
        if variable_scales is None
        else np.array(variable_scales, dtype=float, copy=True)
    )
    if scale.shape != x0.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid positive finite variable scales")
    offset = np.zeros_like(x0) if variable_scales is None else x0.copy()
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled_initial = (x0 - offset) / scale
        scaled_lower, scaled_upper = (lo - offset) / scale, (hi - offset) / scale
    if not all(
        np.isfinite(v).all() for v in (scaled_initial, scaled_lower, scaled_upper)
    ):
        raise ValueError("Unrepresentable bounds for variable scales")
    return scale, offset, (scaled_initial, scaled_lower, scaled_upper)


def _equality_callbacks(
    residual: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    x0: Array,
    options: EqualityLeastSquaresOptions,
) -> _EqualityCallbacks:
    """Build shared-cache callbacks that track the best evaluated fallback point."""
    p, equality_start = options.projection, options.equality_start
    max_evaluations = options.max_evaluations
    constraint_tolerance = options.constraint_tolerance
    end = equality_start + p.shape[1]
    cache_key: bytes | None = None
    cache_r: Array = np.empty(0)
    cache_j: Array | None = None
    count = 0
    best_x = x0.copy()
    best_cost = float("inf")
    best_score = (True, float("inf"))

    def objective_rows(value: Array) -> Array:
        return np.concatenate((value[:equality_start], value[end:]), axis=0)

    def evaluate(x: Array) -> Array:
        nonlocal cache_key, cache_r, cache_j, count, best_x, best_cost, best_score
        key = x.tobytes()
        if key != cache_key:
            if count >= max_evaluations:
                raise _EvaluationBudgetExceeded
            value = np.array(residual(x.copy()), dtype=float, copy=True)
            count += 1
            if (
                value.ndim != 1
                or value.size <= p.shape[1]
                or end > value.size
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid finite residual or equality row range")
            cost = float(objective_rows(value) @ objective_rows(value))
            violation = float(np.linalg.norm(p @ value[equality_start:end], ord=np.inf))
            score = (
                violation > constraint_tolerance,
                violation if violation > constraint_tolerance else cost,
            )
            if score < best_score:
                best_x, best_cost, best_score = x.copy(), cost, score
            cache_key, cache_r, cache_j = key, value, None
        return cache_r

    def derivative(x: Array) -> Array:
        nonlocal cache_j
        value = evaluate(x)
        if cache_j is None:
            cache_j = np.array(jacobian(x.copy()), dtype=float, copy=True)
            if cache_j.shape != (value.size, x0.size) or not np.isfinite(cache_j).all():
                raise ValueError("Invalid finite residual Jacobian")
        return cache_j

    def objective(x: Array) -> float:
        value = objective_rows(evaluate(x))
        return float(value @ value)

    def gradient(x: Array) -> Array:
        value = objective_rows(evaluate(x))
        return 2 * objective_rows(derivative(x)).T @ value

    def constraint(x: Array) -> Array:
        return p @ evaluate(x)[equality_start:end]

    def constraint_jacobian(x: Array) -> Array:
        return p @ derivative(x)[equality_start:end]

    def fallback() -> OptimizeResult:
        return OptimizeResult(  # type: ignore[call-arg,arg-type]
            {
                "x": best_x,
                "fun": best_cost,
                "success": False,
                "status": 9,
                "message": "Physical residual evaluation budget exhausted; returned evaluated fallback",
            }
        )

    def evaluations() -> int:
        return count

    return _EqualityCallbacks(
        objective, gradient, constraint, constraint_jacobian, fallback, evaluations
    )


def solve_equality_least_squares(
    residual: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    initial: Array,
    lower: Array,
    upper: Array,
    *,
    options: EqualityLeastSquaresOptions,
) -> OptimizeResult:
    """Minimize non-equality squared residuals subject to P @ equality_rows=0.

    The projection is fixed, finite and full row rank. It does not certify that
    omitted physical rows vanish: callers must check full physical continuity.
    Objective/constraint calls share each residual evaluation. Iterations and
    evaluations have distinct limits. Budget exhaustion returns a previously
    evaluated point and NEVER reports success. Selection prefers a feasible
    lower-cost point, otherwise smaller projected violation. This is not fit
    acceptance or an independent continuous replay.

    Optional positive scales use x=initial+scales*y internally. Callbacks,
    returned x/jac and active bounds retain physical units. No residual or
    constraint scaling is applied. None preserves the original solver variables.
    """
    x0, lo, hi = _validated_bounds(initial, lower, upper)
    scale, offset, scaled = _variable_scaling(x0, lo, hi, options.variable_scales)
    scaled_initial, scaled_lower, scaled_upper = scaled

    def physical(y: Array) -> Array:
        return offset + scale * y

    objective, gradient, constraint, constraint_jacobian, fallback, evaluations = (
        _equality_callbacks(residual, jacobian, x0, options)
    )
    try:
        result = minimize(  # type: ignore[call-overload]
            lambda y: objective(physical(y)),
            scaled_initial,
            jac=lambda y: gradient(physical(y)) * scale,
            method="SLSQP",
            bounds=list(zip(scaled_lower, scaled_upper, strict=True)),
            constraints={
                "type": "eq",
                "fun": lambda y: constraint(physical(y)),
                "jac": lambda y: constraint_jacobian(physical(y)) * scale,
            },
            options={
                "maxiter": options.max_iterations,
                "ftol": options.constraint_tolerance,
            },
        )
        result.x = physical(result.x)
        if hasattr(result, "jac"):
            result.jac = np.asarray(result.jac) / scale
    except _EvaluationBudgetExceeded:
        result = fallback()
    result.nfev = evaluations()
    # Comparable least_squares scaled optimality is unavailable from SLSQP.
    result.active_mask = np.where(
        np.isclose(result.x, lo, rtol=0, atol=1e-8),
        -1,
        np.where(np.isclose(result.x, hi, rtol=0, atol=1e-8), 1, 0),
    )
    return result
