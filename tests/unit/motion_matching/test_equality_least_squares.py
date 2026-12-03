"""Explicit equality constraints must survive competing marker objectives."""

import numpy as np
import pytest

from src.shared.python.motion_matching.equality_least_squares import (
    EqualityLeastSquaresOptions,
    solve_equality_least_squares,
)

pytestmark = pytest.mark.unit


def residual(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] - 2, x[1] - x[0], 2 * (x[1] - x[0]), x[1] - 3])


def jacobian(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0, 1.0], [-2.0, 2.0], [0.0, 1.0]])


def solve(*problem, **kwargs):
    settings = {
        "equality_start": 1,
        "projection": np.array([[0.2, 0.4]]),
        "max_iterations": 20,
        "max_evaluations": 30,
        **kwargs,
    }
    return solve_equality_least_squares(
        *(problem or (residual, jacobian, np.zeros(2), np.zeros(2), np.full(2, 4.0))),
        options=EqualityLeastSquaresOptions(**settings),
    )


def test_competing_objective_preserves_projected_equality() -> None:
    result = solve()
    assert result.success
    np.testing.assert_allclose(result.x, [2.5, 2.5], atol=1e-8)
    assert result.fun == pytest.approx(0.5)
    assert result.nfev <= 30


def test_hard_evaluation_budget_returns_unaccepted_evaluated_point() -> None:
    result = solve(max_evaluations=1)
    assert not result.success
    assert result.nfev == 1
    np.testing.assert_array_equal(result.x, [0.0, 0.0])
    assert "evaluation budget" in result.message


@pytest.mark.parametrize(
    "projection",
    [np.array([[np.nan, 0.0]]), np.zeros((1, 2)), np.array([[1.0, 2.0], [2.0, 4.0]])],
)
def test_invalid_or_dependent_projection_is_rejected(projection: np.ndarray) -> None:
    with pytest.raises(ValueError, match="projection"):
        solve(projection=projection)


def test_objective_and_constraint_jacobians_match_centered_differences(
    monkeypatch,
) -> None:
    from src.shared.python.motion_matching import equality_least_squares as module

    original = module.minimize

    def checked(fun, x0, **kwargs):
        point = np.array([0.7, 1.2])
        step = 1e-5
        fd = np.array(
            [
                (fun(point + step * d) - fun(point - step * d)) / (2 * step)
                for d in np.eye(2)
            ]
        )
        np.testing.assert_allclose(kwargs["jac"](point), fd, atol=1e-8)
        c = kwargs["constraints"]
        cj = np.column_stack(
            [
                (c["fun"](point + step * d) - c["fun"](point - step * d)) / (2 * step)
                for d in np.eye(2)
            ]
        )
        np.testing.assert_allclose(c["jac"](point), cj, atol=1e-8)
        return original(fun, x0, **kwargs)

    monkeypatch.setattr(module, "minimize", checked)
    assert solve().success


@pytest.mark.parametrize("budget", [1, 40])
def test_scaled_units_return_physical_solution_and_budget_fallback(budget: int) -> None:
    units = np.array([1000.0, 0.001])
    initial = units * [0.5, 1.0]
    observed = []

    def physical_residual(x: np.ndarray) -> np.ndarray:
        observed.append(x.copy())
        assert np.all(x >= 0) and np.all(x <= 4 * units)
        return residual(x / units)

    result = solve(
        physical_residual,
        lambda x: jacobian(x / units) / units,
        initial,
        np.zeros(2),
        4 * units,
        max_iterations=30,
        max_evaluations=budget,
        variable_scales=2 * units,
    )
    np.testing.assert_array_equal(observed[0], initial)
    if budget == 1:
        assert not result.success and result.nfev == 1
        np.testing.assert_array_equal(result.x, initial)
    else:
        assert result.success
        np.testing.assert_allclose(result.x / units, [2.5, 2.5], atol=1e-7)
        assert result.fun == pytest.approx(0.5)
        np.testing.assert_allclose(result.jac * units, [1.0, -1.0], atol=1e-7)


@pytest.mark.parametrize(
    "scales", [[1, 0], [-1, 2], [1, np.nan], [1, np.inf], [1], [[1, 2]], True]
)
def test_invalid_variable_scales_fail_before_residual(scales: object) -> None:
    with pytest.raises(ValueError, match="variable scales"):
        solve(variable_scales=scales)


def test_scaled_derivatives_and_bounds_use_affine_chain_rule(monkeypatch) -> None:
    from src.shared.python.motion_matching import equality_least_squares as module

    original = module.minimize
    scales = np.array([2.0, 0.05])
    initial = np.array([0.5, 1.0])

    def checked(fun, y0, **kwargs):
        np.testing.assert_array_equal(y0, np.zeros(2))
        np.testing.assert_allclose(
            kwargs["bounds"],
            np.column_stack((-initial / scales, (4 - initial) / scales)),
        )
        y = np.array([0.2, 0.4])
        x = initial + scales * y
        assert fun(y) == pytest.approx((x[0] - 2) ** 2 + (x[1] - 3) ** 2)
        constraint = kwargs["constraints"]
        np.testing.assert_allclose(constraint["fun"](y), [x[1] - x[0]])
        h = 1e-5
        fd = [(fun(y + h * d) - fun(y - h * d)) / (2 * h) for d in np.eye(2)]
        np.testing.assert_allclose(kwargs["jac"](y), fd, atol=1e-8)
        fd_c = np.column_stack(
            [
                (constraint["fun"](y + h * d) - constraint["fun"](y - h * d)) / (2 * h)
                for d in np.eye(2)
            ]
        )
        np.testing.assert_allclose(constraint["jac"](y), fd_c, atol=1e-8)
        return original(fun, y0, **kwargs)

    monkeypatch.setattr(module, "minimize", checked)
    result = solve(
        residual,
        jacobian,
        initial,
        np.zeros(2),
        np.full(2, 4.0),
        max_iterations=40,
        max_evaluations=60,
        variable_scales=scales,
    )
    assert result.success
    np.testing.assert_allclose(result.x, [2.5, 2.5], atol=1e-7)


def _quadratic_residual(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] - 2, x[1] ** 2 - x[0], x[1] - 3])


def _quadratic_jacobian(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0, 2 * x[1]], [0.0, 1.0]])


def _bounded(res, jac, x0=(1.0, 0.5), lower=(0.0, 0.0), upper=(4.0, 4.0)) -> tuple:
    return res, jac, np.array(x0), np.array(lower), np.array(upper)


def test_golden_linear_converged_result_fields() -> None:
    result = solve()
    np.testing.assert_allclose(result.x, [2.5, 2.5], rtol=0, atol=1e-12)
    assert result.fun == pytest.approx(0.5, abs=1e-12)
    assert (result.nfev, result.status, result.nit) == (3, 0, 3)
    np.testing.assert_array_equal(result.active_mask, [0, 0])


@pytest.mark.parametrize(
    ("budget", "expected_x", "expected_fun", "converged"),
    [
        (2, [1.0, 0.5], 7.25, False),
        (3, [1.0, 0.5], 7.25, False),
        (4, [2.6611098263697253, 1.6532587556409042], 2.250778181780494, False),
        (6, [2.442526324242744, 1.577153858288416], 2.2203206906313357, False),
        (100, [2.456957627224266, 1.567468541466892], 2.2609566527654246, True),
    ],
)
def test_golden_nonlinear_budget_selects_smallest_projected_violation(
    budget: int, expected_x: list[float], expected_fun: float, converged: bool
) -> None:
    """Infeasible fallbacks prefer smaller violation over lower cost."""
    problem = _bounded(_quadratic_residual, _quadratic_jacobian)
    result = solve(
        *problem, projection=np.eye(1), max_iterations=50, max_evaluations=budget
    )
    assert bool(result.success) is converged
    assert result.status == (0 if converged else 9)
    assert result.nfev == (8 if converged else budget)
    np.testing.assert_allclose(result.x, expected_x, rtol=1e-12, atol=0)
    assert result.fun == pytest.approx(expected_fun, rel=1e-12)


@pytest.mark.parametrize(("target", "expected_x", "mask"), [(-5, 0, -1), (5, 1, 1)])
def test_active_mask_marks_lower_and_upper_bounds(
    target: float, expected_x: float, mask: int
) -> None:
    result = solve(
        lambda x: np.array([x[0] - target, x[1] - x[0], x[1] - target]),
        lambda x: np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, 1.0]]),
        np.full(2, 0.5),
        np.zeros(2),
        np.ones(2),
        projection=np.eye(1),
        max_evaluations=100,
    )
    assert result.success
    np.testing.assert_allclose(result.x, [expected_x, expected_x], atol=1e-10)
    np.testing.assert_array_equal(result.active_mask, [mask, mask])


def _never_called(x: np.ndarray) -> np.ndarray:
    raise AssertionError("residual must not be evaluated for invalid inputs")


@pytest.mark.parametrize(
    ("x0", "lower", "upper"),
    [
        ([[0.0, 0.0]], [[0.0, 0.0]], [[1.0, 1.0]]),
        ([], [], []),
        ([0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0]),
        ([0.0, np.nan], [0.0, 0.0], [1.0, 1.0]),
        ([0.0, 0.0], [0.0, -np.inf], [1.0, 1.0]),
        ([0.0, 0.0], [0.0, 0.0], [1.0, 0.0]),
        ([-0.1, 0.0], [0.0, 0.0], [1.0, 1.0]),
        ([0.0, 1.1], [0.0, 0.0], [1.0, 1.0]),
    ],
)
def test_invalid_bounded_initial_variables_are_rejected(x0, lower, upper) -> None:
    with pytest.raises(ValueError, match="^Invalid bounded initial variables$"):
        solve(*_bounded(_never_called, jacobian, x0, lower, upper))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"projection": v}, "projection")
        for v in ([1.0], np.ones((3, 2)), np.zeros((0, 2)))
    ]
    + [
        ({key: value}, "location, budget or tolerance")
        for key, value in [
            ("equality_start", True),
            ("equality_start", -1),
            ("equality_start", 1.0),
            ("max_iterations", 0),
            ("max_evaluations", 2.0),
            ("constraint_tolerance", 0.0),
            ("constraint_tolerance", float("nan")),
        ]
    ],
)
def test_options_contract_rejects_invalid_settings(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        solve(*_bounded(_never_called, jacobian, (0.0, 0.0)), **overrides)


def test_unrepresentable_scaled_bounds_are_rejected() -> None:
    problem = _bounded(_never_called, jacobian, (0.0, 0.0), (-1e300, 0.0), (1e300, 4.0))
    with pytest.raises(ValueError, match="^Unrepresentable bounds for variable"):
        solve(*problem, variable_scales=np.array([1e-300, 1.0]))


@pytest.mark.parametrize(
    ("res", "jac", "start", "message"),
    [
        (lambda x: np.zeros((1, 4)), jacobian, 1, "residual or equality row range"),
        (lambda x: np.zeros(2), jacobian, 1, "residual or equality row range"),
        (lambda x: np.array([0.0, 0.0, np.inf]), jacobian, 1, "residual or equality"),
        (residual, jacobian, 3, "residual or equality row range"),
        (residual, lambda x: np.ones((4, 3)), 1, "residual Jacobian"),
        (residual, lambda x: np.full((4, 2), np.nan), 1, "residual Jacobian"),
    ],
)
def test_invalid_residual_or_jacobian_is_rejected(res, jac, start, message) -> None:
    with pytest.raises(ValueError, match=f"Invalid finite {message}"):
        solve(*_bounded(res, jac, (0.0, 0.0)), equality_start=start)
