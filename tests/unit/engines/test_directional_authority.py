"""Fixed-state analytic and independent optimization oracles for #17548."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import linprog

from src.engines.common.directional_authority import Authority, directional_authority

pytestmark = pytest.mark.unit


def solve(**changes: Any) -> Authority:
    # Two unit links, unit tip masses, joint angles (0, pi/2), M=[[3,1],[1,1]].
    inputs: dict[str, Any] = {
        "jacobian": [[-1, -1], [1, 0], [0, 0]],
        "response": [[0.5, -0.5], [-0.5, 1.5]],
        "direction": [0, 1, 0],
        "bounds": [[-1, 4], [-3, 2]],
        "joints": ("shoulder", "elbow"),
        "frame": "world",
        "direction_frame": "world",
        "units": ("m", "N m"),
    }
    return directional_authority(**(inputs | changes))


def test_signed_planar_authority_matches_linear_program() -> None:
    result = solve()
    assert_allclose(result.columns, [[0.0, -1.0], [0.5, -0.5], [0.0, 0.0]])
    assert_allclose(result.leverage, [0.5, -0.5])
    assert_allclose(result.alignment, [1, -1 / np.sqrt(5)])
    assert_allclose(result.authority, [2, 1.5])
    lp = linprog([-0.5, 0.5], bounds=[(-1, 4), (-3, 2)])
    assert lp.success and lp.fun is not None
    assert result.support == -lp.fun == 3.5
    assert result.rank == 2
    assert result.condition == pytest.approx(np.linalg.cond(result.columns))
    assert_allclose(
        result.singular_values, np.linalg.svd(result.columns, compute_uv=False)
    )


def test_spatial_rotation_and_joint_basis_invariance() -> None:
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    matrix = np.diag([1, 2, 3])
    kwargs = {"joints": ("hip",) * 3, "bounds": [[-1, 1]] * 3}
    a = solve(jacobian=matrix, response=np.eye(3), **kwargs)
    b = solve(
        jacobian=rotation @ matrix,
        response=rotation,
        direction=rotation[:, 1],
        **kwargs,
    )
    assert_allclose(b.leverage, a.leverage @ rotation)
    assert_allclose(b.block_spectra["hip"], [3, 2, 1])
    assert_allclose(a.block_spectra["hip"], b.block_spectra["hip"])
    assert a.rank == b.rank == 3 and a.condition == b.condition == 3


def test_bounded_selection_and_effort_qp() -> None:
    result = solve()
    fit = result.select([1, 1, 0], tolerance=np.spacing(4.0), penalty=1)
    assert fit.subset == ("shoulder", "elbow")
    assert fit.torque is not None
    assert_allclose(result.columns @ fit.torque, [1, 1, 0])
    assert fit.bounded["elbow"] == pytest.approx(np.sqrt(0.2))
    # Independent normal equations when no bound is active.
    g = result.columns
    expected = np.linalg.solve(g.T @ g + np.diag([1 / 16, 1 / 9]), g.T @ [1, 1, 0])
    assert_allclose(fit.effort_torque, expected)
    far = result.select([0, 4, 0], tolerance=0, penalty=1, max_subsets=0)
    assert far.free["shoulder"] == 0 and far.bounded["shoulder"] == 2
    assert far.subset is None and far.torque is None
    assert far.effort_torque[0] == 4
    assert (far.rank, far.condition) == (result.rank, result.condition)


def test_exact_subset_survives_roundoff_in_full_fit() -> None:
    result = solve()
    fit = result.select([0, 1, 0], tolerance=0, penalty=1)
    assert fit.bounded["shoulder"] == 0
    assert fit.subset == ("shoulder",)
    assert fit.torque is not None
    np.testing.assert_array_equal(fit.torque, [2, 0])


def test_bounded_fit_may_need_more_steps_than_axes() -> None:
    """A reachable three-axis request once failed as if the solver diverged."""
    result = solve(
        jacobian=[[-1, 0, 0], [-3, -2, 2], [0, 1, -3]],
        response=np.eye(3),
        joints=("hip",) * 3,
        bounds=[[-1, 1]] * 3,
    )
    target = np.array([2.0, -5.0, 3.0])
    fit = result.select(target, tolerance=3, penalty=1)
    assert fit.torque is not None
    # Optimality: free axes have zero slope and a clamped axis pushes outward.
    slope = result.columns.T @ (result.columns @ fit.torque - target)
    assert_allclose(fit.torque[1], 1)
    assert slope[1] < 0
    assert_allclose(slope[[0, 2]], 0, atol=1e-12)


def test_repeated_axes_count_as_one_joint_and_zero_columns_have_no_angle() -> None:
    result = solve(
        jacobian=np.diag([1, 1, 0]),
        response=np.eye(3),
        joints=("hip",) * 3,
        bounds=[[-1, 1]] * 3,
    )
    assert result.rank == 2 and np.isinf(result.condition)
    assert result.alignment[2] == 0
    assert result.select([1, 1, 0], tolerance=0, penalty=1).subset == ("hip",)
    assert result.select([0, 0, 0], tolerance=0, penalty=1).subset == ()


@pytest.mark.parametrize(
    "bad",
    [
        {"direction": [1, 1, 0]},
        {"direction": [0, True, 0]},
        {"bounds": [[-1, 1], [False, 1]]},
        {
            "jacobian": [[1e200, 0], [0, 1], [0, 0]],
            "bounds": [[-1, 1], [-1, 1]],
            "direction": [1, 0, 0],
        },
        {"direction_frame": "body"},
        {"frame": ""},
        {"units": ("mm", "N m")},
        {"units": ("m", "N")},
        {"response": [[1, 2]]},
        {"response": [[1, 2], [0, np.nan]]},
        {"jacobian": np.eye(2)},
        {"joints": ("one",)},
        {"direction": [0, np.inf, 0]},
        {"bounds": [[1, -1], [-1, 1]]},
        {"bounds": [[-1, 1]]},
    ],
)
def test_invalid_samples_fail_closed(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        solve(**bad)


def test_smallest_subset_skips_locked_axes_and_is_budgeted() -> None:
    a = solve(
        jacobian=np.eye(3),
        response=np.eye(3),
        joints=("a", "b", "c"),
        bounds=[[0, 0], [0, 2], [-1, 0]],
    )
    fit = a.select([0, 1, -1], tolerance=0, penalty=1)
    assert fit.subset == ("b", "c")
    assert fit.torque is not None
    assert_allclose(fit.torque, [0, 1, -1])
    assert_allclose(fit.effort_torque, [0, 0.8, -0.5])
    assert list(fit.bounded) == ["b", "c", "a"]
    assert a.ellipsoid_support == 1 and a.support == 2
    with pytest.raises(RuntimeError, match="budget"):
        a.select([0, 1, -1], tolerance=0, penalty=1, max_subsets=1)


def test_invalid_inverse_request() -> None:
    result = solve()
    for bad in ([1, np.nan, 0], [1, 0]):
        with pytest.raises(ValueError):
            result.select(bad, tolerance=0, penalty=1)
    for tol, cost in [(-1, 1), (0, 0), (np.inf, 1), (0, np.nan)]:
        with pytest.raises(ValueError):
            result.select([0, 0, 0], tolerance=tol, penalty=cost)
