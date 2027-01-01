"""#14917 Stage 2: one max-min-slack optimum is not a fixed-coordinate certificate.

The epic's activation-fibre acceptance asks for full-rank, interior, segment,
singleton and *degenerate-optimizer* examples with verified hull dimension,
feasible bounds and sampling (the #13463 segment regression is kept in
``test_muscle_fiber_hull.py``). This file adds the degenerate-optimizer case.

Two joints, ``torque = 1 N m per unit activation`` on each moment arm below::

    joint 1:  a1 + a2      = 2.0   -> a1 = a2 = 1 (both at the upper bound)
    joint 2:  a1 - a3      = 0.5   -> a3 = 0.5   (fixed at an INTERIOR value)
    a4 (bystander, zero moment arms) is free on [0, 1]

``dim ker G = m - rank = 2`` but the true hull is the segment ``{(1, 1, 0.5, t)}``
of dimension one. The max-min-slack LP (maximise ``t`` with ``t <= a_i`` and
``t <= 1 - a_i``) has optimal value 0 and a degenerate optimum, so reading
"fixed" from the zero-slack coordinates of that single optimum is wrong in both
directions: ``a3`` has slack 0.5 at every feasible point yet is fixed, while
``a4`` is free yet any value of it, bounds included, is optimal. The hull's
per-coordinate LP ranges (two LPs per coordinate) are the certificate.

Tolerances are the module's own: ``HULL_TOL`` for fixed coordinates and the
``contains`` default ``1e-9`` for feasibility.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from src.shared.python.loop_nullspace.muscle_fiber import (
    HULL_TOL,
    ActivationFiber,
    CocontractionIndex,
    activation_fiber,
)
from src.shared.python.loop_nullspace.muscle_frame import MuscleFrame, TendonKind
from tests.unit.loop_nullspace._muscle_fixtures import INPUT, MODEL

pytestmark = pytest.mark.unit

FEAS_TOL = 1e-9
MAX_FORCE_N = 1000.0
MOMENT_ARM_M = 1.0e-3  # 1000 N at full activation x 1 mm = 1 N m per unit
TORQUE_N_M = np.array([2.0, 0.5])
INTERIOR_FIXED = 0.5
FIXED_VALUES = np.array([1.0, 1.0, INTERIOR_FIXED])
N_SAMPLES = 200
SEED = 14917
MIN_FREE_SPREAD = 0.5  # a4 samples must cover at least half of [0, 1]


def _frame(with_bystander: bool) -> MuscleFrame:
    arms = [[1.0, 1.0], [1.0, 0.0], [0.0, -1.0]]
    if with_bystander:
        arms.append([0.0, 0.0])
    m = len(arms)
    return MuscleFrame(
        names=tuple(f"m{i + 1}" for i in range(m)),
        coordinates=("joint_1", "joint_2"),
        moment_arms=MOMENT_ARM_M * np.array(arms),
        activation_grid=np.array([0.0, 1.0]),
        force_grid=np.array([np.zeros(m), np.full(m, MAX_FORCE_N)]),
        max_isometric_force=np.full(m, MAX_FORCE_N),
        tendon=TendonKind.RIGID,
        engine="fixture",
        model_provenance=MODEL,
        input_provenance=INPUT,
    )


def _fibre(with_bystander: bool) -> ActivationFiber:
    return activation_fiber(_frame(with_bystander), TORQUE_N_M)


def _unit_index(m: int, j: int) -> CocontractionIndex:
    weights = np.zeros(m)
    weights[j] = 1.0
    return CocontractionIndex(f"a{j + 1}", weights)


def _maxmin_slack_fixed(fib: ActivationFiber) -> np.ndarray:
    """The planted non-certificate: one max-min-slack optimum, zero slack = fixed."""
    a_eq, b_eq = fib._equality()
    m = a_eq.shape[1]
    cost = np.zeros(m + 1)
    cost[-1] = -1.0
    ones = np.ones((m, 1))
    a_ub = np.vstack([np.hstack([-np.eye(m), ones]), np.hstack([np.eye(m), ones])])
    b_ub = np.concatenate([np.zeros(m), np.ones(m)])
    res = linprog(
        cost,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=np.hstack([a_eq, np.zeros((a_eq.shape[0], 1))]),
        b_eq=b_eq,
        bounds=[(0.0, 1.0)] * m + [(None, None)],
        method="highs",
    )
    if res.status != 0 or res.fun is None or res.x is None:
        raise AssertionError(res.message)
    assert -res.fun == pytest.approx(0.0, abs=HULL_TOL)  # degenerate: no slack
    x = res.x[:m]
    return np.minimum(x, 1.0 - x) <= HULL_TOL


def test_an_interior_implicit_equality_collapses_the_fibre_to_a_point() -> None:
    fib = _fibre(with_bystander=False)
    assert fib.nullity == 1 and fib.hull_dimension == 0 and fib.is_degenerate
    np.testing.assert_allclose(fib.hull.particular, FIXED_VALUES, atol=FEAS_TOL)
    assert HULL_TOL < INTERIOR_FIXED < 1.0 - HULL_TOL  # not at a bound
    result = fib.sample_result(5, rng=np.random.default_rng(SEED))
    assert result.is_singleton
    np.testing.assert_allclose(result.samples, [FIXED_VALUES] * 5, atol=FEAS_TOL)


def test_mixed_fibre_keeps_only_the_bystander_free() -> None:
    fib = _fibre(with_bystander=True)
    assert fib.nullity == 2
    assert fib.hull_dimension == 1
    np.testing.assert_array_equal(fib.hull.free, [3])
    np.testing.assert_allclose(fib.hull.particular[:3], FIXED_VALUES, atol=FEAS_TOL)


def test_mixed_fibre_bounds_are_exact_per_coordinate() -> None:
    fib = _fibre(with_bystander=True)
    expected = [(1.0, 1.0), (1.0, 1.0), (INTERIOR_FIXED, INTERIOR_FIXED), (0.0, 1.0)]
    for j, (lo, hi) in enumerate(expected):
        got = fib.index_range(_unit_index(4, j))
        assert got == pytest.approx((lo, hi), abs=FEAS_TOL), j


def test_mixed_fibre_samples_are_feasible_and_vary_only_on_the_free_coordinate() -> (
    None
):
    fib = _fibre(with_bystander=True)
    samples = fib.sample(N_SAMPLES, rng=np.random.default_rng(SEED))
    assert all(fib.contains(a, tol=FEAS_TOL) for a in samples)
    np.testing.assert_allclose(
        samples[:, :3], np.tile(FIXED_VALUES, (N_SAMPLES, 1)), atol=FEAS_TOL
    )
    free = samples[:, 3]
    assert free.min() >= -FEAS_TOL and free.max() <= 1.0 + FEAS_TOL
    assert free.max() - free.min() >= MIN_FREE_SPREAD


def test_one_maxmin_slack_optimum_is_not_a_fixed_coordinate_certificate() -> None:
    fib = _fibre(with_bystander=True)
    hull_fixed = np.ones(4, dtype=bool)
    hull_fixed[fib.hull.free] = False
    naive_fixed = _maxmin_slack_fixed(fib)
    # a3 is fixed at 0.5 on the whole fibre but keeps slack 0.5: the naive rule
    # calls it free, so the zero-slack set can never certify the fixed set.
    assert hull_fixed[2] and not naive_fixed[2]
    assert not np.array_equal(naive_fixed, hull_fixed)
