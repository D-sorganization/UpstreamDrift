"""Contracts of the helpers ``fit_swing_opensim`` delegates to."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from src.engines.physics_engines.opensim.python.motion_matching import fit_swing as fs


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_coefficient_box_rejects_non_positive_or_non_finite(bad: float) -> None:
    """The bound must be a positive finite scalar."""
    with pytest.raises(ValueError, match="positive finite scalar"):
        fs._coefficient_box(fs.FitOptions(coeff_bound=bad), 3)


@pytest.mark.unit
def test_coefficient_box_is_symmetric() -> None:
    """``lb == -ub == -bound`` over every coefficient."""
    bound, lb, ub = fs._coefficient_box(fs.FitOptions(coeff_bound=2.5), 4)
    assert bound == 2.5
    np.testing.assert_array_equal(lb, -2.5 * np.ones(4))
    np.testing.assert_array_equal(ub, 2.5 * np.ones(4))


@pytest.mark.unit
def test_recording_cost_counts_records_and_reraises(monkeypatch) -> None:
    """Each call is counted and recorded; a raising cost propagates."""
    costs = iter([3.0, 1.5])

    def fake_cost(theta, target, simulate_fn, cost_options):
        value = next(costs, None)
        if value is None:
            raise RuntimeError("cost exploded")
        return value, None

    monkeypatch.setattr(fs, "compute_cost", fake_cost)
    history: list[float] = []
    n_eval = {"count": 0}
    J = fs._recording_cost(object(), None, fs.FitOptions(), history, n_eval)
    assert J(np.zeros(2)) == 3.0
    assert J(np.zeros(2)) == 1.5
    with pytest.raises(RuntimeError, match="cost exploded"):
        J(np.zeros(2))
    assert history == [3.0, 1.5]
    assert n_eval["count"] == 3


@pytest.mark.unit
def test_validated_optimum_rejects_out_of_box_solution() -> None:
    """An optimizer step outside the box is surfaced, not returned."""
    d = fs.POLY_ORDER_PER_JOINT
    ok = fs._validated_optimum(SimpleNamespace(x=np.full(d, 0.5)), 1, 1.0)
    np.testing.assert_array_equal(ok, np.full(d, 0.5))
    with pytest.raises(ValueError):
        fs._validated_optimum(SimpleNamespace(x=np.full(d, 2.0)), 1, 1.0)
