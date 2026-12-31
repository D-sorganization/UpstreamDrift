"""Public acceptance contract for neural knot proposals without an MJX runtime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.proposal_initializer import validate_proposal

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "delta",
    [
        [[True, False]],
        [[True, 0.25]],
        [[1j, 0j]],
        [["0", "1"]],
        [[10**400, 0]],
        [[0.0], [1.0, 2.0]],
        [[np.nan, 0]],
        [[0, np.inf]],
        np.ma.array([[0.0, 1.0]], mask=[[False, True]]),
        None,
        np.zeros((2, 1)),
    ],
)
def test_malformed_delta_returns_rejection_for_fallback(delta: Any) -> None:
    accepted, reason = validate_proposal(delta, (1, 2))
    assert accepted is False
    assert reason


def test_cyclic_delta_returns_rejection() -> None:
    delta: list[Any] = []
    delta.append(delta)
    accepted, reason = validate_proposal(delta, (1, 2))
    assert accepted is False
    assert reason


@pytest.mark.parametrize(
    "bounds",
    [(np.nan, 1), (0, np.inf), (1, -1), (False, 1), (0, 10**400), (0,), ("0", "1")],
)
def test_invalid_bounds_have_a_reason(bounds: Any) -> None:
    accepted, reason = validate_proposal([[0, 1]], (1, 2), bounds)
    assert accepted is False
    assert reason and "bounds" in reason


def test_real_knots_include_boundaries_and_reject_one_step_outside() -> None:
    knots = np.array([[-1, 1]], dtype=np.float32)
    assert validate_proposal(knots, (1, 2), (-1, 1)) == (True, None)
    assert validate_proposal([[0, 0]], (1, 2), (0, 0)) == (True, None)
    knots[0, 1] = np.nextafter(np.float32(1), np.float32(2))
    accepted, reason = validate_proposal(knots, (1, 2), (-1, 1))
    assert not accepted
    assert reason and "exceeds bounds" in reason
