"""Shared unit-vector primitive behind the grip_spec geometry modules (#16113).

``landmarks`` and ``wrist_set`` normalise axes under one DbC contract, so the
contract lives once in :mod:`grip_spec.vectors` instead of in two near-identical
private copies (DRY duplication ratchet). These tests pin the contract and prove
both modules consume the same function object, not a surviving copy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src.shared.python.grip_spec import landmarks, vectors, wrist_set
from src.shared.python.grip_spec.vectors import unit_vector

pytestmark = pytest.mark.unit


def test_returns_a_unit_float64_vector_for_every_axis_like() -> None:
    for axis in ([0.0, 4.0, 0.0], (3.0, 0.0, 0.0), np.array([0.0, 0.0, -2.0])):
        out = unit_vector(axis)
        assert out.dtype == np.float64
        assert out.shape == (3,)
        assert float(np.linalg.norm(out)) == pytest.approx(1.0, abs=1e-12)


def test_direction_is_preserved() -> None:
    out = unit_vector((1.0, 2.0, 2.0))
    assert np.allclose(out, np.array([1.0, 2.0, 2.0]) / 3.0)


def test_wrong_shape_is_refused_naming_the_axis() -> None:
    with pytest.raises(ValueError, match="shaft_axis must be a 3-vector"):
        unit_vector((1.0, 0.0), name="shaft_axis")


def test_zero_vector_is_refused_naming_the_axis() -> None:
    with pytest.raises(ValueError, match="wrist_axis must not be a zero vector"):
        unit_vector((0.0, 0.0, 0.0), name="wrist_axis")


@pytest.mark.parametrize(
    "bad", [0.0, math.nan, None, "x", (1.0, math.nan, 0.0), (1.0, 0.0, 0.0, 0.0)]
)
def test_degenerate_axis_input_is_refused(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        unit_vector(bad)  # type: ignore[arg-type]


def test_both_geometry_modules_share_this_one_helper() -> None:
    """The ratchet failure this extracts: two copies of one contract."""
    assert landmarks.unit_vector is vectors.unit_vector
    assert wrist_set.unit_vector is vectors.unit_vector
