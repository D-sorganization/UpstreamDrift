"""Contract tests for configuration-manifold retractions (NSX-84).

Covers the previously untested ``configuration_manifold`` module: the
retraction identity, first-order behaviour, unit-quaternion preservation,
and the input-validation edges (``bool`` vs ``int``, non-finite, complex,
wrong shape).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.loop_nullspace.configuration_manifold import (
    ConfigurationManifold,
    EuclideanManifold,
    FreeFlyerManifold,
)

pytestmark = pytest.mark.unit


def test_euclidean_manifold_is_q_plus_dq() -> None:
    manifold = EuclideanManifold(3)
    assert manifold.nq == 3
    assert manifold.nv == 3
    np.testing.assert_allclose(
        manifold.retract([1.0, 2.0, 3.0], [0.5, -1.0, 2.0]), [1.5, 1.0, 5.0]
    )


def test_euclidean_zero_step_is_identity() -> None:
    manifold = EuclideanManifold(2)
    q = np.array([4.0, -7.0])
    np.testing.assert_array_equal(manifold.retract(q, np.zeros(2)), q)


@pytest.mark.parametrize("bad_n", [True, False, 0, -3, 2.5, "3", None])
def test_euclidean_rejects_non_positive_or_non_integer_n(bad_n: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        EuclideanManifold(bad_n)  # type: ignore[arg-type]


def test_euclidean_accepts_numpy_integer() -> None:
    assert EuclideanManifold(np.int64(4)).nq == 4  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("q", "dq"),
    [
        ([1.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0]),
        ([np.nan, 1.0], [1.0, 1.0]),
        ([1.0, 1.0], [np.inf, 1.0]),
        ([[1.0, 2.0]], [1.0, 1.0]),
    ],
)
def test_euclidean_rejects_bad_vectors(q: object, dq: object) -> None:
    manifold = EuclideanManifold(2)
    with pytest.raises(ValueError):
        manifold.retract(q, dq)  # type: ignore[arg-type]


def test_euclidean_rejects_complex_input_as_value_error() -> None:
    manifold = EuclideanManifold(2)
    with pytest.raises(ValueError):
        manifold.retract([1.0 + 1.0j, 2.0], [1.0, 1.0])


def test_free_flyer_zero_step_is_identity_and_unit() -> None:
    manifold = FreeFlyerManifold()
    assert manifold.nq == 7
    assert manifold.nv == 6
    q = np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
    out = manifold.retract(q, np.zeros(6))
    np.testing.assert_allclose(out, q)
    assert np.linalg.norm(out[3:]) == pytest.approx(1.0)


def test_free_flyer_keeps_unit_quaternion_after_rotation() -> None:
    manifold = FreeFlyerManifold()
    q = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    out = manifold.retract(q, [1.0, 2.0, 3.0, 0.3, -0.2, 0.1])
    assert np.linalg.norm(out[3:]) == pytest.approx(1.0)
    # Identity orientation: body-frame translation is world-frame translation.
    np.testing.assert_allclose(out[:3], [1.0, 2.0, 3.0])


def test_free_flyer_rejects_zero_quaternion() -> None:
    manifold = FreeFlyerManifold()
    with pytest.raises(ValueError, match="non-zero"):
        manifold.retract([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.zeros(6))


@pytest.mark.parametrize(
    ("q", "dq"),
    [
        (np.zeros(6), np.zeros(6)),
        (np.zeros(8), np.zeros(6)),
        (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.zeros(7)),
        (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, np.nan]), np.zeros(6)),
        (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.full(6, np.inf)),
    ],
)
def test_free_flyer_rejects_bad_vectors(q: object, dq: object) -> None:
    manifold = FreeFlyerManifold()
    with pytest.raises(ValueError):
        manifold.retract(q, dq)  # type: ignore[arg-type]


def test_free_flyer_rejects_complex_input_as_value_error() -> None:
    manifold = FreeFlyerManifold()
    with pytest.raises(ValueError):
        manifold.retract([0.0, 0.0, 0.0, 1.0 + 1.0j, 0.0, 0.0, 0.0], np.zeros(6))


def test_both_manifolds_satisfy_protocol() -> None:
    assert isinstance(EuclideanManifold(2), ConfigurationManifold)
    assert isinstance(FreeFlyerManifold(), ConfigurationManifold)
