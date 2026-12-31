"""Structural null directions in sparse marker observations."""

import math

import numpy as np
import pytest

from src.shared.python.motion_matching.identifiability import (
    probe_synthetic_chain_identifiability,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("jacobian", "rank", "hidden"),
    [
        (np.empty((0, 3)), 0, {"x", "y", "z"}),
        (np.array([[1.0, 0, 0]]), 1, {"y", "z"}),
        (np.array([[1.0, 1, 0], [0, 0, 1]]), 2, {"x", "y"}),
        (np.array([[1.0, 0, 0], [2, 0, 0]]), 1, {"y", "z"}),
    ],
)
def test_sparse_observations_recover_the_full_right_nullspace(
    jacobian: np.ndarray, rank: int, hidden: set[str]
) -> None:
    names = ("x", "y", "z")
    result = probe_synthetic_chain_identifiability(
        names, lambda q: jacobian @ q, np.zeros(3)
    )
    assert result.rank == rank
    assert not result.is_full_rank
    assert math.isinf(result.condition_number)
    assert set(result.unobservable_dofs) == hidden
    assert set(result.reliable_dofs) == set(names) - hidden
    assert result.weakly_observable_dofs == ()
    assert len(result.nullspace_directions) == 3 - rank
    null = np.column_stack(list(result.nullspace_directions.values()))
    np.testing.assert_allclose(jacobian @ null, 0, atol=1e-14)
    np.testing.assert_allclose(null.T @ null, np.eye(3 - rank), atol=1e-14)
    assert len(result.to_dict()["singular_values"]) == 3
    v = result.right_singular_vectors
    np.testing.assert_allclose(
        (v * result.singular_values**2) @ v.T, jacobian.T @ jacobian, atol=1e-14
    )


def test_regularizing_an_unmeasured_axis_preserves_the_prior_information() -> None:
    result = probe_synthetic_chain_identifiability(
        ("x", "y"), lambda q: q[:1], np.zeros(2), prior_weight=0.25
    )
    assert result.is_full_rank
    assert not result.nullspace_directions
    np.testing.assert_allclose(result.singular_values**2, [1.25, 0.25])
