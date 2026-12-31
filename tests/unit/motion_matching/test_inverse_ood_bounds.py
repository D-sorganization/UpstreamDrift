"""Direct checks of inverse-regressor admission without fitting a model."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.inverse.ood_rejection import (
    CorpusOodBounds,
    propose_knots_with_ood_guard,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def bounds() -> CorpusOodBounds:
    return CorpusOodBounds(
        feature_min=(-1.0, -2.0),
        feature_max=(1.0, 2.0),
        mean=(0.0, 0.0),
        precision_flat=(4.0, 0.0, 0.0, 1.0),
        max_mahalanobis=2.0,
        seq_len=1,
        trajectory_channels=2,
        feature_dim=2,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, True, 10**400])
def test_invalid_limits_cannot_mask_range_violation(
    bounds: CorpusOodBounds, bad: float
) -> None:
    # The second coordinate is outside the range but inside the ellipsoid
    # when the distance cutoff is raised. A NaN must not suppress that check.
    with pytest.raises(ValueError, match="feature_min"):
        replace(bounds, feature_min=(-1.0, bad), max_mahalanobis=5.0)
    with pytest.raises(ValueError, match="feature_max"):
        replace(bounds, feature_max=(bad, 2.0))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, False, 10**400])
def test_invalid_distance_parameters_rejected(
    bounds: CorpusOodBounds, bad: float
) -> None:
    with pytest.raises(ValueError, match="mean"):
        replace(bounds, mean=(0.0, bad))
    with pytest.raises(ValueError, match="precision_flat"):
        replace(bounds, precision_flat=(4.0, bad, 0.0, 1.0))
    with pytest.raises(ValueError, match="max_mahalanobis"):
        replace(bounds, max_mahalanobis=bad)


@pytest.mark.parametrize("bad", [True, 1.0])
def test_dimensions_must_be_counts(bounds: CorpusOodBounds, bad: int) -> None:
    with pytest.raises(ValueError, match="dims"):
        replace(bounds, seq_len=bad)


def test_ranges_are_ordered_and_allow_constant_channels(
    bounds: CorpusOodBounds,
) -> None:
    with pytest.raises(ValueError, match="feature_min"):
        replace(bounds, feature_min=(-1.0, 2.1))
    constant = replace(bounds, feature_min=(-1.0, 0.0), feature_max=(1.0, 0.0))
    assert constant.check([[0.0, 0.0]]) == (True, None, 0.0)


def test_exact_limits_and_separate_rejection_reasons(bounds: CorpusOodBounds) -> None:
    assert bounds.check([[1.0, 0.0]]) == (True, None, 2.0)
    assert bounds.check([[[0.0, -2.0]]]) == (True, None, 2.0)
    outside = propose_knots_with_ood_guard(
        [[0.0, 3.0]], object(), replace(bounds, max_mahalanobis=5.0)
    )
    assert outside.status == "no_proposal" and outside.knots is None
    assert outside.ood_reason == "feature_range_exceeded: 1 out"
    inside_box = propose_knots_with_ood_guard([[1.0, 1.0]], object(), bounds)
    assert inside_box.fallback == "classical_initializer"
    assert inside_box.ood_reason and "mahalanobis" in inside_box.ood_reason
    assert inside_box.mahalanobis_distance == pytest.approx(np.sqrt(5))
