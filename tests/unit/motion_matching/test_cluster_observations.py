"""Registration and gap contracts common to the two optical reports."""

import numpy as np
import pytest

from src.shared.python.motion_matching.cluster_observations import observe_clusters

pytestmark = pytest.mark.unit


def test_independent_pose_fits_use_the_same_valid_sample_and_preserve_inputs():
    """A missing grip keeps the independently observed head available."""
    clock = np.array([1.0, 1.005, 1.010])
    sites = np.broadcast_to(np.eye(3), (3, 3, 3)).copy()
    head = sites + np.array([0, 0, 1])
    sites[0, 0, 0] = np.nan
    first = observe_clusters(clock, sites, head)
    assert first.reference == 1
    assert np.isnan(first.grip.centers[0]).all()
    assert np.isnan(first.grip.rms[0])
    assert np.isfinite(first.head.centers).all()
    assert np.isfinite(first.head.rotations).all()
    np.testing.assert_allclose(first.head.rms, 0, atol=1e-12)
    assert np.isnan(sites).sum() == 1
    assert not first.times.flags.writeable
    assert clock.flags.writeable
    for fit in (first.grip, first.head):
        for data in (fit.centers, fit.rotations, fit.rms):
            assert not data.flags.writeable
    with pytest.raises(ValueError, match="complete pair"):
        observe_clusters(clock, sites, head, reference=0)
    assert observe_clusters(clock, sites, head, reference=2).reference == 2
