"""Contract tests for ``ClubSDF.signed_distance_capsule`` (HRG-GB2, #15124).

The docstring promises the *minimum* signed distance from a capsule solid to
the grip, i.e. the nearest sample along the capsule axis governs. These tests
pin that contract so contact and penetration cannot go undetected.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.grip_build.club_sdf import ClubSDF
from src.shared.python.grip_contact.grip_geometry import get_grip_preset

_Z_M = 0.05
_CAPSULE_RADIUS_M = 0.008


def _club() -> ClubSDF:
    return ClubSDF(get_grip_preset())


@pytest.mark.unit
def test_capsule_partly_inside_grip_reports_penetration() -> None:
    """A capsule with one end inside the grip must report a negative clearance."""
    club = _club()
    inside = np.array([0.0, 0.0, _Z_M])
    outside = np.array([0.20, 0.0, _Z_M])
    clearance = club.signed_distance_capsule(inside, outside, _CAPSULE_RADIUS_M)
    expected = club.signed_distance_point(inside) - _CAPSULE_RADIUS_M
    assert clearance < 0.0
    assert clearance == pytest.approx(expected)


@pytest.mark.unit
def test_capsule_clearance_is_nearest_endpoint_not_farthest() -> None:
    """The nearest end of a radial capsule sets the clearance."""
    club = _club()
    grip_radius = club.radius_at_z(_Z_M)
    near = np.array([grip_radius + 0.002 + _CAPSULE_RADIUS_M, 0.0, _Z_M])
    far = np.array([grip_radius + 0.050, 0.0, _Z_M])
    clearance = club.signed_distance_capsule(near, far, _CAPSULE_RADIUS_M)
    assert clearance == pytest.approx(0.002)


@pytest.mark.unit
def test_capsule_clearance_is_symmetric_in_endpoints() -> None:
    club = _club()
    a = np.array([0.001, 0.0, _Z_M])
    b = np.array([0.10, 0.02, _Z_M + 0.01])
    assert club.signed_distance_capsule(a, b, _CAPSULE_RADIUS_M) == pytest.approx(
        club.signed_distance_capsule(b, a, _CAPSULE_RADIUS_M)
    )


@pytest.mark.unit
def test_capsule_clearance_never_exceeds_endpoint_clearance() -> None:
    """Postcondition: the capsule minimum bounds every sampled centre from above."""
    club = _club()
    a = np.array([0.03, 0.0, 0.02])
    b = np.array([0.0, 0.03, 0.09])
    clearance = club.signed_distance_capsule(a, b, _CAPSULE_RADIUS_M)
    for end in (a, b):
        assert clearance <= club.signed_distance_point(end) - _CAPSULE_RADIUS_M
