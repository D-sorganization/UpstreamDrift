"""Held-out gate for a bounded trail-hand pivot on the grip posterior (#18292).

Synthetic geometry only. The club frame origin is on the shaft, +y down it.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.grip_fit import wrist_rotation
from src.shared.python.motion_matching.grip_posterior import (
    GripPosteriorPrior,
    SwingGripObservation,
    fit_grip_posterior,
    select_trail_pivot,
)

pytestmark = pytest.mark.unit

BASE = Rotation.from_euler("x", -90, degrees=True).as_matrix()
RANGES = np.array([[-90, 90], [-40, 25], [-70, 70]], dtype=float)
#: Trail hand frame in the club frame: wrist 35 mm off the shaft axis.
GRIP = np.eye(4)
GRIP[:3, 3] = (0.035, 0.05, 0.0)
TIME = np.linspace(0, 1, 11)


def _swing(swing_id, pivot_deg=None, *, cock_deg=0.0):
    """Marked trail-hand and club poses, optionally pivoting about the shaft."""
    club = np.tile(np.eye(4), (TIME.size, 1, 1))
    club[:, :3, :3] = Rotation.from_euler("z", TIME[:, None]).as_matrix()
    club[:, :3, 3] = np.column_stack((TIME, TIME**2, -TIME))
    turn = np.tile(np.eye(4), (TIME.size, 1, 1))
    angles = np.zeros(TIME.size) if pivot_deg is None else pivot_deg
    turn[:, :3, :3] = Rotation.from_euler("y", angles[:, None], True).as_matrix()
    wrist = np.tile((0.0, cock_deg, 10.0), (TIME.size, 1))
    return SwingGripObservation(
        swing_id,
        "ik_matching",
        club @ turn @ GRIP,
        club,
        0,
        0.005,
        1e-3,
        forearm_to_hand=wrist_rotation(np.deg2rad(wrist), BASE),
        wrist_base=BASE,
    )


@pytest.fixture(scope="module")
def posterior():
    prior = GripPosteriorPrior(mean_translation_m=-GRIP[:3, 3])
    fitted = fit_grip_posterior([_swing("a"), _swing("b")], prior=prior)
    assert fitted.overall_passed, "a failed fit would reject every pivot"
    return fitted


def _select(posterior, swing, pivot, **change):
    options = {"ranges_deg": RANGES, "bound_deg": 4.0, "point_budget_m": 0.004}
    return select_trail_pivot(posterior, [(swing, pivot)], **(options | change))


def test_pivot_needs_independent_improvement_within_the_bound(posterior):
    pivot = 3 * TIME

    assert _select(posterior, _swing("h", pivot), pivot)
    assert not _select(posterior, _swing("h"), pivot), "rigid marks: no gain"
    assert not _select(posterior, _swing("h", pivot), 2 * pivot), "over bound"


def test_pivot_carries_the_off_axis_wrist_with_it(posterior):
    """Orientation alone improving is not enough: the wrist must follow."""
    pivot = 3 * TIME
    swing = _swing("h", pivot)
    stayed = swing.hand_poses_world.copy()
    stayed[:, :3, 3] = _swing("h").hand_poses_world[:, :3, 3]
    unmoved = replace(swing, hand_poses_world=stayed)

    assert not _select(posterior, unmoved, pivot, point_budget_m=0.001)


def test_pivot_rejects_a_wrist_past_its_stops(posterior):
    pivot = 3 * TIME

    assert not _select(posterior, _swing("h", pivot, cock_deg=60.0), pivot)


def test_pivot_gate_stays_shut_without_evidence(posterior):
    options = {"ranges_deg": RANGES, "bound_deg": 4.0, "point_budget_m": 0.004}
    assert not select_trail_pivot(posterior, [], **options)
    failed = replace(posterior, overall_passed=False)
    assert not _select(failed, _swing("h", 3 * TIME), 3 * TIME)


def test_pivot_requires_marked_wrist_data(posterior):
    swing = replace(_swing("h"), marked_reference=False)
    with pytest.raises(ValueError, match="marked"):
        _select(posterior, swing, 0 * TIME)
    swing = replace(_swing("h"), forearm_to_hand=None)
    with pytest.raises(ValueError, match="forearm_to_hand"):
        _select(posterior, swing, 0 * TIME)
    with pytest.raises(ValueError, match="pivot"):
        _select(posterior, _swing("h"), np.zeros(3))
