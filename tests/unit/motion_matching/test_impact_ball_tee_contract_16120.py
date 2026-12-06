"""#16120: ``ImpactForce.at_address`` gates the ball on the lane ground plane.

The passage replay centred the ball at the address face-centre height and
copied that height blindly; nothing checked it against the lane's calibrated
ground. The plan now requires the ground plane and fails closed when the
implied tee height leaves [0, 101.6 mm] (buried or floating). The bundle
side resolves the plane from the run spec's own calibrated contact ground.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.motion_matching.impact_force import ImpactForce
from src.shared.python.motion_matching.same_input.reference import (
    _spec_ground_height_m,
)

pytestmark = pytest.mark.unit

GROUND_M = 0.00026  # driver-capture lane ground (+0.26 mm, #16120)


def _plan() -> ImpactForce:
    return ImpactForce(
        frame="face",
        point_in_frame=np.zeros(3),
        axis_in_frame=np.array([0.0, -1.0, 0.0]),
        t_start_s=1.0,
        swing_span_s=(0.0, 2.0),
    )


def _poses(face_z_m: float):  # noqa: ANN202
    pose = np.eye(4)
    pose[:3, 3] = (0.15, 0.03, face_z_m)
    return lambda _q: {"face": pose}


def test_at_address_requires_the_lane_ground_plane() -> None:
    with pytest.raises(TypeError):
        _plan().at_address(np.zeros(1), _poses(0.05))


def test_a_legal_tee_keeps_the_capture_impact_placement() -> None:
    plan = _plan().at_address(np.zeros(1), _poses(0.1099), ground_height_m=GROUND_M)
    assert plan.trigger == "passage" and not plan.scheduled
    np.testing.assert_allclose(plan.passage_point_m, [0.15, 0.03, 0.1099])
    assert plan.ball_centre_m[2] == pytest.approx(0.1099)
    assert plan.ball_centre_m[2] - BALL_RADIUS_M >= GROUND_M


def test_the_check_runs_against_the_lane_ground_not_z_zero() -> None:
    # Face centre 50 mm above z=0 but the lane ground at 49 mm puts the ball
    # bottom 20.3 mm into the ground; a plane-blind check would pass it.
    with pytest.raises(ValueError, match=r"-20\.3 mm"):
        _plan().at_address(np.zeros(1), _poses(0.05), ground_height_m=0.049)


def test_the_buried_driver_replay_fails_closed() -> None:
    """Issue table, row 1: centre -5.6 mm -> 27 mm below ground (buried)."""
    with pytest.raises(ValueError, match=r"-27\.2 mm"):
        _plan().at_address(np.zeros(1), _poses(-0.0056), ground_height_m=GROUND_M)


def test_the_floating_driver_replay_fails_closed() -> None:
    """Issue table, row 3: centre +170.4 mm -> no legal tee holds it."""
    with pytest.raises(ValueError, match=r"\+148\.8 mm"):
        _plan().at_address(np.zeros(1), _poses(0.1704), ground_height_m=GROUND_M)


def test_the_ladder_ball_at_the_resting_height_is_accepted() -> None:
    plan = _plan().at_address(
        np.zeros(1), _poses(GROUND_M + BALL_RADIUS_M), ground_height_m=GROUND_M
    )
    assert plan.ball_centre_m[2] == pytest.approx(GROUND_M + BALL_RADIUS_M)


# --- bundle ground resolution (same_input closed_loop re-address) -----------


def test_spec_ground_reads_the_calibrated_plane() -> None:
    document = {"contact": {"ground": {"height_m": GROUND_M}}}
    assert _spec_ground_height_m(document) == pytest.approx(GROUND_M)


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"contact": {}},
        {"contact": {"ground": {}}},
        {"contact": {"ground": {"height_m": None}}},
        {"contact": {"ground": {"height_m": float("nan")}}},
    ],
)
def test_an_uncalibrated_spec_ground_fails_closed(document: dict) -> None:
    with pytest.raises(ValueError, match="ground"):
        _spec_ground_height_m(document)
