"""Independent landmark fixtures for the panel gates in #18392."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles import wrist

pytestmark = pytest.mark.unit


def sample(side="R", flex=0, ulnar=0, roll=0, centre=0, **changes):
    # Mirror the physical points, independently of the decoder sign table.
    mirror = np.diag([1, 1, 1 if side == "R" else -1])
    arm = mirror @ Rotation.from_euler("y", roll, degrees=True).as_matrix()
    hand = arm @ Rotation.from_euler("ZX", [flex, ulnar], degrees=True).as_matrix()
    origin = np.array([0.2, -0.4, 1.0])
    points = {
        "elbow": origin + arm @ [0, 0.25, 0],
        "radial": origin + arm @ [0, 0, 0.03],
        "ulnar": origin + arm @ [0, 0, -0.03],
        "index": origin + hand @ [0, -0.1, 0.025],
        "little": origin + hand @ [0, -0.1, -0.025],
        "hinge": origin + [centre, 0, 0],
    }
    return wrist.landmark_wrist(side, **(points | changes), receipt_path="fixture")


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize(
    "flex,ulnar", [(0, 0), (30, 0), (0, 30), (-30, 0), (0, -30), (20, -15)]
)
@pytest.mark.parametrize("roll", [0, 65])
def test_axes(side, flex, ulnar, roll):
    result = sample(side, flex, ulnar, roll)
    a = result.angles
    got = [a.flexion_deg[0], a.ulnar_deviation_deg[0], a.axial_rotation_deg[0]]
    assert np.max(np.abs(np.subtract(got, [flex, ulnar, 0]))) < 0.5
    assert a.observability == "paired_landmarks"


def test_independent_hinge_and_unclamped_range():
    assert not sample(centre=0.009).centre_flag
    assert not sample().range_flag
    out = sample(centre=0.011, flex=110)
    assert out.centre_flag and out.range_flag
    assert out.centre_error_m == pytest.approx(0.011)
    assert out.angles.flexion_deg[0] == pytest.approx(110)


@pytest.mark.parametrize("bad", [np.zeros(2), [np.nan, 0, 0], [0.2, -0.4, 0.97]])
def test_bad_radial(bad):
    with pytest.raises(ValueError):
        sample(radial=bad)


@pytest.mark.parametrize("side", ["L", "R"])
def test_radial_and_ulnar_thresholds_are_distinct(side):
    assert sample(side, ulnar=-25).range_flag
    assert not sample(side, ulnar=25).range_flag
    assert sample(side, ulnar=90).range_flag


@pytest.mark.parametrize("side", ["L", "R"])
def test_coupled_limit_inside_axis_box_preserves_landmarks(side):
    out = sample(side, flex=60, ulnar=-15, roll=55, centre=0.011)
    assert out.range_flag and out.centre_flag
    assert out.coupled_q == pytest.approx(1.4625)
    assert out.angles.flexion_deg[0] == pytest.approx(60)
    assert out.angles.ulnar_deviation_deg[0] == pytest.approx(-15)
    assert not sample(side, flex=60, ulnar=15).range_flag
    assert sample(side, ulnar=90).coupled_q is None


def test_collinear_styloids_are_rejected():
    with pytest.raises(ValueError, match="nonzero"):
        sample(elbow=[0.2, -0.4, 1.25])
