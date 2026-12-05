"""Swept face-ball contact detection between motion samples (#16082 PR-C1)."""

import math

import numpy as np
import pytest

from src.shared.python.impact import FaceSample, sweep_face_ball_contact
from src.shared.python.model_appearance.ball import BALL_RADIUS_M

pytestmark = pytest.mark.unit

DT = 1.0 / 120.0
FACE_R = 0.045


def _samples(x0: float, x1: float, y: float = 0.0, z: float = 0.30):
    before = FaceSample(
        time_s=1.0,
        face_centre_m=(x0, y, z),
        face_normal_m=(1.0, 0.0, 0.0),
        face_radius_m=FACE_R,
    )
    after = FaceSample(
        time_s=1.0 + DT,
        face_centre_m=(x1, y, z),
        face_normal_m=(1.0, 0.0, 0.0),
        face_radius_m=FACE_R,
    )
    return before, after


def test_head_on_contact_time_matches_analytic():
    before, after = _samples(-0.05, 0.03)
    ball = (0.05, 0.0, 0.30)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=ball)
    expected = (0.10 - BALL_RADIUS_M) / 0.08
    assert hit is not None
    assert hit.fraction_in_interval == pytest.approx(expected, abs=2e-4)
    assert hit.time_s == pytest.approx(1.0 + DT * expected, abs=2e-6)
    assert hit.closing_speed_mps == pytest.approx(0.08 / DT, rel=1e-9)
    assert hit.contact_normal_m == pytest.approx(np.array([1.0, 0.0, 0.0]), abs=1e-9)
    assert hit.contact_point_m == pytest.approx(
        np.array(ball) - BALL_RADIUS_M * hit.contact_normal_m, abs=1e-6
    )


def test_no_contact_when_face_passes_outside_the_disc():
    before, after = _samples(0.0, 0.06, y=0.10)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=(0.03, 0.0, 0.30))
    assert hit is None


def test_contact_between_samples_is_located():
    # Ball grazes the disc rim mid-interval: both samples alone report a miss.
    before, after = _samples(0.0, 0.06, y=FACE_R + 0.015)
    gap = math.sqrt(BALL_RADIUS_M**2 - 0.015**2)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=(0.03, 0.0, 0.30))
    assert hit is not None
    assert hit.fraction_in_interval == pytest.approx((0.03 - gap) / 0.06, abs=2e-4)
    assert 0.0 < hit.fraction_in_interval < 1.0


def test_penetrating_first_sample_reports_interval_start():
    before, after = _samples(0.04, 0.05)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=(0.05, 0.0, 0.30))
    assert hit is not None
    assert hit.fraction_in_interval == pytest.approx(0.0, abs=1e-12)
    assert hit.time_s == pytest.approx(1.0)


def test_receding_face_after_passage_is_not_contact():
    # Face already past the ball at both samples with a miss at entry is
    # covered by the lateral test; here the disc never reaches the ball.
    before, after = _samples(0.06, 0.07)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=(0.03, 0.0, 0.30))
    assert hit is None


def test_sample_interval_beyond_one_sixtieth_is_rejected():
    before = FaceSample(0.0, (0, 0, 0.3), (1, 0, 0), FACE_R)
    after = FaceSample(1.0 / 30.0, (0.05, 0, 0.3), (1, 0, 0), FACE_R)
    with pytest.raises(ValueError, match="1/60"):
        sweep_face_ball_contact(before, after, ball_centre_m=(0.1, 0, 0.3))


def test_non_increasing_sample_times_are_rejected():
    before, after = _samples(0.0, 0.01)
    swapped = (after, before)
    with pytest.raises(ValueError):
        sweep_face_ball_contact(*swapped, ball_centre_m=(0.2, 0, 0.3))


def test_face_sample_requires_unit_normal_and_finite_geometry():
    with pytest.raises(ValueError):
        FaceSample(0.0, (0, 0, 0.3), (2, 0, 0), FACE_R)
    with pytest.raises(ValueError):
        FaceSample(0.0, (0, float("nan"), 0.3), (1, 0, 0), FACE_R)
    with pytest.raises(ValueError):
        FaceSample(0.0, (0, 0, 0.3), (1, 0, 0), 0.0)
