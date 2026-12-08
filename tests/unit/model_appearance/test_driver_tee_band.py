"""#16386: a driver address ball sits on a tee 35-55 mm above the ground.

``capture_impact`` reports the address ball at the face centre; the replay
holds the ball wherever that path puts it between the ground and the Rules of
Golf maximum. For a driver the realistic address tee is 35-55 mm, so the
settings declare the band and the replay clamps a path that misses it.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.model_appearance.ball_strike import (
    BallStrikeSettings,
    TeeBand,
    load_ball_strike_settings,
    strike_ball_centre,
)

pytestmark = pytest.mark.unit

FLOOR_M = BALL_RADIUS_M  # ground 0 + ball radius
NORMAL = (1.0, 0.0, 0.0)


def _strike(face_z_m: float, *, min_m: float, max_m: float):
    nominal = (BALL_RADIUS_M, 0.0, face_z_m)
    return strike_ball_centre(
        [0.0, 1.0],
        np.array([[0.0, 0.0, face_z_m], [0.0, 0.0, face_z_m]]),
        np.array([NORMAL, NORMAL]),
        nominal,
        tee_band_m=TeeBand(min_m=min_m, max_m=max_m),
        max_shift_m=0.15,
    )


def test_the_driver_tee_band_is_claimed_by_the_settings() -> None:
    settings = load_ball_strike_settings()
    assert settings.tee_min_m("driver") == pytest.approx(0.035)
    assert settings.tee_limit_m("driver") == pytest.approx(0.055)


def test_an_iron_keeps_the_ball_on_the_ground() -> None:
    settings = load_ball_strike_settings()
    assert settings.tee_min_m("iron7") == 0.0
    assert settings.tee_limit_m("iron7") == 0.0


def test_a_low_face_path_is_lifted_onto_the_minimum_tee() -> None:
    placed = _strike(FLOOR_M, min_m=0.035, max_m=0.055)
    assert placed.tee_height_m == pytest.approx(0.035)
    assert placed.height_limited_m > 0.0


def test_a_high_face_path_is_held_under_the_maximum_tee() -> None:
    placed = _strike(FLOOR_M + 0.07, min_m=0.035, max_m=0.055)
    assert placed.tee_height_m == pytest.approx(0.055)
    assert placed.height_limited_m < 0.0


def test_the_zeros_leave_a_ground_ball_alone() -> None:
    placed = _strike(FLOOR_M, min_m=0.0, max_m=0.0)
    assert placed.tee_height_m == pytest.approx(0.0)
    assert placed.height_limited_m == pytest.approx(0.0)


def test_the_minimum_cannot_exceed_the_maximum() -> None:
    with pytest.raises(ValueError, match="min_tee_height_m"):
        BallStrikeSettings(
            "strike",
            0.02,
            0.15,
            {"default": 0.05},
            {"default": 0.06},
        )


def test_the_minimum_is_optional_for_existing_callers() -> None:
    settings = BallStrikeSettings("strike", 0.02, 0.15, {"default": 0.05})
    assert settings.tee_min_m("anything") == 0.0
    assert settings.tee_min_m("driver") == 0.0


@pytest.mark.parametrize("bad_m", [-1e-3, float("nan")])
def test_a_bad_minimum_is_rejected(bad_m: float) -> None:
    with pytest.raises(ValueError, match="min_tee_height_m"):
        BallStrikeSettings("strike", 0.02, 0.15, {"default": 0.05}, {"default": bad_m})
