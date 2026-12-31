"""Wrist and forearm rates from one relative angular velocity (#17824).

All trajectories are synthetic, with joint angles and rates known in closed form.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist import SIDE_SIGN
from src.shared.python.anatomical_angles.wrist_release import (
    WRIST_LABELS,
    wrist_release,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

TIMES = np.arange(201) * 0.002
RECEIPT = "synthetic"


def _joint(angles: np.ndarray, side: str) -> np.ndarray:
    return Rotation.from_euler("ZXY", angles * SIDE_SIGN[side]).as_matrix()


def _angles() -> tuple[np.ndarray, np.ndarray]:
    """Smooth (flexion, deviation, axial) angles and their exact rates."""
    amp, freq = np.array([0.5, -0.4, 0.3]), np.array([5.0, 8.0, 6.0])
    phase = TIMES[:, None] * freq
    return amp * np.sin(phase), amp * freq * np.cos(phase)


def _chain(side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Humerus, forearm and hand; the whole arm also turns in the world."""
    angles, _ = _angles()
    arm = Rotation.from_rotvec(TIMES[:, None] * np.array([2.0, -1.0, 4.0]))
    humerus = arm.as_matrix()
    elbow = np.column_stack([0.3 + 0 * TIMES, 0.05 + 0 * TIMES, 2.0 * TIMES])
    forearm = humerus @ _joint(elbow, side)
    return humerus, forearm, forearm @ _joint(angles, side)


@pytest.mark.parametrize("side", ["L", "R"])
def test_recovers_angles_and_rates_for_both_sides(side: str) -> None:
    angles, rates = _angles()
    out = wrist_release(TIMES, *_chain(side), side, receipt_path=RECEIPT)
    np.testing.assert_allclose(out.flexion_rad, angles[:, 0], atol=1e-9)
    np.testing.assert_allclose(out.ulnar_deviation_rad, angles[:, 1], atol=1e-9)
    np.testing.assert_allclose(out.pronation_rad, 2.0 * TIMES, atol=1e-9)
    inner = slice(1, -1)
    np.testing.assert_allclose(
        out.flexion_rate_rad_s[inner], rates[inner, 0], atol=2e-3
    )
    np.testing.assert_allclose(
        out.ulnar_deviation_rate_rad_s[inner], rates[inner, 1], atol=2e-3
    )
    np.testing.assert_allclose(out.pronation_rate_rad_s[inner], 2.0, atol=1e-6)


def test_helical_rate_is_the_relative_rotation_about_its_own_axis() -> None:
    """A wrist turning about one oblique fixed axis has that axis and speed."""
    axis = np.array([2.0, -1.0, 2.0]) / 3.0
    forearm = Rotation.from_rotvec(TIMES[:, None] * np.array([3.0, 1.0, 0.0]))
    hand = forearm * Rotation.from_rotvec(TIMES[:, None] * 6.0 * axis)
    out = wrist_release(
        TIMES,
        np.tile(np.eye(3), (len(TIMES), 1, 1)),
        forearm.as_matrix(),
        hand.as_matrix(),
        "L",
        receipt_path=RECEIPT,
    )
    np.testing.assert_allclose(out.helical_rate_rad_s, 6.0, atol=1e-9)
    np.testing.assert_allclose(
        out.helical_axis_forearm, np.tile(axis, (len(TIMES), 1)), atol=1e-9
    )


def test_locked_wrist_has_no_helical_axis() -> None:
    humerus, forearm, _ = _chain("L")
    out = wrist_release(TIMES, humerus, forearm, forearm, "L", receipt_path=RECEIPT)
    np.testing.assert_allclose(out.helical_rate_rad_s, 0.0, atol=1e-9)
    assert np.isnan(out.helical_axis_forearm).all()


def test_missing_and_singular_frames_stay_unavailable() -> None:
    humerus, forearm, hand = _chain("R")
    hand = hand.copy()
    hand[50] = np.nan
    hand[100] = forearm[100] @ _joint(np.array([0.2, np.pi / 2, 0.1]), "R")
    out = wrist_release(TIMES, humerus, forearm, hand, "R", receipt_path=RECEIPT)
    assert np.isnan(out.flexion_rad[[50, 100]]).all()
    assert np.isnan(out.ulnar_deviation_rad[50])
    assert out.ulnar_deviation_rad[100] == pytest.approx(np.pi / 2, abs=1e-6)
    assert np.isnan(out.flexion_rate_rad_s[[50, 100]]).all()
    assert np.isfinite(out.flexion_rad[[49, 51]]).all()
    assert np.isfinite(out.pronation_rad).all()


def test_every_component_has_coaching_and_isb_labels() -> None:
    assert set(WRIST_LABELS) == {"flexion", "ulnar_deviation", "pronation"}
    assert WRIST_LABELS["flexion"].coaching == "Bow (+) / Cup (-)"
    assert WRIST_LABELS["ulnar_deviation"].coaching == "Uncock (+) / Cock (-)"
    assert WRIST_LABELS["pronation"].isb == "Pronation (+) / Supination (-)"


def test_rejects_mismatched_series_and_unknown_side() -> None:
    humerus, forearm, hand = _chain("L")
    with pytest.raises(ValueError, match="same number of frames"):
        wrist_release(TIMES, humerus, forearm, hand[:-1], "L", receipt_path=RECEIPT)
    with pytest.raises(ValueError, match="side"):
        wrist_release(TIMES, humerus, forearm, hand, "lead", receipt_path=RECEIPT)
