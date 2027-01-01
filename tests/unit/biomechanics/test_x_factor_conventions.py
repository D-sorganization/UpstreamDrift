"""Dual-convention X-Factor and stretch from synthetic trunk rotations (#17824)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.x_factor_conventions import (
    XFactorConvention,
    x_factor_series,
    x_factor_stretch,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

HORIZONTAL = XFactorConvention.HORIZONTAL_PROJECTION
CARDAN = XFactorConvention.CARDAN_AXIAL
TIMES = np.arange(101) * 0.01
#: ISB axes at address in a Z-up world: X anterior, Y up, Z to the right.
ISB = np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def _trunk(turn_rad: np.ndarray, lean_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Pelvis leaning forward, thorax turned about the leaning pelvis axis."""
    pelvis = Rotation.from_euler("y", lean_rad).as_matrix() @ ISB
    thorax = pelvis @ Rotation.from_euler("y", turn_rad[:, None]).as_matrix()
    return np.tile(pelvis, (len(turn_rad), 1, 1)), thorax


def test_upright_trunk_gives_the_same_x_factor_in_both_conventions() -> None:
    turn = np.radians(np.linspace(0.0, -50.0, len(TIMES)))
    series = x_factor_series(TIMES, *_trunk(turn, 0.0), "right")
    for convention in XFactorConvention:
        np.testing.assert_allclose(series[convention], -np.degrees(turn), atol=1e-6)


def test_leaning_trunk_separates_the_conventions_analytically() -> None:
    lean, turn = np.radians(35.0), np.radians(np.linspace(0.0, -50.0, len(TIMES)))
    series = x_factor_series(TIMES, *_trunk(turn, lean), "right")
    np.testing.assert_allclose(series[CARDAN], -np.degrees(turn), atol=1e-6)
    expected = -np.degrees(np.arctan2(np.sin(turn) * np.cos(lean), np.cos(turn)))
    np.testing.assert_allclose(series[HORIZONTAL], expected, atol=1e-6)
    assert series[CARDAN][-1] - series[HORIZONTAL][-1] > 3.0


def test_left_handed_backswing_is_also_positive() -> None:
    turn = np.radians(np.linspace(0.0, 50.0, len(TIMES)))
    series = x_factor_series(TIMES, *_trunk(turn, 0.3), "left")
    assert min(values[-1] for values in series.values()) > 30.0


def test_stretch_is_the_transition_peak_minus_the_same_series_at_top() -> None:
    values = 45.0 - 400.0 * (TIMES - 0.52) ** 2
    result = x_factor_stretch(TIMES, values, top_s=0.455, transition_end_s=0.6)
    at_top = float(np.interp(0.455, TIMES, values))
    assert result.at_top_deg == pytest.approx(at_top)
    assert result.peak_deg == pytest.approx(45.0)
    assert result.stretch_deg == pytest.approx(45.0 - at_top)
    assert result.peak_time_s == pytest.approx(0.52)


def test_stretch_ignores_values_outside_the_transition() -> None:
    values = np.where(TIMES > 0.6, 90.0, 40.0 - 10.0 * TIMES)
    values[TIMES < 0.4] = 80.0
    result = x_factor_stretch(TIMES, values, top_s=0.45, transition_end_s=0.6)
    assert result.stretch_deg == pytest.approx(0.0)
    assert result.peak_time_s == pytest.approx(0.45)


def test_missing_transition_frame_is_an_error_not_a_smaller_stretch() -> None:
    values = 45.0 - 400.0 * (TIMES - 0.52) ** 2
    values[52] = np.nan
    with pytest.raises(ValueError, match="missing"):
        x_factor_stretch(TIMES, values, top_s=0.45, transition_end_s=0.6)


@pytest.mark.parametrize("window", [(0.6, 0.45), (-0.1, 0.5), (0.5, 1.5)])
def test_rejects_a_window_outside_the_capture(window: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="transition"):
        x_factor_stretch(
            TIMES, np.ones(len(TIMES)), top_s=window[0], transition_end_s=window[1]
        )
