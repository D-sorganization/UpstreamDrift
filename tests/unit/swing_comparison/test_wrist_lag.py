"""Synthetic wrist-channel warp and measurement contracts for #17883."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from src.shared.python.swing_comparison.operator_phase import SwingPhases
from src.shared.python.swing_comparison.wrist_lag import apply_wrist_lag, measure_lag

pytestmark = pytest.mark.unit


def grid() -> SwingPhases:
    return SwingPhases(np.linspace(0, 1, 101, dtype=np.float64), 40, 80)


@given(st.floats(-12, 12))
def test_anchors_peak_offset_and_one_way_clock(delta: float) -> None:
    g = grid()
    t = g.phase
    base = (t - 0.4) ** 2
    out = apply_wrist_lag(g, base, lag_delta_deg=delta)
    np.testing.assert_array_equal(
        out.ulnar_deviation_rad[[0, 80, 100]], base[[0, 80, 100]]
    )
    assert out.ulnar_deviation_rad[g.top] == pytest.approx(-np.deg2rad(delta))
    assert np.all(np.diff(out.source_phase) > 0)
    np.testing.assert_array_equal(out.source_phase[:41], t[:41])
    np.testing.assert_array_equal(out.source_phase[80:], t[80:])
    assert out.source_phase[60] == pytest.approx(0.6 - 0.04 * delta / 12)
    np.testing.assert_allclose(
        out.ulnar_deviation_rad,
        (out.source_phase - 0.4) ** 2 - np.deg2rad(delta) * g.window(),
        atol=2e-15,
    )
    np.testing.assert_array_equal(base, (t - 0.4) ** 2)


def test_pure_phase_shift_records_earlier_and_later_release() -> None:
    g = grid()
    base = g.phase - 0.8
    shifts = []
    for fraction in (-0.1, 0.0, 0.1):
        out = apply_wrist_lag(g, base, lag_delta_deg=0, release_shift_fraction=fraction)
        measured = measure_lag(g, base, out.ulnar_deviation_rad)
        assert measured.achieved_peak_lag_phase == 0.4
        assert measured.peak_wrist_torque_nm is None
        assert measured.achieved_release_phase is not None
        shifts.append(measured.achieved_release_phase)
        if fraction == 0:
            np.testing.assert_array_equal(out.ulnar_deviation_rad, base)
            assert not np.shares_memory(out.ulnar_deviation_rad, base)
    assert shifts[0] < 0.6 < shifts[2]
    assert shifts[1] == pytest.approx(0.6)


def test_remeasure_after_projection_and_only_report_observed_torque() -> None:
    g = SwingPhases(np.array([0.0, 0.14, 0.28, 0.43, 0.49, 0.65, 0.7, 1.0]), 2, 6)
    hinge = np.deg2rad([0, -10, -30, -42, -36, -12, 0, 20])
    result = measure_lag(
        g, hinge * 0.5, hinge, wrist_torque_nm=np.array([0, 2, -9, 1, 8, 4, 3, 1])
    )
    assert result.achieved_peak_lag_phase == 0.43
    assert result.achieved_release_phase == pytest.approx(0.59)
    assert result.lag_delta_deg == pytest.approx(21)
    assert result.peak_wrist_torque_nm == 9
    flat = measure_lag(g, hinge, np.zeros(8))
    assert flat.achieved_release_phase is None
    assert flat.achieved_peak_lag_phase is None


@pytest.mark.parametrize("knot,side", [(0.0, 1), (0.4, -1), (0.4, 1), (0.8, -1)])
def test_offset_and_warp_leave_boundary_jets_unchanged(knot: float, side: int) -> None:
    near = knot + side * np.array([1e-4, 2e-4])
    t = np.sort(np.r_[0.0, 0.4, 0.6, 0.8, 1.0, near])
    g = SwingPhases(t, int(np.searchsorted(t, 0.4)), 5)
    out = apply_wrist_lag(g, t, lag_delta_deg=12)
    correction = out.ulnar_deviation_rad - t
    left, right = (
        correction[np.searchsorted(t, near)] - correction[np.searchsorted(t, knot)]
    )
    assert right / left == pytest.approx(8, rel=0.01)


@pytest.mark.parametrize("shift", [0.27, -0.27, 1, np.nan, np.inf, True])
def test_folded_or_invalid_release_clock_rejected(shift: float) -> None:
    g = grid()
    with pytest.raises(ValueError):
        apply_wrist_lag(g, g.phase, lag_delta_deg=12, release_shift_fraction=shift)


def test_reject_sparse_and_invalid_inputs() -> None:
    g = SwingPhases(np.array([0.0, 0.5, 1.0]), 1, 2)
    with pytest.raises(ValueError):
        apply_wrist_lag(g, g.phase, lag_delta_deg=-10)
    with pytest.raises(ValueError):
        apply_wrist_lag(g, g.phase + np.nan, lag_delta_deg=0)
    with pytest.raises(ValueError):
        measure_lag(g, g.phase, g.phase, wrist_torque_nm=np.ones(2))
