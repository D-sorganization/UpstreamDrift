"""Unit tests for Stage B3 PR 3 physics conservation & sign checks (#16066)."""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.qc_gates.physics_conservation_gate import (
    GOLF_BALL_MASS_KG,
    GOLF_BALL_RADIUS_M,
    PhysicsGateResult,
    check_clubface_ball_contact,
    check_lead_cop_and_grf_shift,
    check_post_impact_ballistics,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


class TestLeadCopAndGrfShift:
    """Tests for check_lead_cop_and_grf_shift."""

    def test_passes_for_loaded_leadward_cop_and_rising_lead_share(self) -> None:
        times = np.linspace(0.0, 0.25, 11)
        cop = np.linspace(-0.04, 0.05, 11)
        lead_fz = np.linspace(220.0, 520.0, 11)
        trail_fz = np.linspace(500.0, 200.0, 11)

        result = check_lead_cop_and_grf_shift(times, cop, lead_fz, trail_fz)

        assert isinstance(result, PhysicsGateResult)
        assert result.passed is True
        assert result.metrics["cop_shift_m"] == pytest.approx(0.09)
        assert result.metrics["lead_share_delta"] > 0.05

    def test_respects_early_downswing_window_bounds(self) -> None:
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        # Outside window [0.1, 0.3] values regress, inside window they shift leadward
        cop = np.array([0.10, -0.02, 0.01, 0.04, -0.05])
        lead_fz = np.array([600.0, 200.0, 350.0, 500.0, 100.0])
        trail_fz = np.array([100.0, 500.0, 350.0, 200.0, 600.0])

        result = check_lead_cop_and_grf_shift(
            times,
            cop,
            lead_fz,
            trail_fz,
            window_start_s=0.1,
            window_end_s=0.3,
        )

        assert result.passed is True
        assert result.metrics["cop_shift_m"] == pytest.approx(0.06)

    def test_fails_closed_when_cop_shifts_trailward_with_measured_value(self) -> None:
        times = np.linspace(0.0, 0.2, 6)
        cop = np.linspace(0.03, -0.02, 6)
        lead_fz = np.linspace(250.0, 450.0, 6)
        trail_fz = np.linspace(450.0, 250.0, 6)

        result = check_lead_cop_and_grf_shift(times, cop, lead_fz, trail_fz)

        assert result.passed is False
        assert "-0.0500" in result.reason
        assert result.metrics["cop_shift_m"] == pytest.approx(-0.05)

    def test_fails_closed_when_lead_grf_share_drops(self) -> None:
        times = np.linspace(0.0, 0.2, 6)
        cop = np.linspace(-0.02, 0.04, 6)
        lead_fz = np.linspace(480.0, 240.0, 6)
        trail_fz = np.linspace(240.0, 480.0, 6)

        result = check_lead_cop_and_grf_shift(times, cop, lead_fz, trail_fz)

        assert result.passed is False
        assert "lead_share_delta" in result.reason
        assert result.metrics["lead_share_delta"] < 0.0

    def test_fails_closed_when_force_plate_unloaded_or_empty(self) -> None:
        times = np.linspace(0.0, 0.2, 5)
        cop = np.linspace(-0.02, 0.04, 5)
        unloaded = np.zeros(5)

        unloaded_res = check_lead_cop_and_grf_shift(times, cop, unloaded, unloaded)
        empty_res = check_lead_cop_and_grf_shift([], [], [], [])
        nan_res = check_lead_cop_and_grf_shift(
            [0.0, 0.1], [0.0, float("nan")], [300.0, 400.0], [400.0, 300.0]
        )

        assert unloaded_res.passed is False
        assert "0.00" in unloaded_res.reason
        assert empty_res.passed is False
        assert nan_res.passed is False


class TestClubfaceBallContact:
    """Tests for check_clubface_ball_contact."""

    def test_passes_when_min_surface_gap_within_tolerance(self) -> None:
        ball = np.array([0.0, 0.0, GOLF_BALL_RADIUS_M])
        # Closest approach at x = ball_radius + 0.002 m => 2.0 mm surface gap
        clubface = np.array(
            [
                [-0.20, 0.0, GOLF_BALL_RADIUS_M],
                [GOLF_BALL_RADIUS_M + 0.002, 0.0, GOLF_BALL_RADIUS_M],
                [0.25, 0.0, GOLF_BALL_RADIUS_M],
            ]
        )

        result = check_clubface_ball_contact(clubface, ball, max_surface_gap_m=0.005)

        assert result.passed is True
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(2.0)

    def test_fails_and_reports_exact_min_surface_gap_in_mm(self) -> None:
        ball = np.array([0.0, 0.0, GOLF_BALL_RADIUS_M])
        # Closest approach at 14.5 mm outside ball surface
        clubface = np.array(
            [
                [-0.10, 0.0, GOLF_BALL_RADIUS_M],
                [0.0, 0.0, GOLF_BALL_RADIUS_M + GOLF_BALL_RADIUS_M + 0.0145],
                [0.10, 0.0, GOLF_BALL_RADIUS_M],
            ]
        )

        result = check_clubface_ball_contact(clubface, ball, max_surface_gap_m=0.005)

        assert result.passed is False
        assert "14.500 mm" in result.reason
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(14.5)

    def test_fails_closed_on_empty_or_non_finite_positions(self) -> None:
        empty_res = check_clubface_ball_contact(np.empty((0, 3)), [0.0, 0.0, 0.0])
        nan_res = check_clubface_ball_contact(
            [[0.0, 0.0, float("nan")]], [0.0, 0.0, 0.0]
        )

        assert empty_res.passed is False
        assert nan_res.passed is False


class TestPostImpactBallistics:
    """Tests for check_post_impact_ballistics."""

    def test_passes_for_airborne_trajectory_and_impulse_agreement(self) -> None:
        ball_pos = np.array(
            [
                [0.0, 0.0, 0.02],
                [5.0, 0.0, 1.80],
                [10.0, 0.0, 3.10],
            ]
        )
        v_before = np.array([0.0, 0.0, 0.0])
        v_after = np.array([60.0, 0.0, 18.0])
        impulse = GOLF_BALL_MASS_KG * (v_after - v_before)

        result = check_post_impact_ballistics(ball_pos, v_before, v_after, impulse)

        assert result.passed is True
        assert result.metrics["displacement_m"] > 1.0
        assert result.metrics["apex_rise_m"] == pytest.approx(3.08)
        assert result.metrics["impulse_residual_ns"] == pytest.approx(0.0)

    def test_fails_when_ball_not_airborne_or_stationary(self) -> None:
        ball_pos = np.array([[0.0, 0.0, 0.02], [0.2, 0.0, 0.02]])
        v_before = np.zeros(3)
        v_after = np.array([40.0, 0.0, 10.0])
        impulse = GOLF_BALL_MASS_KG * v_after

        result = check_post_impact_ballistics(ball_pos, v_before, v_after, impulse)

        assert result.passed is False
        assert "displacement_m" in result.reason
        assert "apex_rise_m" in result.reason

    def test_fails_when_impulse_momentum_residual_exceeds_tolerance(self) -> None:
        ball_pos = np.array([[0.0, 0.0, 0.02], [4.0, 0.0, 1.50]])
        v_before = np.zeros(3)
        v_after = np.array([50.0, 0.0, 15.0])
        wrong_impulse = np.array([1.0, 0.0, 0.0])

        result = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            wrong_impulse,
            impulse_tol_ns=0.05,
        )

        assert result.passed is False
        assert "impulse_residual_ns" in result.reason
        assert result.metrics["impulse_residual_ns"] > 0.05
