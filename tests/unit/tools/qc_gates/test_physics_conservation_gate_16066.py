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

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.25
        )

        assert isinstance(result, PhysicsGateResult)
        assert result.passed is True
        assert result.metrics["cop_shift_m"] == pytest.approx(0.0495)
        assert result.metrics["lead_share_delta"] > 0.05

    def test_respects_early_downswing_window_bounds(self) -> None:
        # Literal doubles: linspace(0, 0.6, 7) yields 0.5000000000000001 at index
        # 5, which would fall outside a 0.5 s window for arithmetic reasons only.
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        # Outside window [0.1, 0.5] the CoP regresses; inside it moves leadward.
        cop = np.array([0.12, -0.04, -0.02, 0.00, 0.02, 0.04, 0.11])
        lead_fz = np.array([100.0, 200.0, 300.0, 350.0, 420.0, 480.0, 600.0])
        trail_fz = np.array([600.0, 500.0, 420.0, 370.0, 320.0, 260.0, 150.0])

        windowed = check_lead_cop_and_grf_shift(
            times,
            cop,
            lead_fz,
            trail_fz,
            window_start_s=0.1,
            window_end_s=0.5,
        )
        assert windowed.passed is True
        # Window is 5 samples (indices 1..5). Both halves take three samples
        # and share the middle one, because a two-sample median is the mean
        # and one outlier would manufacture the shift. median(first three)
        # = -0.02 and median(last three) = 0.02, so the robust shift is 0.04,
        # not the endpoint-only 0.08.
        assert windowed.metrics["cop_shift_m"] == pytest.approx(0.04)
        assert windowed.metrics["cop_shift_endpoint_m"] == pytest.approx(0.08)

        masked_out = check_lead_cop_and_grf_shift(
            times,
            cop,
            lead_fz,
            trail_fz,
            window_start_s=0.55,
            window_end_s=0.6,
        )
        assert masked_out.passed is False
        assert "samples" in masked_out.reason

    def test_fails_closed_when_downswing_window_is_not_supplied(self) -> None:
        times = np.linspace(0.0, 0.25, 11)
        cop = np.linspace(-0.04, 0.05, 11)
        lead_fz = np.linspace(220.0, 520.0, 11)
        trail_fz = np.linspace(500.0, 200.0, 11)

        no_window = check_lead_cop_and_grf_shift(times, cop, lead_fz, trail_fz)
        start_only = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0
        )
        end_only = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_end_s=0.25
        )

        assert no_window.passed is False
        assert "mandatory" in no_window.reason
        assert "window_start_s" in no_window.reason
        assert "window_end_s" in no_window.reason
        assert start_only.passed is False
        assert "window_end_s" in start_only.reason
        assert end_only.passed is False
        assert "window_start_s" in end_only.reason

    def test_fails_closed_on_invalid_window_bounds(self) -> None:
        times = np.linspace(0.0, 0.25, 11)
        cop = np.linspace(-0.04, 0.05, 11)
        lead_fz = np.linspace(220.0, 520.0, 11)
        trail_fz = np.linspace(500.0, 200.0, 11)

        inverted = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.2, window_end_s=0.1
        )
        non_finite = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=float("inf")
        )

        assert inverted.passed is False
        assert "window_end_s" in inverted.reason
        assert non_finite.passed is False

    def test_isolated_last_sample_spike_cannot_certify_leadward_shift(self) -> None:
        times = np.linspace(0.0, 0.4, 9)
        # CoP is flat at 0.00 m for the whole window except a single 20 mm
        # last-sample spike; a lone outlier is not a sustained leadward shift.
        cop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02])
        lead_fz = np.linspace(200.0, 500.0, 9)
        trail_fz = np.linspace(500.0, 200.0, 9)

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.4
        )

        assert result.passed is False
        assert "cop_shift_m" in result.reason
        assert result.metrics["cop_shift_m"] == pytest.approx(0.0)
        assert result.metrics["cop_shift_endpoint_m"] == pytest.approx(0.02)

    def test_first_sample_outlier_in_shortest_window_cannot_certify_trend(
        self,
    ) -> None:
        # MIN_WINDOW_SAMPLES is 5, so this window is the shortest the gate
        # accepts. Its first half is two samples, and the median of two samples
        # is their mean, which lets one outlier manufacture both verdicts.
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        window = {"window_start_s": 0.0, "window_end_s": 0.4}
        result = check_lead_cop_and_grf_shift(
            times,
            np.array([-0.20, 0.0, 0.0, 0.0, 0.0]),
            np.array([10.0, 50.0, 50.0, 50.0, 50.0]),
            np.array([90.0, 50.0, 50.0, 50.0, 50.0]),
            **window,
        )

        assert result.passed is False
        assert result.metrics["cop_shift_m"] == pytest.approx(0.0)
        assert result.metrics["cop_shift_m"] < 0.01
        assert result.metrics["lead_share_delta"] == pytest.approx(0.0)
        assert result.metrics["lead_share_delta"] < 0.05
        assert "cop_shift_m" in result.reason
        assert "lead_share_delta" in result.reason

        flat = check_lead_cop_and_grf_shift(
            times,
            np.zeros(5),
            np.full(5, 50.0),
            np.full(5, 50.0),
            **window,
        )
        assert flat.passed is False
        assert flat.metrics["cop_shift_m"] == pytest.approx(0.0)
        assert flat.metrics["lead_share_delta"] == pytest.approx(0.0)

    def test_isolated_lead_share_spike_cannot_certify_a_rising_share(
        self,
    ) -> None:
        times = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
        # CoP genuinely migrates leadward, so only the share criterion can fail.
        cop = np.linspace(-0.04, 0.05, 9)
        # Lead Fz is flat for the whole window except one last-sample jump.
        lead_fz = np.array(
            [300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 520.0]
        )
        trail_fz = np.full(9, 400.0)

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.4
        )

        assert result.passed is False
        assert "lead_share_delta" in result.reason
        assert result.metrics["lead_share_delta"] == pytest.approx(0.0)
        assert result.metrics["lead_share_delta_endpoint"] > 0.05

    def test_fails_closed_when_window_is_under_sampled(self) -> None:
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        cop = np.array([0.0, 0.0, 0.0, 0.0, 0.05])
        lead_fz = np.array([200.0, 260.0, 320.0, 380.0, 450.0])
        trail_fz = np.array([500.0, 440.0, 380.0, 320.0, 250.0])

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.3, window_end_s=0.4
        )

        assert result.passed is False
        assert "samples" in result.reason

    def test_fails_closed_when_times_are_not_strictly_increasing(self) -> None:
        times = np.array([0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5])
        cop = np.linspace(-0.04, 0.05, 7)
        lead_fz = np.linspace(220.0, 520.0, 7)
        trail_fz = np.linspace(500.0, 200.0, 7)

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.5
        )

        assert result.passed is False
        assert "increasing" in result.reason

    def test_fails_closed_when_cop_shifts_trailward_with_measured_value(self) -> None:
        times = np.linspace(0.0, 0.2, 6)
        cop = np.linspace(0.03, -0.02, 6)
        lead_fz = np.linspace(250.0, 450.0, 6)
        trail_fz = np.linspace(450.0, 250.0, 6)

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.2
        )

        assert result.passed is False
        assert "-0.0300" in result.reason
        assert result.metrics["cop_shift_m"] == pytest.approx(-0.03)

    def test_fails_closed_when_lead_grf_share_drops(self) -> None:
        times = np.linspace(0.0, 0.2, 6)
        cop = np.linspace(-0.02, 0.04, 6)
        lead_fz = np.linspace(480.0, 240.0, 6)
        trail_fz = np.linspace(240.0, 480.0, 6)

        result = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, window_start_s=0.0, window_end_s=0.2
        )

        assert result.passed is False
        assert "lead_share_delta" in result.reason
        assert result.metrics["lead_share_delta"] < 0.0

    def test_fails_closed_on_non_finite_trend_thresholds(self) -> None:
        # A NaN threshold makes the comparison `value < nan` always False, which
        # silently deletes the criterion it is meant to enforce. Flat CoP and
        # constant forces must never certify a trend, whatever is passed as a
        # threshold.
        times = np.linspace(0.0, 0.5, 11)
        cop = np.zeros(11)
        lead_fz = np.full(11, 300.0)
        trail_fz = np.full(11, 500.0)
        window = {"window_start_s": 0.0, "window_end_s": 0.5}

        nan_shift = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, min_cop_shift_m=float("nan"), **window
        )
        nan_share = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, min_lead_share_rise=float("nan"), **window
        )
        inf_shift = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, min_cop_shift_m=float("inf"), **window
        )

        assert nan_shift.passed is False
        assert "min_cop_shift_m" in nan_shift.reason
        assert "finite non-negative" in nan_shift.reason
        assert nan_share.passed is False
        assert "min_lead_share_rise" in nan_share.reason
        assert inf_shift.passed is False
        assert "min_cop_shift_m" in inf_shift.reason

    def test_fails_closed_on_sign_flipped_trend_thresholds(self) -> None:
        # Both thresholds are minimum required magnitudes of a leadward shift /
        # rising share. A negative bound would certify the opposite trend, so it
        # is rejected as a configuration error rather than honoured as a verdict.
        times = np.linspace(0.0, 0.5, 11)
        cop = np.zeros(11)
        lead_fz = np.full(11, 300.0)
        trail_fz = np.full(11, 500.0)
        window = {"window_start_s": 0.0, "window_end_s": 0.5}

        negative_shift = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, min_cop_shift_m=-1e9, **window
        )
        negative_share = check_lead_cop_and_grf_shift(
            times, cop, lead_fz, trail_fz, min_lead_share_rise=-1e9, **window
        )

        assert negative_shift.passed is False
        assert "min_cop_shift_m must be a finite non-negative number" in (
            negative_shift.reason
        )
        assert negative_share.passed is False
        assert "min_lead_share_rise must be a finite non-negative number" in (
            negative_share.reason
        )

    def test_fails_closed_when_force_plate_unloaded_or_empty(self) -> None:
        times = np.linspace(0.0, 0.2, 5)
        cop = np.linspace(-0.02, 0.04, 5)
        window = {"window_start_s": 0.0, "window_end_s": 0.2}
        unloaded = np.zeros(5)

        unloaded_res = check_lead_cop_and_grf_shift(
            times, cop, unloaded, unloaded, **window
        )
        empty_res = check_lead_cop_and_grf_shift([], [], [], [], **window)
        nan_res = check_lead_cop_and_grf_shift(
            [0.0, 0.1],
            [0.0, float("nan")],
            [300.0, 400.0],
            [400.0, 300.0],
            **window,
        )
        negative_res = check_lead_cop_and_grf_shift(
            times,
            cop,
            np.linspace(-5.0, 300.0, 5),
            np.linspace(400.0, 300.0, 5),
            **window,
        )

        assert unloaded_res.passed is False
        assert "0.00" in unloaded_res.reason
        assert empty_res.passed is False
        assert nan_res.passed is False
        assert negative_res.passed is False
        assert "Negative vertical GRF" in negative_res.reason

    def test_zero_trend_bounds_still_enforce_a_sign_check(self) -> None:
        # Unlike displacement and apex rise, the CoP shift and lead-share delta
        # are signed, so a 0.0 bound still means "must not move trailward".
        # Rejecting it here would delete a legitimate sign-only claim.
        times = np.linspace(0.0, 0.25, 11)
        trailward = np.linspace(0.04, -0.05, 11)
        lead_fz = np.full(11, 400.0)
        trail_fz = np.full(11, 400.0)

        result = check_lead_cop_and_grf_shift(
            times,
            trailward,
            lead_fz,
            trail_fz,
            window_start_s=0.0,
            window_end_s=0.25,
            min_cop_shift_m=0.0,
            min_lead_share_rise=0.0,
        )

        assert result.passed is False
        assert "cop_shift_m" in result.reason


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

        result = check_clubface_ball_contact(
            clubface, ball, max_surface_gap_m=0.005, max_interpenetration_m=0.005
        )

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

        result = check_clubface_ball_contact(
            clubface, ball, max_surface_gap_m=0.005, max_interpenetration_m=0.005
        )

        assert result.passed is False
        assert "14.500 mm" in result.reason
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(14.5)

    def test_fails_closed_when_interpenetration_bound_is_not_supplied(self) -> None:
        ball = np.array([0.0, 0.0, GOLF_BALL_RADIUS_M])
        clubface = np.array(
            [
                [-0.20, 0.0, GOLF_BALL_RADIUS_M],
                [GOLF_BALL_RADIUS_M + 0.002, 0.0, GOLF_BALL_RADIUS_M],
                [0.25, 0.0, GOLF_BALL_RADIUS_M],
            ]
        )

        result = check_clubface_ball_contact(clubface, ball, max_surface_gap_m=0.005)

        assert result.passed is False
        assert "max_interpenetration_m" in result.reason

    def test_fails_closed_on_unphysical_face_ball_interpenetration(self) -> None:
        ball = np.array([0.0, 0.0, 0.0])
        # Face centre sitting on ball centre: the surfaces overlap by the whole
        # ball radius, which no rigid-face contact may report as verified.
        clubface = np.array([[-0.20, 0.0, 0.0], [0.0, 0.0, 0.0], [0.20, 0.0, 0.0]])

        result = check_clubface_ball_contact(
            clubface, ball, max_surface_gap_m=0.005, max_interpenetration_m=0.005
        )

        assert result.passed is False
        assert "-21.335 mm" in result.reason
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(-21.335)
        assert result.metrics["interpenetration_bound_mm"] == pytest.approx(5.0)

    def test_passes_when_compliant_contact_stays_within_stated_bound(self) -> None:
        ball = np.array([0.0, 0.0, 0.0])
        # 2 mm of overlap, inside a caller-declared 5 mm compliant-contact bound.
        overlap_m = GOLF_BALL_RADIUS_M - 0.002
        clubface = np.array(
            [[-0.20, 0.0, 0.0], [overlap_m, 0.0, 0.0], [0.20, 0.0, 0.0]]
        )

        result = check_clubface_ball_contact(
            clubface, ball, max_surface_gap_m=0.005, max_interpenetration_m=0.005
        )

        assert result.passed is True
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(-2.0)

    def test_fails_closed_on_invalid_interpenetration_bound(self) -> None:
        ball = np.array([0.0, 0.0, 0.0])
        clubface = np.array([[0.0, 0.0, 0.0]])

        negative = check_clubface_ball_contact(
            clubface, ball, max_interpenetration_m=-0.001
        )
        non_finite = check_clubface_ball_contact(
            clubface, ball, max_interpenetration_m=float("nan")
        )

        assert negative.passed is False
        assert "max_interpenetration_m must be a finite non-negative number" in (
            negative.reason
        )
        assert non_finite.passed is False
        assert "max_interpenetration_m" in non_finite.reason

    def test_fails_closed_on_invalid_contact_geometry_bounds(self) -> None:
        # These three bounds are the only thing separating "contact" from
        # "never measurable"; an unvalidated NaN bound deletes the criterion.
        ball = np.array([[0.0, 0.0, GOLF_BALL_RADIUS_M]])
        clubface = np.array([[GOLF_BALL_RADIUS_M + 0.002, 0.0, GOLF_BALL_RADIUS_M]])

        nan_radius = check_clubface_ball_contact(
            clubface, ball, ball_radius_m=float("nan"), max_interpenetration_m=0.005
        )
        negative_radius = check_clubface_ball_contact(
            clubface, ball, ball_radius_m=-0.021335, max_interpenetration_m=0.005
        )
        nan_thickness = check_clubface_ball_contact(
            clubface,
            ball,
            face_half_thickness_m=float("nan"),
            max_interpenetration_m=0.005,
        )
        nan_gap = check_clubface_ball_contact(
            clubface, ball, max_surface_gap_m=float("nan"), max_interpenetration_m=0.005
        )

        assert nan_radius.passed is False
        assert "ball_radius_m must be positive" in nan_radius.reason
        assert negative_radius.passed is False
        assert "ball_radius_m must be positive" in negative_radius.reason
        assert nan_thickness.passed is False
        assert "face_half_thickness_m must be a finite non-negative number" in (
            nan_thickness.reason
        )
        assert nan_gap.passed is False
        assert (
            "max_surface_gap_m must be a finite non-negative number" in nan_gap.reason
        )

    def test_broadcasts_a_single_face_sample_over_the_ball_trajectory(self) -> None:
        face = np.array([[0.0, 0.0, 0.0]])
        # Nearest ball centre sits one radius plus 1 mm away => 1.0 mm gap.
        ball = np.array(
            [[0.05, 0.0, 0.0], [GOLF_BALL_RADIUS_M + 0.001, 0.0, 0.0], [0.08, 0.0, 0.0]]
        )

        result = check_clubface_ball_contact(
            face, ball, max_surface_gap_m=0.005, max_interpenetration_m=0.005
        )

        assert result.passed is True
        assert result.metrics["min_surface_gap_mm"] == pytest.approx(1.0)

    def test_fails_closed_on_empty_or_non_finite_positions(self) -> None:
        empty_res = check_clubface_ball_contact(
            np.empty((0, 3)), [0.0, 0.0, 0.0], max_interpenetration_m=0.005
        )
        nan_res = check_clubface_ball_contact(
            [[0.0, 0.0, float("nan")]], [0.0, 0.0, 0.0], max_interpenetration_m=0.005
        )
        mismatched_res = check_clubface_ball_contact(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
            max_interpenetration_m=0.005,
        )

        assert empty_res.passed is False
        assert nan_res.passed is False
        assert mismatched_res.passed is False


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
        # Independently transcribed impulse in N*s. Deriving it from
        # mass * (v_after - v_before) here would force the residual to zero by
        # construction and make the conservation check unfalsifiable.
        impulse = np.array([2.7558, 0.0, 0.8267])

        result = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, impulse_tol_ns=1e-3
        )

        assert result.passed is True
        assert result.metrics["displacement_m"] > 1.0
        assert result.metrics["apex_rise_m"] == pytest.approx(3.08)
        assert result.metrics["impulse_residual_ns"] == pytest.approx(0.0, abs=1e-3)

    def test_impulse_residual_tracks_a_transposed_impulse_vector(self) -> None:
        ball_pos = np.array([[0.0, 0.0, 0.02], [5.0, 0.0, 1.80], [10.0, 0.0, 3.10]])
        v_before = np.array([0.0, 0.0, 0.0])
        v_after = np.array([60.0, 0.0, 18.0])
        transposed = np.array([0.8267, 0.0, 2.7558])

        result = check_post_impact_ballistics(
            ball_pos, v_before, v_after, transposed, impulse_tol_ns=1e-3
        )

        assert result.passed is False
        assert "impulse_residual_ns" in result.reason

    def test_fails_closed_on_non_finite_motion_thresholds(self) -> None:
        # A stationary ball with a self-consistent impulse report leaves the two
        # motion thresholds as the only barrier to "airborne verified"; a NaN or
        # negative bound removes it.
        ball_pos = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.02], [0.0, 0.0, 0.02]])
        at_rest = np.zeros(3)
        zero_impulse = np.zeros(3)

        nan_disp = check_post_impact_ballistics(
            ball_pos, at_rest, at_rest, zero_impulse, min_displacement_m=float("nan")
        )
        nan_rise = check_post_impact_ballistics(
            ball_pos, at_rest, at_rest, zero_impulse, min_apex_rise_m=float("nan")
        )
        negative_disp = check_post_impact_ballistics(
            ball_pos, at_rest, at_rest, zero_impulse, min_displacement_m=-1.0
        )
        negative_rise = check_post_impact_ballistics(
            ball_pos, at_rest, at_rest, zero_impulse, min_apex_rise_m=-0.5
        )

        assert nan_disp.passed is False
        assert "min_displacement_m must be a finite non-negative number" in (
            nan_disp.reason
        )
        assert nan_rise.passed is False
        assert "min_apex_rise_m must be a finite non-negative number" in (
            nan_rise.reason
        )
        assert negative_disp.passed is False
        assert "min_displacement_m" in negative_disp.reason
        assert negative_rise.passed is False
        assert "min_apex_rise_m" in negative_rise.reason

    def test_fails_closed_on_invalid_ball_mass_and_impulse_tolerance(self) -> None:
        ball_pos = np.array([[0.0, 0.0, 0.02], [5.0, 0.0, 1.80]])
        v_before = np.zeros(3)
        v_after = np.array([60.0, 0.0, 18.0])
        impulse = np.array([2.7558, 0.0, 0.8267])

        zero_mass = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, ball_mass_kg=0.0
        )
        nan_tol = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, impulse_tol_ns=float("nan")
        )
        negative_tol = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, impulse_tol_ns=-1e-3
        )

        assert zero_mass.passed is False
        assert "ball_mass_kg must be positive" in zero_mass.reason
        assert nan_tol.passed is False
        assert "impulse_tol_ns must be a finite non-negative number" in nan_tol.reason
        assert negative_tol.passed is False
        assert "impulse_tol_ns" in negative_tol.reason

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

    def test_fails_closed_on_zero_motion_bounds(self) -> None:
        # Displacement is a norm and apex rise is measured against a sample that
        # is inside the maximum, so both are non-negative by construction. A 0.0
        # bound therefore cannot be violated by any input: it deletes the
        # criterion exactly as a non-finite bound does, and a ball that never
        # moves was reported as verified airborne motion.
        ball_pos = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.02], [0.0, 0.0, 0.02]])
        at_rest = np.zeros(3)
        zero_impulse = np.zeros(3)

        result = check_post_impact_ballistics(
            ball_pos,
            at_rest,
            at_rest,
            zero_impulse,
            min_displacement_m=0.0,
            min_apex_rise_m=0.0,
            impulse_tol_ns=0.0,
        )

        assert result.passed is False
        assert "min_displacement_m" in result.reason

    def test_zero_apex_bound_cannot_certify_a_ground_roller(self) -> None:
        # A ball travelling 3 m at constant height is not airborne. Isolating the
        # apex bound on a fixture whose displacement clears every other criterion
        # shows the zero bound alone is what turns the verdict to always-true.
        ball_pos = np.array([[0.0, 0.0, 0.02], [1.5, 0.0, 0.02], [3.0, 0.0, 0.02]])
        v_before = np.zeros(3)
        v_after = np.array([50.0, 0.0, 0.0])
        impulse = np.array([2.2965, 0.0, 0.0])

        zero_bound = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            impulse,
            impulse_tol_ns=1e-3,
            min_apex_rise_m=0.0,
        )
        honest_bound = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            impulse,
            impulse_tol_ns=1e-3,
            min_apex_rise_m=0.1,
        )

        assert zero_bound.passed is False
        assert "min_apex_rise_m" in zero_bound.reason
        assert honest_bound.passed is False
        assert "apex_rise_m" in honest_bound.reason

    def test_small_positive_motion_bound_is_still_accepted(self) -> None:
        # The guard is about unfailability, not magnitude: a strictly positive
        # bound, however small, remains a real requirement on the measurement.
        ball_pos = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.02], [0.0, 0.0, 0.02]])
        at_rest = np.zeros(3)
        zero_impulse = np.zeros(3)

        result = check_post_impact_ballistics(
            ball_pos,
            at_rest,
            at_rest,
            zero_impulse,
            min_displacement_m=1e-9,
            min_apex_rise_m=1e-9,
            impulse_tol_ns=0.0,
        )

        assert result.passed is False
        assert "displacement_m=0.0000 m" in result.reason
        assert "must be" not in result.reason

    def test_single_altitude_spike_cannot_certify_airborne_motion(self) -> None:
        # The verdict statistics for the CoP and lead-foot trends were made
        # outlier-proof in the first review round; the apex was left as
        # ``max(z) - z[0]``, which is an extremum and therefore hands one bad
        # altitude sample full credit for the peak. Displacement clears here and
        # the impulse report is made self-consistent on purpose, so the apex
        # criterion is the only thing standing between this flat roll and
        # "Post-impact airborne motion verified".
        ball_pos = np.array(
            [
                [0.0, 0.0, 0.02],
                [0.6, 0.0, 0.02],
                [1.2, 0.0, 0.19],
                [1.8, 0.0, 0.02],
                [2.4, 0.0, 0.02],
                [3.0, 0.0, 0.02],
            ]
        )
        v_before = np.zeros(3)
        v_after = np.array([50.0, 0.0, 0.0])
        impulse = GOLF_BALL_MASS_KG * (v_after - v_before)

        result = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, impulse_tol_ns=1e-3
        )

        assert result.passed is False
        assert "apex_rise_m" in result.reason
        assert result.metrics["apex_rise_m"] == pytest.approx(0.17)
        assert result.metrics["apex_rise_sustained_m"] == pytest.approx(0.0)

    def test_sustained_apex_still_certifies_a_sampled_arc(self) -> None:
        # The robust statistic must not reject genuine flight: an arc sampled so
        # that consecutive records share the peak height is airborne, and the
        # untrimmed peak stays in ``metrics`` as a diagnostic of what was recorded.
        ball_pos = np.array(
            [
                [0.0, 0.0, 0.02],
                [6.0, 0.0, 1.80],
                [12.0, 0.0, 3.10],
                [18.0, 0.0, 3.05],
                [24.0, 0.0, 1.70],
            ]
        )
        v_before = np.zeros(3)
        v_after = np.array([45.0, 0.0, 12.0])
        impulse = GOLF_BALL_MASS_KG * (v_after - v_before)

        result = check_post_impact_ballistics(
            ball_pos, v_before, v_after, impulse, impulse_tol_ns=1e-3
        )

        assert result.passed is True
        assert result.metrics["apex_rise_m"] == pytest.approx(3.08)
        assert result.metrics["apex_rise_sustained_m"] == pytest.approx(3.03)

    def test_impulse_tolerance_must_be_smaller_than_the_momentum_change(self) -> None:
        # A record whose impulse channel is missing or zero-filled differs from
        # the reported momentum change by exactly that momentum change. A
        # tolerance not smaller than it therefore accepts the null report by
        # construction, which is unfailable in the same way a NaN bound is -- and
        # it needs no number chosen by a lane to see, only the record's own data.
        ball_pos = np.array(
            [
                [0.0, 0.0, 0.02],
                [6.0, 0.0, 1.80],
                [12.0, 0.0, 3.10],
                [18.0, 0.0, 3.05],
                [24.0, 0.0, 1.70],
            ]
        )
        v_before = np.zeros(3)
        v_after = np.array([45.0, 0.0, 12.0])
        momentum_change_ns = float(
            np.linalg.norm(GOLF_BALL_MASS_KG * (v_after - v_before))
        )

        boundary = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            np.zeros(3),
            impulse_tol_ns=momentum_change_ns,
        )
        inflated = check_post_impact_ballistics(
            ball_pos, v_before, v_after, np.zeros(3), impulse_tol_ns=1e9
        )

        assert boundary.passed is False
        assert "impulse_tol_ns" in boundary.reason
        assert "momentum_change_ns" in boundary.metrics
        assert inflated.passed is False
        assert "impulse_tol_ns" in inflated.reason

    def test_impulse_tolerance_below_the_momentum_change_still_judges(self) -> None:
        # The guard is about vacuity, not magnitude: just below the momentum
        # change the tolerance still certifies an honest report, and still
        # rejects the null one on the measured residual rather than as a
        # configuration refusal.
        ball_pos = np.array(
            [
                [0.0, 0.0, 0.02],
                [6.0, 0.0, 1.80],
                [12.0, 0.0, 3.10],
                [18.0, 0.0, 3.05],
                [24.0, 0.0, 1.70],
            ]
        )
        v_before = np.zeros(3)
        v_after = np.array([45.0, 0.0, 12.0])
        honest_impulse = GOLF_BALL_MASS_KG * (v_after - v_before)
        momentum_change_ns = float(np.linalg.norm(honest_impulse))

        accepted = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            honest_impulse,
            impulse_tol_ns=momentum_change_ns * 0.99,
        )
        rejected = check_post_impact_ballistics(
            ball_pos,
            v_before,
            v_after,
            np.zeros(3),
            impulse_tol_ns=0.05,
        )

        assert accepted.passed is True
        assert accepted.metrics["momentum_change_ns"] == pytest.approx(
            momentum_change_ns
        )
        assert rejected.passed is False
        assert "impulse_residual_ns" in rejected.reason
        assert "must be" not in rejected.reason

    def test_one_corrupted_baseline_sample_cannot_certify_flight(self) -> None:
        # Both motion verdicts used to subtract the raw first sample. One
        # dropout there, with the ball otherwise unmoved, cleared displacement
        # and the sustained apex together. The impulse report is consistent on
        # purpose so only the baseline can be what rejects the record.
        v_before = np.zeros(3)
        v_after = np.array([70.0, 0.0, 15.0])
        impulse = GOLF_BALL_MASS_KG * (v_after - v_before)
        teed = np.tile([0.0, 0.0, 0.02], (5, 1))
        dropout = np.vstack(([[0.0, 0.0, -2.0]], teed))
        parked = np.tile([1.5, 0.0, 0.5], (5, 1))
        zero_filled = np.vstack(([[0.0, 0.0, 0.0]], parked))

        dropout_result = check_post_impact_ballistics(
            dropout, v_before, v_after, impulse
        )
        zero_filled_result = check_post_impact_ballistics(
            zero_filled, v_before, v_after, impulse
        )
        clean = check_post_impact_ballistics(teed, v_before, v_after, impulse)

        assert dropout_result.passed is False
        assert dropout_result.metrics["displacement_m"] < 1.0
        assert dropout_result.metrics["apex_rise_sustained_m"] < 0.1
        assert zero_filled_result.passed is False
        assert zero_filled_result.metrics["displacement_m"] < 1.0
        assert zero_filled_result.metrics["apex_rise_sustained_m"] < 0.1
        assert clean.passed is False

    def test_one_corrupted_baseline_sample_cannot_certify_flight_for_rolling_ball(
        self,
    ) -> None:
        # A grounded rolling ball moves horizontally between samples 1 and 2 by
        # more than min_displacement_m while its altitude stays flat at the
        # ground radius. A single corrupted z[0] dropout must not certify
        # airborne flight regardless of horizontal step size or sampling rate.
        r = GOLF_BALL_RADIUS_M
        v_before = np.zeros(3)

        # 30 m/s topped shot at 100 Hz (0.3 m/sample >= min_displacement_m=0.25)
        roll_100hz = np.array([[0.3 * i, 0.0, r] for i in range(1, 40)])
        v_after_30 = np.array([30.0, 0.0, 0.0])
        impulse_30 = GOLF_BALL_MASS_KG * (v_after_30 - v_before)
        corrupted_100hz = np.vstack(([[0.0, 0.0, -2.0]], roll_100hz))
        clean_100hz = np.vstack(([[0.0, 0.0, r]], roll_100hz))

        res_corrupted_100hz = check_post_impact_ballistics(
            corrupted_100hz,
            v_before,
            v_after_30,
            impulse_30,
            min_displacement_m=0.25,
        )
        res_clean_100hz = check_post_impact_ballistics(
            clean_100hz,
            v_before,
            v_after_30,
            impulse_30,
            min_displacement_m=0.25,
        )

        assert res_corrupted_100hz.passed is False
        assert res_corrupted_100hz.metrics["apex_rise_sustained_m"] < 0.1
        assert res_clean_100hz.passed is False

        # ~72 m/s topped shot at 60 Hz (1.2 m/sample >= default min_displacement_m=1.0)
        roll_60hz = np.array([[1.2 * i, 0.0, r] for i in range(1, 8)])
        v_after_72 = np.array([72.0, 0.0, 0.0])
        impulse_72 = GOLF_BALL_MASS_KG * (v_after_72 - v_before)
        corrupted_60hz = np.vstack(([[0.0, 0.0, -2.0]], roll_60hz))

        res_corrupted_60hz = check_post_impact_ballistics(
            corrupted_60hz,
            v_before,
            v_after_72,
            impulse_72,
        )

        assert res_corrupted_60hz.passed is False
        assert res_corrupted_60hz.metrics["apex_rise_sustained_m"] < 0.1


class TestThresholdTypeContract:
    """Bounds that are not numbers are refused as verdicts, never raised."""

    def test_blank_bound_is_refused_by_the_force_plate_gate(self) -> None:
        times = np.linspace(0.0, 0.25, 11)
        cop = np.linspace(-0.04, 0.05, 11)
        lead_fz = np.linspace(220.0, 520.0, 11)
        trail_fz = np.linspace(500.0, 200.0, 11)

        result = check_lead_cop_and_grf_shift(
            times,
            cop,
            lead_fz,
            trail_fz,
            window_start_s=0.0,
            window_end_s=0.25,
            min_cop_shift_m=None,  # type: ignore[arg-type]
        )

        assert result.passed is False
        assert "min_cop_shift_m must be a finite non-negative number" in result.reason

    def test_blank_bound_is_refused_by_the_contact_gate(self) -> None:
        result = check_clubface_ball_contact(
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[0.045, 0.0, 0.0]]),
            max_interpenetration_m=0.001,
            max_surface_gap_m=None,  # type: ignore[arg-type]
        )

        assert result.passed is False
        assert "max_surface_gap_m must be a finite non-negative number" in result.reason

    def test_blank_bound_is_refused_by_the_ballistics_gate(self) -> None:
        result = check_post_impact_ballistics(
            np.array([[0.0, 0.0, 0.02], [2.0, 0.0, 1.00], [4.0, 0.0, 0.90]]),
            np.zeros(3),
            np.array([40.0, 0.0, 10.0]),
            GOLF_BALL_MASS_KG * np.array([40.0, 0.0, 10.0]),
            min_displacement_m=None,  # type: ignore[arg-type]
        )

        assert result.passed is False
        assert "min_displacement_m must be a finite non-negative number" in (
            result.reason
        )
