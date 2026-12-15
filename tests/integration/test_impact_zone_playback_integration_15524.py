"""End-to-end impact -> playback integration (#15524).

Chains a simulated contact-interval solve through the fail-closed audit, the
playback summary export, the impact-zone window and the switchable
:class:`ImpactZonePlayback`, and checks the ball impact model's declared
invariants at every playback timestamp. Headless and deterministic: the
interval solver is a synthetic stand-in for the pinned Tools result shape.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.impact_parameters.ball_impact import (
    BallSpec,
    FaceContact,
    collision_impulse,
    validate_window,
)
from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.physics.impact_interval_audit import (
    ImpactAuditError,
    recompute_energy_residual,
)
from src.shared.python.physics.impact_interval_handoff import (
    export_impact_run_playback_summary,
)
from src.tools.model_explorer.impact_zone_playback import ImpactZonePlayback
from src.tools.model_explorer.impact_zone_window import impact_zone_window

pytestmark = pytest.mark.integration

#: Swing time axis the results panel plays, 1 kHz over 2 s.
PLAYBACK_TIME = np.linspace(0.0, 2.0, 2001)
#: Contact interval used by the synthetic solve, well inside the run.
CONTACT_START_S = 0.8
CONTACT_DURATION_S = 4.5e-4
SLOW_FACTOR = 0.1
_POST_IMPACT = object()


def _closed_audit() -> SimpleNamespace:
    """A closed impact-interval ledger, as the pinned Tools audit reports it."""
    terms: dict[str, float] = {
        "initial_kinetic_energy_j": 250.0,
        "final_kinetic_energy_j": 235.0,
        "dashpot_and_friction_dissipation_j": 13.0,
        "torsional_damping_dissipation_j": 0.5,
        "dissipated_energy_j": 13.5,
        "unilateral_release_energy_j": 0.4,
        "boundary_stored_energy_j": 1.0,
        "stored_contact_energy_initial_j": 0.0,
        "stored_contact_energy_final_j": 0.0,
        "integrated_normal_impulse_n_s": 3.4,
        "integrated_friction_impulse_n_s": 0.0,
        "linear_momentum_residual_n_s": 1.0e-14,
        "supported_momentum_residual_n_m_s": math.nan,
    }
    terms["energy_residual_j"] = recompute_energy_residual(SimpleNamespace(**terms))
    return SimpleNamespace(**terms)


class _IntervalResult:
    """Synthetic stand-in for the pinned Tools ``ImpactIntervalResult``."""

    def __init__(
        self,
        *,
        termination: str = "SEPARATED",
        contact_completed: bool = True,
        samples: int = 91,
    ) -> None:
        self.time_s = np.linspace(
            CONTACT_START_S, CONTACT_START_S + CONTACT_DURATION_S, samples
        )
        alpha = np.linspace(0.0, 1.0, samples)
        profile = 4.0 * alpha * (1.0 - alpha)
        zeros = np.zeros(samples)
        self.ball_position_m = np.column_stack([0.01 * alpha, zeros, zeros])
        self.club_position_m = np.column_stack([0.02 * alpha, zeros, zeros])
        self.ball_velocity_mps = np.column_stack([65.0 * alpha, 10.0 * alpha, zeros])
        self.club_velocity_mps = np.column_stack([45.0 - 10.0 * alpha, zeros, zeros])
        self.ball_angular_velocity_rad_s = np.column_stack(
            [zeros, -250.0 * alpha, zeros]
        )
        self.club_angular_velocity_rad_s = np.column_stack([zeros, zeros, 5.0 * alpha])
        self.normal_force_n = profile * 15000.0
        self.friction_force_n = profile * 3000.0
        self.compression_m = profile * 0.005
        self.face_angle_deg = 0.5 * alpha
        self.dynamic_loft_deg = 10.5 + alpha
        self.twist_angle_rad = 0.02 * alpha
        self.audit = _closed_audit()
        self.termination = SimpleNamespace(name=termination)
        self.contact_completed = contact_completed
        self.contact_duration_s = CONTACT_DURATION_S
        self.post_impact_calls = 0

    def to_post_impact_state(self) -> Any:
        self.post_impact_calls += 1
        return _POST_IMPACT


def _wall_time_at_media(playback: ImpactZonePlayback, media_s: float) -> float:
    """Invert the monotonic wall->media map of ``playback`` by bisection."""
    lo, hi = 0.0, playback.loop_wall_s
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if playback.media_time_at(mid) < media_s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_separated_interval_drives_slow_motion_playback_across_contact_window() -> None:
    result = _IntervalResult()
    summary = export_impact_run_playback_summary(result, num_playback_frames=25)

    assert summary["qualified"] is True
    assert summary["completion_status"] == "separated"
    assert summary["termination"] == "SEPARATED"
    t0, t1 = summary["contact_window_s"]
    assert t0 == pytest.approx(CONTACT_START_S)
    assert t1 == pytest.approx(CONTACT_START_S + CONTACT_DURATION_S)

    window = impact_zone_window(summary, PLAYBACK_TIME)
    assert window is not None
    assert window.impact_s == pytest.approx(0.5 * (t0 + t1))
    # The slow zone covers the whole contact interval, onset to separation.
    assert window.impact_s - window.half_width_s <= t0
    assert t1 <= window.impact_s + window.half_width_s

    playback = ImpactZonePlayback(
        PLAYBACK_TIME,
        (window.impact_s, window.half_width_s),
        slow_factor=SLOW_FACTOR,
    )
    playback.start(0, now_s=0.0)
    playback.set_enabled(True, now_s=0.0)
    assert playback.enabled is True
    assert playback.available is True

    # One pass of wall time maps to a non-decreasing media time.
    walls = np.linspace(0.0, playback.loop_wall_s, 4000, endpoint=False)
    media = np.array([playback.media_time_at(wall) for wall in walls])
    steps = np.diff(media)
    assert np.all(steps >= -1e-9)
    # Inside the impact zone media advances at the slow factor; outside at 1x.
    midpoints = 0.5 * (media[:-1] + media[1:])
    inside = (midpoints > window.impact_s - window.half_width_s) & (
        midpoints < window.impact_s + window.half_width_s
    )
    assert inside.any() and (~inside).any()
    wall_step = walls[1] - walls[0]
    assert np.median(steps[inside]) == pytest.approx(SLOW_FACTOR * wall_step, rel=0.05)
    assert np.median(steps[~inside]) == pytest.approx(wall_step, rel=0.05)

    # Exact frame alignment at contact onset and separation: the frame shown is
    # the nearest sample of the playback axis, within half a sample interval.
    half_sample = 0.5 * (PLAYBACK_TIME[1] - PLAYBACK_TIME[0])
    for boundary in (t0, t1):
        frame = playback.frame_at(_wall_time_at_media(playback, boundary))
        assert abs(PLAYBACK_TIME[frame] - boundary) <= half_sample + 1e-9


@pytest.mark.parametrize(
    ("termination", "contact_completed"),
    [("TIME_LIMIT", False), ("TIME_LIMIT", True)],
    ids=["truncated", "inconsistent-completion-flag"],
)
def test_unseparated_interval_fails_closed_without_releasing_post_impact_state(
    termination: str, contact_completed: bool
) -> None:
    result = _IntervalResult(
        termination=termination, contact_completed=contact_completed
    )

    summary = export_impact_run_playback_summary(result, num_playback_frames=25)

    assert summary["qualified"] is False
    assert summary["completion_status"] == "time_limit"
    assert summary["contact_window_s"] is None
    assert summary["post_impact_state"] is None
    assert result.post_impact_calls == 0
    assert impact_zone_window(summary, PLAYBACK_TIME) is None

    playback = ImpactZonePlayback(PLAYBACK_TIME, None, slow_factor=SLOW_FACTOR)
    assert playback.available is False
    with pytest.raises(ValueError, match="no impact window"):
        playback.set_enabled(True, now_s=0.0)
    assert playback.enabled is False

    with pytest.raises(ImpactAuditError):
        export_impact_run_playback_summary(result, strict=True)


def test_ball_impact_invariants_hold_across_the_playback_window() -> None:
    summary = export_impact_run_playback_summary(
        _IntervalResult(), num_playback_frames=25
    )
    frames = [frame["time_s"] for frame in summary["playback_frames"]]
    t0, t1 = summary["contact_window_s"]
    assert frames[0] == pytest.approx(t0)
    assert frames[-1] == pytest.approx(t1)

    normal = np.array([1.0, 0.0, 0.0])
    centre = np.array([0.02, 0.0, 0.0])
    face = FaceContact(
        face_normal=normal,
        face_velocity_mps=np.array([45.0, 0.0, 0.0]),
        application_point_m=centre - BALL_RADIUS_M * normal,
        effective_mass_kg=0.2,
    )
    ball = BallSpec(centre_m=centre)
    swing_span = (0.0, math.inf)

    for frame_time in frames:
        validate_window(frame_time, ball.duration_s, swing_span)
        hit = collision_impulse(
            face, time_s=frame_time, swing_span_s=swing_span, ball=ball
        )
        impulse = hit.impulse_on_ball_n_s
        magnitude = hit.impulse_magnitude_n_s

        # Momentum: the impulses are equal and opposite, and each body's
        # momentum change equals the shared impulse magnitude.
        np.testing.assert_allclose(hit.impulse_on_club_n_s, -impulse)
        assert hit.ball_mass_kg * hit.ball_speed_mps == pytest.approx(magnitude)
        assert (
            hit.effective_mass_kg * hit.club_normal_speed_change_mps
            == pytest.approx(magnitude)
        )

        # COR: the relative normal separation speed is cor * approach speed.
        club_after = hit.approach_speed_mps - hit.club_normal_speed_change_mps
        assert hit.ball_speed_mps - club_after == pytest.approx(
            hit.cor * hit.approach_speed_mps
        )
        assert 0.0 < hit.cor <= 1.0

        # Spin axis: the frictionless impulse is purely normal and central, so
        # it exerts no torque about the ball centre and cannot turn the spin.
        assert np.linalg.norm(np.cross(impulse, hit.face_normal)) == pytest.approx(
            0.0, abs=1e-12
        )
        lever = hit.application_point_m - centre
        assert np.linalg.norm(np.cross(lever, impulse)) == pytest.approx(0.0, abs=1e-12)
        assert hit.face_to_ball_gap_m == pytest.approx(0.0, abs=1e-12)
