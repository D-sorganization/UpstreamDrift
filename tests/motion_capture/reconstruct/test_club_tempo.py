"""Shaft-based swing tempo from the club-shaft track (#16390 WP-1/WP-2).

Tempo here is pure image-plane 2-D geometry: the phase boundaries come from
the masked shaft angular-velocity track, so the result is a ``model_scenario``
(ADR 0041) -- valid for quick preview and within-golfer trend tracking, never
an authoritative timing claim.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.motion_capture.reconstruct.club_tempo import (
    ShaftTempo,
    estimate_swing_tempo,
)
from src.motion_capture.reconstruct.club_track import track_club_shaft

pytestmark = pytest.mark.unit

FPS = 240.0
SHAFT_PX = 100.0
BACKSWING_DEG_S = 360.0
DOWNSWING_DEG_S = 1200.0


def _swing_profile(
    backswing_s: float,
    downswing_s: float,
    *,
    pause_s: float = 0.025,
    address_s: float = 0.20,
    follow_s: float = 0.20,
) -> tuple[np.ndarray, dict[str, int]]:
    """Shaft angle (deg) for one swing: address, half-sine backswing, top
    pause, quarter-sine downswing that peaks exactly at impact, then a
    follow-through that stays below the downswing peak.

    Returns the angle series and the constructed boundary frames:
    ``takeaway`` (first moving frame), ``top`` (last pause frame) and
    ``impact`` (downswing speed peak).
    """
    n_a = round(address_s * FPS)
    n_b = round(backswing_s * FPS)
    n_p = round(pause_s * FPS)
    n_d = round(downswing_s * FPS)
    n_f = round(follow_s * FPS)
    omega = np.zeros(n_a + n_b + n_p + n_d + n_f)
    i = n_a
    if n_b >= 2:
        omega[i : i + n_b] = BACKSWING_DEG_S * np.sin(
            np.pi * np.arange(n_b) / (n_b - 1)
        )
    i += n_b + n_p
    top = i - 1
    omega[i : i + n_d] = DOWNSWING_DEG_S * np.sin(
        np.pi / 2 * np.arange(n_d) / (n_d - 1)
    )
    impact = i + n_d - 1
    i += n_d
    omega[i : i + n_f] = (
        0.3 * DOWNSWING_DEG_S * np.sin(np.pi * np.arange(n_f) / (n_f - 1))
    )
    angle_deg = np.cumsum(omega) / FPS
    return angle_deg, {"takeaway": n_a, "top": top, "impact": impact}


def _track(angle_deg: np.ndarray, *, mask: slice | None = None):
    head = (
        np.column_stack((np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))))
        * SHAFT_PX
    )
    grip = np.zeros_like(head)
    conf = np.ones(angle_deg.size)
    if mask is not None:
        conf[mask] = 0.0
    return track_club_shaft(grip, head, conf, FPS)


def test_phase_boundaries_track_the_constructed_swing() -> None:
    angle, bounds = _swing_profile(backswing_s=0.80, downswing_s=0.25)
    tempo = estimate_swing_tempo(_track(angle))
    assert isinstance(tempo, ShaftTempo)
    # The quiet gate clips the slowest takeaway frames, so start is only
    # expected to land shortly after the constructed takeaway.
    assert 0 <= tempo.start_frame - bounds["takeaway"] <= 50
    assert abs(tempo.transition_frame - bounds["top"]) <= 10
    assert abs(tempo.impact_frame - bounds["impact"]) <= 3
    assert tempo.start_frame < tempo.transition_frame < tempo.impact_frame


def test_tempo_ratio_recovers_the_constructed_swing() -> None:
    angle, bounds = _swing_profile(backswing_s=0.80, downswing_s=0.25)
    tempo = estimate_swing_tempo(_track(angle))
    constructed = (bounds["top"] - bounds["takeaway"]) / (
        bounds["impact"] - bounds["top"]
    )
    assert tempo.backswing_s == pytest.approx(
        (bounds["top"] - bounds["takeaway"]) / FPS, abs=50.0 / FPS
    )
    assert tempo.downswing_s == pytest.approx(
        (bounds["impact"] - bounds["top"]) / FPS, abs=10.0 / FPS
    )
    assert tempo.tempo_ratio == pytest.approx(constructed, rel=0.15)
    assert tempo.total_s == pytest.approx(tempo.backswing_s + tempo.downswing_s)


def test_trend_tracking_orders_two_tempos_of_one_golfer() -> None:
    slow, _ = _swing_profile(backswing_s=1.00, downswing_s=0.25)
    quick, _ = _swing_profile(backswing_s=0.55, downswing_s=0.25)
    r_slow = estimate_swing_tempo(_track(slow)).tempo_ratio
    r_quick = estimate_swing_tempo(_track(quick)).tempo_ratio
    assert r_slow > r_quick


def test_masked_transition_gap_is_refused_not_bridged() -> None:
    angle, bounds = _swing_profile(backswing_s=0.80, downswing_s=0.25)
    masked = slice(max(0, bounds["top"] - 5), bounds["top"] + 3)
    track = _track(angle, mask=masked)
    with pytest.raises(Exception, match="observed"):
        estimate_swing_tempo(track)


def test_no_backswing_motion_before_impact_is_refused() -> None:
    angle, _ = _swing_profile(backswing_s=0.0, downswing_s=0.25)
    with pytest.raises(Exception, match="backswing"):
        estimate_swing_tempo(_track(angle))


def test_quiet_fraction_outside_zero_one_is_rejected() -> None:
    angle, _ = _swing_profile(backswing_s=0.80, downswing_s=0.25)
    track = _track(angle)
    with pytest.raises(Exception, match="quiet_fraction"):
        estimate_swing_tempo(track, quiet_fraction=1.5)
    with pytest.raises(Exception, match="quiet_fraction"):
        estimate_swing_tempo(track, quiet_fraction=0.0)


def test_output_is_model_scenario_not_authoritative() -> None:
    angle, _ = _swing_profile(backswing_s=0.80, downswing_s=0.25)
    tempo = estimate_swing_tempo(_track(angle))
    assert tempo.provenance_tag == "model_scenario"
    assert tempo.authoritative is False
    assert tempo.fps == pytest.approx(FPS)
    assert "shaft" in tempo.units
