"""Tests for ball contact, ball flight, and GRF/CoP on driver_v2_bundle.npz (#16055)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.tools.native_viewer_export import (
    contact_verdict,
    flight_tracer,
    impact_card,
    impact_factors,
)
from src.tools.native_viewer_export.ball import SOURCE_STRIKE, attach_ball
from src.tools.native_viewer_export.core import ExportSettings, load_swing_input
from src.tools.native_viewer_export.overlay import build_overlay_feed
from src.tools.native_viewer_export.ztcf_ground import (
    BodyWrench,
    centre_of_pressure,
    net_ground,
)

pytestmark = pytest.mark.unit

BUNDLE_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def _load_driver_v2():
    """Load the real driver_v2_bundle.npz swing input, skipping if absent."""
    if not BUNDLE_PATH.exists():
        pytest.skip(f"bundle fixture missing: {BUNDLE_PATH}")
    pytest.importorskip("mujoco")
    return load_swing_input(BUNDLE_PATH, swing="driver_v2", club="driver")


def test_driver_v2_achieves_ball_contact_within_radius() -> None:
    """attach_ball must find downswing contact on driver_v2_bundle.npz with miss <= ball radius."""
    swing = _load_driver_v2()
    settings = ExportSettings()
    placed, record = attach_ball(swing, settings)
    assert placed.ball is not None and record is not None
    assert placed.ball.source == SOURCE_STRIKE
    assert placed.ball.hide_after_s is not None
    assert 1.2 <= placed.ball.hide_after_s <= 1.5

    series = impact_factors.club_series(placed)
    card = impact_card.card_from_series(series, placed.ball.hide_after_s, placed.ball)
    verdict = contact_verdict.verdict_from_card(card, placed.ball)
    assert verdict.contact is True

    loc_row = next(r for r in card.rows if r.key == "impact_location")
    assert loc_row.value is not None
    assert float(loc_row.value) <= BALL_RADIUS_M * 1000.0


def test_driver_v2_launches_ball_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """flight_for_export must not report 'no impact' or 'no contact: no flight' for driver_v2."""
    swing = _load_driver_v2()
    settings = ExportSettings(ball_flight=flight_tracer.load_tracer_settings())
    placed, _ = attach_ball(swing, settings)
    assert placed.ball is not None and placed.ball.hide_after_s is not None

    series = impact_factors.club_series(placed)
    card = impact_card.card_from_series(series, placed.ball.hide_after_s, placed.ball)
    verdict = contact_verdict.verdict_from_card(card, placed.ball)
    assert verdict.contact is True

    from src.shared.python.physics.rust_kernel import is_rust_available

    if not is_rust_available():
        fake_flight = SimpleNamespace(
            valid=True,
            invalid_reason="",
            trajectory_m=np.array(
                [[0.0, 0.0, 0.0], [100.0, 0.0, 20.0], [210.0, 0.0, 0.0]]
            ),
            times_s=np.array([0.0, 2.75, 5.5]),
            carry_m=210.0,
            max_height_m=28.0,
            lateral_m=0.0,
            flight_time_s=5.5,
            ball_speed_mph=112.0,
            launch_deg=14.0,
            spin_rpm=2600.0,
            spin_axis_deg=2.0,
            smash_factor=1.48,
        )
        monkeypatch.setattr(
            flight_tracer, "flight_for_impact", lambda *_a, **_kw: fake_flight
        )

    play = flight_tracer.flight_for_export(placed, settings, verdict)
    assert play is not None
    assert play.status != flight_tracer.NO_IMPACT
    assert play.status != flight_tracer.NO_CONTACT_STATUS

    # driver_v2_bundle.npz has ~24 deg dynamic loft and -7 deg AoA, yielding ~6672 rpm spin
    # (outside the 3500 rpm driver validity envelope), so draw_invalid_flight=True is
    # needed to inspect the computed trajectory when the Rust kernel is active.
    inspect_settings = ExportSettings(
        ball_flight=dataclasses.replace(
            flight_tracer.load_tracer_settings(), draw_invalid_flight=True
        )
    )
    play_drawn = flight_tracer.flight_for_export(placed, inspect_settings, verdict)
    assert play_drawn is not None
    assert play_drawn.status != flight_tracer.NO_IMPACT
    assert play_drawn.status != flight_tracer.NO_CONTACT_STATUS
    assert play_drawn.path_m is not None and len(play_drawn.path_m) >= 2


def test_driver_v2_grf_cop_reflects_bundle_unilateral_contact() -> None:
    """Physical GRF/CoP on driver_v2_bundle.npz accurately reflects unilateral trail-foot contact at impact."""
    swing = _load_driver_v2()
    feed, _ = build_overlay_feed(swing, "mujoco")

    # Around impact (t=1.350s), driver_v2_bundle.npz lifts the lead (left) foot,
    # leaving unilateral trail-foot contact even though CoM shifts toward lead (-y).
    impact_frame = feed.frame_at(1350)
    left_imp = next(
        (w for w in impact_frame.wrenches if w.label == "contact:grf_left"), None
    )
    right_imp = next(
        (w for w in impact_frame.wrenches if w.label == "contact:grf_right"), None
    )
    net_imp = next(
        (w for w in impact_frame.wrenches if w.label == "contact:grf_net"), None
    )
    assert left_imp is None or (
        left_imp.force_n is not None and left_imp.force_n[2] < 5.0
    )
    assert (
        right_imp is not None
        and right_imp.force_n is not None
        and right_imp.force_n[2] > 400.0
    )
    assert net_imp is not None and net_imp.point_m[1] > 0.20

    # Post-impact (t=1.400s), lead foot lands and net CoP shifts to the lead (-y) side.
    post_frame = feed.frame_at(1400)
    left_post = next(
        (w for w in post_frame.wrenches if w.label == "contact:grf_left"), None
    )
    net_post = next(
        (w for w in post_frame.wrenches if w.label == "contact:grf_net"), None
    )
    assert (
        left_post is not None
        and left_post.force_n is not None
        and left_post.force_n[2] > 1500.0
    )
    assert net_post is not None and net_post.point_m[1] < -0.10


def test_ztcf_ground_net_cop_shifts_toward_loaded_lead_foot() -> None:
    """net_ground and centre_of_pressure shift CoP toward the loaded lead foot."""
    left = BodyWrench("calcn_l", (1.0, -0.25, 0.0), (0.0, 0.0, 900.0), (0.0, 0.0, 0.0))
    right = BodyWrench("calcn_r", (1.0, 0.30, 0.0), (0.0, 0.0, 100.0), (0.0, 0.0, 0.0))
    net = net_ground((left, right))
    assert net is not None
    cop = centre_of_pressure(
        net.point_m, net.force_n or (0.0, 0.0, 0.0), net.torque_nm or (0.0, 0.0, 0.0)
    )
    assert cop is not None
    expected_y = (900.0 * -0.25 + 100.0 * 0.30) / 1000.0
    assert math.isclose(cop[1], expected_y, abs_tol=1e-9)
