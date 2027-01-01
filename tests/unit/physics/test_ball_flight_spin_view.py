"""Headless ball-flight spin view core (#18320, parity per #18328)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.physics.ball_flight_spin_view import (
    APPROACH_END,
    CONTACT_END,
    DIMPLES,
    ILLUSTRATIVE_COMPRESSION_FRACTION,
    IMPACT_CYCLE_S,
    IMPACT_PHASE_LABELS,
    LAUNCH_END,
    LOGO,
    SPIN_SLOWDOWN_FACTOR,
    SPIN_VIEW_SCHEMA_VERSION,
    STATIC_IMPACT_POS,
    STRAIGHT_LATERAL_EPSILON_M,
    STRAIGHT_TILT_EPSILON_DEG,
    ball_frame,
    build_spin_readout,
    curve_direction_for_flight,
    curve_direction_from_tilt,
    curve_direction_label,
    impact_contract,
    impact_frame_at,
    project_ball_points,
    rotate_about_axis,
    spin_axis_unit,
    spin_view,
)
from src.shared.python.physics.flight_models import UnifiedLaunchConditions

pytestmark = pytest.mark.unit


def test_readout_maps_tilt_sign_to_flight_model_curve_direction() -> None:
    assert curve_direction_from_tilt(12.0) == "left"
    assert curve_direction_from_tilt(-12.0) == "right"
    assert curve_direction_from_tilt(0.0) == "straight"
    assert curve_direction_from_tilt(STRAIGHT_TILT_EPSILON_DEG) == "straight"
    assert curve_direction_for_flight(12.0, 14.2) == "left"
    assert curve_direction_for_flight(-12.0, -14.2) == "right"
    assert curve_direction_for_flight(12.0, None) == "left"
    assert curve_direction_for_flight(12.0, STRAIGHT_LATERAL_EPSILON_M) == "straight"
    assert curve_direction_label("left") == "Draw / hook — curves left"
    assert curve_direction_label("right") == "Fade / slice — curves right"
    assert curve_direction_label("straight") == "Straight — pure backspin"
    with pytest.raises(ValueError):
        curve_direction_label("leftish")


def test_readout_slows_spin_by_stated_factor_and_rejects_bad_values() -> None:
    readout = build_spin_readout(2600.0, 12.0, 14.2)
    assert readout["schema_version"] == SPIN_VIEW_SCHEMA_VERSION
    assert readout["slowdown_factor"] == SPIN_SLOWDOWN_FACTOR
    assert readout["display_rev_per_sec"] == pytest.approx(
        2600.0 / 60.0 / SPIN_SLOWDOWN_FACTOR
    )
    assert readout["display_period_s"] == pytest.approx(
        1.0 / readout["display_rev_per_sec"]
    )
    assert readout["curve_direction"] == "left"
    assert "draw" in readout["curve_label"].lower()
    assert "left" in readout["curve_label"].lower()
    zero = build_spin_readout(0.0, 0.0)
    assert zero["display_rev_per_sec"] == 0.0
    assert zero["display_period_s"] is None
    for args in (
        (-1.0, 0.0),
        (2600.0, 91.0),
        (math.nan, 0.0),
        (2600.0, math.inf),
    ):
        with pytest.raises(ValueError):
            build_spin_readout(*args)
    with pytest.raises(ValueError):
        build_spin_readout(2600.0, 0.0, slowdown_factor=0.0)
    with pytest.raises(ValueError):
        build_spin_readout(2600.0, 0.0, math.nan)
    with pytest.raises(ValueError):
        curve_direction_from_tilt(math.nan)


@pytest.mark.parametrize("tilt_deg", [-90.0, -30.0, 0.0, 12.0, 45.0, 90.0])
def test_spin_axis_unit_matches_flight_model_spin_vector(tilt_deg: float) -> None:
    launch = UnifiedLaunchConditions(
        ball_speed=70.0,
        launch_angle=math.radians(12.0),
        spin_rate=2600.0,
        spin_axis_angle=math.radians(tilt_deg),
    )
    vector = launch.get_spin_vector()
    unit = np.asarray(spin_axis_unit(tilt_deg))
    np.testing.assert_allclose(unit, vector / np.linalg.norm(vector), atol=1e-12)
    assert math.hypot(*unit) == pytest.approx(1.0, abs=1e-12)


def test_ball_frame_rotates_about_spin_axis_and_keeps_near_hemisphere() -> None:
    axis = spin_axis_unit(15.0)
    rotated = rotate_about_axis((0.0, 0.0, 1.0), axis, math.pi)
    assert math.hypot(*rotated) == pytest.approx(1.0, abs=1e-12)
    along = sum(a * b for a, b in zip(rotated, axis, strict=True))
    assert along == pytest.approx(math.sin(math.radians(15.0)), abs=1e-12)
    points = project_ball_points(
        [(0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        spin_axis_unit(0.0),
        0.0,
    )
    assert len(points) == 2
    assert max(point["depth"] for point in points) == pytest.approx(1.0, abs=1e-10)
    assert len(DIMPLES) == 46
    assert LOGO == (0.0, 0.0, 1.0)
    frame = ball_frame(45.0, 0.0)
    assert frame["axis_unit"] == pytest.approx(list(spin_axis_unit(45.0)))
    assert frame["dimples"]
    pole = project_ball_points([spin_axis_unit(45.0)], spin_axis_unit(45.0), 0.0)[0]
    assert pole["x"] == pytest.approx(math.cos(math.radians(45.0)), abs=1e-12)
    assert pole["y"] == pytest.approx(math.sin(math.radians(45.0)), abs=1e-12)


def test_illustrative_impact_frame_contract() -> None:
    peak_pos = APPROACH_END + (CONTACT_END - APPROACH_END) * 0.5
    peak = impact_frame_at(peak_pos)
    assert peak["phase"] == "contact"
    assert peak["progress"] == pytest.approx(0.5)
    assert peak["compression"] == pytest.approx(1.0)
    assert peak["ball_rx"] == pytest.approx(
        20.0 * (1.0 - ILLUSTRATIVE_COMPRESSION_FRACTION)
    )
    assert peak["ball_rx"] * peak["ball_ry"] == pytest.approx(400.0)
    assert peak["ball_cx"] + peak["ball_rx"] == pytest.approx(135.0)
    assert peak["ball_ry"] > peak["ball_rx"]
    assert peak["illustrative"] is True
    assert peak["cycle_s"] == IMPACT_CYCLE_S
    assert peak["phase_label"] == IMPACT_PHASE_LABELS["contact"]
    assert impact_frame_at(0.1)["phase"] == "approach"
    assert impact_frame_at(0.1)["compression"] == 0.0
    assert impact_frame_at(0.7)["phase"] == "launch"
    assert impact_frame_at(0.97)["phase"] == "settle"
    assert impact_frame_at(peak_pos + 1.0)["compression"] == pytest.approx(
        peak["compression"]
    )
    assert impact_frame_at(STATIC_IMPACT_POS)["phase"] == "contact"
    assert impact_frame_at(-0.1)["phase"] == "launch"
    with pytest.raises(ValueError):
        impact_frame_at(math.nan)


def test_spin_view_payload_is_versioned_and_shared() -> None:
    view = spin_view(
        2600.0, 12.0, 14.2, spin_angle_rad=0.5, cycle_pos=STATIC_IMPACT_POS
    )
    assert view["schema_version"] == SPIN_VIEW_SCHEMA_VERSION
    assert view["spin_readout"]["curve_direction"] == "left"
    assert view["spin_axis_unit"] == pytest.approx(list(spin_axis_unit(12.0)))
    assert view["ball_frame"]["spin_angle_rad"] == 0.5
    assert view["impact_frame"]["phase"] == "contact"
    assert view["impact_frame"]["illustrative"] is True
    assert view["impact_contract"] == {
        "illustrative": True,
        "cycle_s": IMPACT_CYCLE_S,
        "static_pos": STATIC_IMPACT_POS,
        "approach_end": APPROACH_END,
        "contact_end": CONTACT_END,
        "launch_end": LAUNCH_END,
        "compression_fraction": ILLUSTRATIVE_COMPRESSION_FRACTION,
        "phase_labels": dict(IMPACT_PHASE_LABELS),
    }
    assert impact_contract() == view["impact_contract"]
    assert impact_contract() is not impact_contract()
