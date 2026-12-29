"""Capture analysis into the manifest contract (#17824), synthetic only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import SequenceConvention
from src.shared.python.reporting.swing_report.capture import (
    FittedShaft,
    SwingCapture,
    SwingContext,
    capture_from_keypoints,
    capture_from_markers,
    load_capture,
)
from src.shared.python.reporting.swing_report.capture_manifest import (
    analyze_capture,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_context, _capture = syn.make_context, syn.make_capture
LIMIT_RAD, SHAFT = syn.LIMIT_RAD, syn.SHAFT


def _at(series: np.ndarray, time_s: float) -> float:
    return float(np.interp(time_s, syn.TIMES, series))


@pytest.mark.parametrize("handedness", ["right", "left"])
def test_manifest_recovers_the_analytic_swing(handedness: str) -> None:
    manifest = analyze_capture(_capture(handedness)).manifest
    events = {k: v["elapsed_ms"] for k, v in manifest.events.items()}
    assert events["Top"] == pytest.approx((syn.TOP_S - 0.5) * 1e3, abs=1.0)
    assert events["Address"] == 0.0
    assert events["Impact"] == pytest.approx(1100.0)
    assert manifest.clock["impact_offset_ms"] == -events["Impact"]
    assert manifest.clock["dt_ms"] == pytest.approx(4.0)

    metrics = manifest.metrics
    for name, peak in syn.PEAK_S.items():
        key = f"sequence_fsp_normal_{name}"
        assert metrics[f"{key}_peak_before_impact"]["value"] == pytest.approx(
            (syn.IMPACT_S - peak) * 1e3, abs=1e-6
        )
    normal = syn.make_swing(handedness).normal
    np.testing.assert_allclose(
        manifest.conventions["plane"]["normal"], normal, atol=1e-6
    )
    club = metrics["sequence_fsp_normal_club_peak_speed"]
    assert club["value"] == pytest.approx(np.degrees(35.0), rel=2e-3)
    assert metrics["sequence_fsp_normal_club_speed_gain"]["value"] == pytest.approx(
        35.0 / 16.0, rel=2e-3
    )

    separation = np.degrees(syn.angle("pelvis") - syn.angle("thorax"))
    top_s = 0.5 + events["Top"] / 1e3
    assert metrics["x_factor_cardan_axial_top"]["value"] == pytest.approx(
        _at(separation, top_s), abs=1e-3
    )
    window = separation[(top_s <= syn.TIMES) & (0.5 + events["P6"] / 1e3 >= syn.TIMES)]
    assert metrics["x_factor_cardan_axial_stretch"]["value"] == pytest.approx(
        max(window.max(), _at(separation, top_s)) - _at(separation, top_s), abs=1e-3
    )
    horizontal = metrics["x_factor_horizontal_projection_top"]["value"]
    assert abs(horizontal - metrics["x_factor_cardan_axial_top"]["value"]) > 0.5


@pytest.mark.parametrize("handedness", ["right", "left"])
@pytest.mark.parametrize("role", ["lead", "trail"])
def test_wrists_read_the_same_for_either_hand(handedness: str, role: str) -> None:
    swing = syn.make_swing(handedness)
    metrics = analyze_capture(_capture(handedness)).manifest.metrics
    for component, series in swing.wrist_deg.items():
        channel = metrics[f"{role}_{component}_impact"]
        assert channel["value"] == pytest.approx(_at(series, syn.IMPACT_S), abs=1e-4)
        assert channel["units"] == "deg"
        rate = np.gradient(series, syn.TIMES)
        assert metrics[f"{role}_{component}_rate_impact"]["value"] == pytest.approx(
            _at(rate, syn.IMPACT_S), abs=0.2
        )
    assert metrics[f"{role}_helical_rate_impact"]["value"] > 0


def test_manifest_sign_table_maps_shared_hand_axes_to_the_reported_angles() -> None:
    """The table assumes X dorsal and Z ulnar axes on both hands."""
    flexion, ulnar = np.radians([20.0, -15.0])
    volar, proximal = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for handedness, lead_side in (("right", "L"), ("left", "R")):
        signs = analyze_capture(_capture(handedness)).manifest.signs
        for role in ("lead", "trail"):
            right = (lead_side == "R") == (role == "lead")
            radial = np.cross(volar, proximal) * (1.0 if right else -1.0)
            axes = np.column_stack([-volar, np.cross(-radial, -volar), -radial])
            assert np.linalg.det(axes) == pytest.approx(1.0)
            flexing = np.cross(-proximal, volar)  # turns the fingers volar
            deviating = np.cross(-proximal, -radial)  # turns the fingers ulnar
            hand = (
                Rotation.from_rotvec(flexion * flexing).as_matrix()
                @ Rotation.from_rotvec(ulnar * deviating).as_matrix()
            )
            raw = Rotation.from_matrix(axes.T @ hand @ axes).as_euler("ZXY")
            assert raw[0] * signs[role][0] == pytest.approx(flexion)
            assert raw[1] * signs[role][1] == pytest.approx(ulnar)


def test_marker_and_video_sources_reproduce_the_same_metrics() -> None:
    swing = syn.make_swing()
    names = list(swing.rotations)
    direct = analyze_capture(_capture()).manifest
    markers = capture_from_markers(
        syn.marker_trajectory(swing), syn.landmark_map(names), _context()
    )
    video = capture_from_keypoints(
        syn.keypoint_sequence(swing),
        syn.landmark_map(names, up_axis="+Z"),
        _context(rotation_residual_rad=1e-7),
    )
    assert (markers.provenance, video.provenance) == ("measured", "fitted")
    for capture in (markers, video):
        found = analyze_capture(capture).manifest
        assert set(found.metrics) == set(direct.metrics)
        for name, channel in direct.metrics.items():
            if "value" in channel:
                assert found.metrics[name]["value"] == pytest.approx(
                    channel["value"], rel=1e-4, abs=1e-3
                ), name
                assert found.metrics[name]["provenance"] == capture.provenance
                assert ("residual" in found.metrics[name]) == (capture is video)
        assert {e["provenance"] for e in found.events.values()} == {capture.provenance}


def test_rigid_or_absent_shaft_fit_is_reported_missing_not_zero() -> None:
    shaft = analyze_capture(_capture()).manifest.shaft
    for name in ("lead_lag", "toe_up_droop"):
        assert shaft[name]["reason"] == "missing_input"
        assert "value" not in shaft[name]


def test_flexible_shaft_deflection_is_published_as_fitted() -> None:
    capture = _capture(rotation_residual_rad=1e-7, shaft=SHAFT)
    manifest = analyze_capture(replace(capture, provenance="fitted")).manifest
    assert manifest.shaft["model"] == "flexible"
    lead = manifest.shaft["lead_lag"]
    assert (lead["value"], lead["bounds"]) == (12.0, (10.5, 13.5))
    assert (lead["provenance"], lead["residual"], lead["event"]) == (
        "fitted",
        0.4,
        "Impact",
    )
    assert manifest.shaft["toe_up_droop"]["value"] == 7.0  # toe-up is positive


def test_missing_segments_become_reasons_and_never_values() -> None:
    capture = _capture()
    kept = {
        k: v
        for k, v in capture.rotations.items()
        if k not in {"thorax", "trail_hand", "lead_upper_arm"}
    }
    metrics = analyze_capture(replace(capture, rotations=kept)).manifest.metrics
    full = analyze_capture(capture).manifest.metrics
    assert set(metrics) == set(full)
    for name in (
        "sequence_norm_thorax_peak_speed",
        "x_factor_cardan_axial_top",
        "trail_flexion_impact",
        "lead_pronation_impact",
    ):
        assert metrics[name]["reason"] == "missing_input", name
        assert "value" not in metrics[name]
    assert "value" in metrics["trail_pronation_impact"]
    assert "value" in metrics["sequence_fsp_normal_club_peak_speed"]
    # The gain needs its own proximal neighbour, not the next one that survived.
    assert metrics["sequence_fsp_normal_club_speed_gain"]["reason"] == "missing_input"


def test_a_gap_at_one_event_only_removes_that_event() -> None:
    capture = _capture()
    hand = capture.rotations["lead_hand"].copy()
    hand[np.isclose(syn.TIMES, syn.IMPACT_S)] = np.nan
    metrics = analyze_capture(
        replace(capture, rotations={**capture.rotations, "lead_hand": hand})
    ).manifest.metrics
    assert metrics["lead_flexion_impact"]["reason"] == "missing_input"
    assert "value" in metrics["lead_flexion_top"]


def test_bounds_grow_with_the_declared_orientation_error() -> None:
    tight = analyze_capture(_capture()).manifest.metrics
    loose = analyze_capture(
        _capture(rotation_limit_rad=np.radians(0.5))
    ).manifest.metrics

    def width(channel: Any) -> float:
        return channel["bounds"][1] - channel["bounds"][0]

    for name, channel in loose.items():
        if "value" in channel:
            assert width(channel) >= width(tight[name]) > 0, name
    assert width(loose["lead_ulnar_deviation_top"]) == pytest.approx(2.0)
    # Never tighter than one frame, however good the orientations are.
    timing = tight["sequence_fsp_normal_club_peak_before_impact"]
    assert width(timing) == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("proximal", "distal", "channel"),
    [
        ("pelvis", "thorax", "x_factor_cardan_axial_top"),
        ("lead_forearm", "lead_hand", "lead_flexion_top"),
        ("lead_upper_arm", "lead_forearm", "lead_pronation_top"),
    ],
)
def test_bounds_widen_as_the_middle_cardan_angle_grows(
    proximal: str, distal: str, channel: str
) -> None:
    """Outer Cardan angles lose precision as the middle angle nears 90 degrees."""
    capture = _capture()
    tilt = Rotation.from_euler("x", 55.0, degrees=True).as_matrix()
    turned = capture.rotations[distal] @ tilt
    found = analyze_capture(
        replace(capture, rotations={**capture.rotations, distal: turned})
    ).manifest
    relative = capture.rotations[proximal].transpose(0, 2, 1) @ turned
    top_s = syn.TIMES[0] + found.events["Top"]["elapsed_ms"] / 1e3
    index = int(np.argmin(np.abs(syn.TIMES - top_s)))
    middle = Rotation.from_matrix(relative[index]).as_euler("ZXY")[1]
    low, high = found.metrics[channel]["bounds"]
    assert (high - low) / 2 == pytest.approx(
        np.degrees(2 * LIMIT_RAD / np.cos(middle)), rel=0.02
    )


def test_bounds_cover_errors_of_the_declared_size() -> None:
    limit = np.radians(0.25)
    clean = analyze_capture(_capture()).manifest.metrics
    capture = _capture(rotation_limit_rad=limit)
    rng = np.random.default_rng(17824)
    noisy = {}
    for name, rotation in capture.rotations.items():
        axis = rng.normal(size=(len(rotation), 3))
        axis *= rng.uniform(0, limit, (len(axis), 1)) / np.linalg.norm(
            axis, axis=1, keepdims=True
        )
        noisy[name] = Rotation.from_rotvec(axis).as_matrix() @ rotation
    # Top moves with the club noise; hold it fixed so values stay comparable.
    noisy["club"] = capture.rotations["club"]
    found = analyze_capture(replace(capture, rotations=noisy)).manifest.metrics
    checked = 0
    for name, channel in found.items():
        if "value" in channel:
            low, high = channel["bounds"]
            assert low <= clean[name]["value"] <= high, name
            checked += 1
    assert checked > 40


def test_unresolved_peak_is_a_reason_not_a_number() -> None:
    late = _capture()
    club = late.rotations["club"].copy()
    context = replace(late.context, impact_s=syn.PEAK_S["club"] + syn.DT)
    result = analyze_capture(
        replace(late, context=context, rotations={**late.rotations, "club": club})
    )
    channel = result.manifest.metrics["sequence_fsp_normal_club_peak_before_impact"]
    assert channel["reason"] == "unresolved"


def test_result_carries_the_full_sequence_report() -> None:
    result = analyze_capture(_capture())
    assert result.sequence.peak_order[SequenceConvention.FSP_NORMAL] == tuple(
        syn.PEAK_S
    )
    assert set(result.wrists) == {"lead", "trail"}
