"""Unit tests for :mod:`anthropometrics.marker_segment_fit`.

Covers the marker-derived elbow angle, the law-of-cosines flexion implied
by a candidate segment pair, a deterministic bounded fit on synthetic
arm chains (two subjects, biased model settings), the marker-RMS
non-regression gate, fail-closed refusal on unreconstructable markers,
Design-by-Contract error paths, and marker-fitted segment inertia.

All marker data here is synthetic; no optical capture data is used.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from anthropometrics.marker_segment_fit import (
    ArmSegmentSettings,
    SegmentLengthSetting,
    elbow_flexion_deg,
    fit_arm_segment_dimensions,
    fitted_segment_inertia,
    implied_elbow_flexion_deg,
)


# --------------------------------------------------------------------------- #
# Synthetic arm builders.                                                     #
# --------------------------------------------------------------------------- #
def _arm_markers(
    upper_arm_m: float,
    forearm_m: float,
    *,
    n_frames: int = 60,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Synthetic shoulder/elbow/wrist trajectories for an exact arm chain.

    Every frame is built from the two segment lengths and a flexion angle
    that sweeps from 15 deg to 70 deg, so the marker-derived lengths are
    exactly ``upper_arm_m`` and ``forearm_m`` and the marker-derived
    flexion is known analytically.
    """
    rng = np.random.default_rng(seed)
    flexions = np.linspace(math.radians(15.0), math.radians(70.0), n_frames)
    shoulder = rng.normal(scale=0.05, size=(n_frames, 3))
    elbow = np.empty((n_frames, 3))
    wrist = np.empty((n_frames, 3))
    for frame, flexion in enumerate(flexions):
        # d = |shoulder - wrist| for interior angle (pi - flexion).
        d = math.sqrt(
            upper_arm_m**2
            + forearm_m**2
            + 2.0 * upper_arm_m * forearm_m * math.cos(flexion)
        )
        direction = np.array([math.cos(0.3 * frame), math.sin(0.3 * frame), 0.2])
        direction /= np.linalg.norm(direction)
        normal = np.cross(direction, np.array([0.0, 0.0, 1.0]))
        normal /= np.linalg.norm(normal)
        x = (upper_arm_m**2 - forearm_m**2 + d**2) / (2.0 * d)
        h = math.sqrt(max(upper_arm_m**2 - x**2, 0.0))
        elbow[frame] = shoulder[frame] + x * direction + h * normal
        wrist[frame] = shoulder[frame] + d * direction
    return {"LSHO": shoulder, "LELB": elbow, "LWRI": wrist}


def _settings(
    upper_arm_model_m: float = 0.26,
    forearm_model_m: float = 0.21,
    *,
    upper_arm_tolerance_m: float = 0.01,
    forearm_tolerance_m: float = 0.01,
    elbow_tolerance_deg: float = 2.0,
    marker_rms_tolerance_m: float = 1e-6,
) -> ArmSegmentSettings:
    return ArmSegmentSettings(
        upper_arm=SegmentLengthSetting(
            name="upper_arm",
            model_length_m=upper_arm_model_m,
            min_length_m=0.20,
            max_length_m=0.38,
            length_tolerance_m=upper_arm_tolerance_m,
        ),
        forearm=SegmentLengthSetting(
            name="forearm",
            model_length_m=forearm_model_m,
            min_length_m=0.17,
            max_length_m=0.33,
            length_tolerance_m=forearm_tolerance_m,
        ),
        shoulder_marker="LSHO",
        elbow_marker="LELB",
        wrist_marker="LWRI",
        elbow_tolerance_deg=elbow_tolerance_deg,
        marker_rms_tolerance_m=marker_rms_tolerance_m,
    )


def _events(n_frames: int = 60) -> dict[str, int]:
    return {"address": 0, "impact": n_frames - 1}


# --------------------------------------------------------------------------- #
# Marker-derived and implied elbow flexion.                                   #
# --------------------------------------------------------------------------- #
def test_elbow_flexion_deg_right_angle_is_ninety() -> None:
    flexion = elbow_flexion_deg(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
    )
    assert flexion == pytest.approx(90.0)


def test_elbow_flexion_deg_straight_arm_is_zero() -> None:
    flexion = elbow_flexion_deg(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
    )
    assert flexion == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "shoulder, elbow, wrist",
    [
        (
            np.array([0.0, 0.0, np.nan]),
            np.array([1.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    ],
)
def test_elbow_flexion_deg_rejects_degenerate_markers(
    shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        elbow_flexion_deg(shoulder, elbow, wrist)


def test_implied_elbow_flexion_matches_marker_geometry() -> None:
    upper_arm, forearm = 0.30, 0.25
    flexion = math.radians(40.0)
    d = math.sqrt(
        upper_arm**2 + forearm**2 + 2.0 * upper_arm * forearm * math.cos(flexion)
    )
    assert implied_elbow_flexion_deg(upper_arm, forearm, d) == pytest.approx(
        math.degrees(flexion)
    )


def test_implied_elbow_flexion_clamps_unclosable_triangle() -> None:
    assert implied_elbow_flexion_deg(0.2, 0.2, 1.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        implied_elbow_flexion_deg(-0.2, 0.2, 0.3)


# --------------------------------------------------------------------------- #
# Fit: multi-subject recovery, tolerances and non-regression.                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "upper_arm_m, forearm_m, seed",
    [(0.30, 0.25, 0), (0.33, 0.28, 1)],
)
def test_fit_recovers_subject_segment_lengths(
    upper_arm_m: float, forearm_m: float, seed: int
) -> None:
    markers = _arm_markers(upper_arm_m, forearm_m, seed=seed)
    report = fit_arm_segment_dimensions(markers, _settings(), _events())

    assert report.accepted is True
    assert report.ok is True
    assert report.marker_rms_after_m <= report.marker_rms_before_m + 1e-6
    by_name = {record.name: record for record in report.segments}
    assert by_name["upper_arm"].fitted_length_m == pytest.approx(upper_arm_m, abs=0.01)
    assert by_name["forearm"].fitted_length_m == pytest.approx(forearm_m, abs=0.01)
    assert by_name["upper_arm"].within_tolerance_after is True
    assert by_name["forearm"].within_tolerance_after is True
    for record in report.elbow:
        assert record.within_tolerance_after is True


def test_fit_reduces_elbow_flexion_error_for_biased_model() -> None:
    markers = _arm_markers(0.30, 0.25)
    report = fit_arm_segment_dimensions(markers, _settings(), _events())

    for record in report.elbow:
        error_before = abs(record.model_before_deg - record.marker_deg)
        error_after = abs(record.model_after_deg - record.marker_deg)
        assert error_after <= error_before + 1e-9


def test_fit_uses_subject_settings_not_literals() -> None:
    markers = _arm_markers(0.30, 0.25)
    settings = _settings(0.26, 0.21, upper_arm_tolerance_m=0.02)
    report = fit_arm_segment_dimensions(markers, settings, _events())
    by_name = {record.name: record for record in report.segments}
    assert by_name["upper_arm"].model_length_m == 0.26
    assert by_name["forearm"].model_length_m == 0.21
    assert by_name["upper_arm"].tolerance_m == 0.02


def test_fit_refuses_when_markers_are_unreconstructable() -> None:
    n_frames = 10
    shoulder = np.zeros((n_frames, 3))
    wrist = np.tile(np.array([1.0, 0.0, 0.0]), (n_frames, 1))
    elbow = np.tile(np.array([0.5, 0.1, 0.0]), (n_frames, 1))
    markers = {"LSHO": shoulder, "LELB": elbow, "LWRI": wrist}

    report = fit_arm_segment_dimensions(markers, _settings(), _events(n_frames))

    assert report.accepted is False
    assert report.refusal_reason == "no_reconstructable_frames"
    for record in report.segments:
        assert record.fitted_length_m == record.model_length_m


def test_report_to_dict_is_json_serialisable() -> None:
    import json

    report = fit_arm_segment_dimensions(
        _arm_markers(0.30, 0.25), _settings(), _events()
    )
    payload = report.to_dict()
    encoded = json.dumps(payload)
    assert "segments" in payload
    assert "elbow" in payload
    assert "marker_rms_before_m" in payload
    assert encoded


# --------------------------------------------------------------------------- #
# Design-by-Contract guards.                                                  #
# --------------------------------------------------------------------------- #
def test_fit_rejects_unknown_marker() -> None:
    markers = _arm_markers(0.30, 0.25)
    del markers["LWRI"]
    with pytest.raises(ValueError):
        fit_arm_segment_dimensions(markers, _settings(), _events())


def test_fit_rejects_mismatched_frame_counts() -> None:
    markers = _arm_markers(0.30, 0.25)
    markers["LWRI"] = markers["LWRI"][:-1]
    with pytest.raises(ValueError):
        fit_arm_segment_dimensions(markers, _settings(), _events())


def test_fit_rejects_event_frame_out_of_range() -> None:
    with pytest.raises(ValueError):
        fit_arm_segment_dimensions(
            _arm_markers(0.30, 0.25), _settings(), {"address": 0, "impact": 999}
        )


def test_fit_rejects_model_length_outside_bounds() -> None:
    settings = _settings()
    bad = ArmSegmentSettings(
        upper_arm=SegmentLengthSetting("upper_arm", 0.50, 0.20, 0.38, 0.01),
        forearm=settings.forearm,
        shoulder_marker="LSHO",
        elbow_marker="LELB",
        wrist_marker="LWRI",
        elbow_tolerance_deg=2.0,
        marker_rms_tolerance_m=1e-6,
    )
    with pytest.raises(ValueError):
        fit_arm_segment_dimensions(_arm_markers(0.30, 0.25), bad, _events())


def test_fit_rejects_negative_tolerance() -> None:
    settings = _settings(elbow_tolerance_deg=-1.0)
    with pytest.raises(ValueError):
        fit_arm_segment_dimensions(_arm_markers(0.30, 0.25), settings, _events())


# --------------------------------------------------------------------------- #
# Marker-fitted segment inertia.                                              #
# --------------------------------------------------------------------------- #
def test_fitted_segment_inertia_scales_with_length_squared() -> None:
    short = fitted_segment_inertia(
        length_m=0.25, mass_kg=2.0, gyration_ratios=(0.4, 0.4, 0.2)
    )
    long = fitted_segment_inertia(
        length_m=0.50, mass_kg=2.0, gyration_ratios=(0.4, 0.4, 0.2)
    )
    assert short[0] == pytest.approx(2.0 * (0.4 * 0.25) ** 2)
    assert long[0] == pytest.approx(4.0 * short[0])
    assert long[2] == pytest.approx(4.0 * short[2])


def test_fitted_segment_inertia_rejects_non_positive_mass() -> None:
    with pytest.raises(ValueError):
        fitted_segment_inertia(
            length_m=0.25, mass_kg=0.0, gyration_ratios=(0.4, 0.4, 0.2)
        )
