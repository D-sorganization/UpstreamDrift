"""Blur-streak club-head recovery for the WP-2 club tracker (#16390).

Around impact the club head moves so fast that a keypoint detector loses it:
the head is smeared into a motion-blur streak. A dedicated streak detector
reports the streak's two (unordered) end points; the head at the frame time
(mid-exposure) is the streak midpoint. These tests pin that recovery: keypoint
frames pass through untouched, a streak fills only frames the keypoint missed,
implausible streaks are masked, and nothing is ever interpolated.

Every contract check here must also hold under ``python -O``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.motion_capture.reconstruct.club_blur_streak import (
    BLUR_STREAK_SETTINGS_PATH,
    SOURCE_BLUR_STREAK,
    SOURCE_KEYPOINT,
    SOURCE_MASKED,
    BlurStreakSettings,
    RecoveredHeadTrack,
    load_blur_streak_settings,
    recover_head_from_blur_streaks,
)
from src.motion_capture.reconstruct.club_track import (
    DEFAULT_LENGTH_BAND,
    DEFAULT_MIN_CONFIDENCE,
    track_club_shaft,
)

pytestmark = pytest.mark.unit

FRAMES = 12
FPS = 120.0
SHAFT_PX = 200.0
#: Frames where the keypoint detector loses the head to motion blur.
BLURRED = (6, 7, 8)
#: Projected streak length of a blurred head (px); shorter than the shaft.
STREAK_PX = 40.0
CONF = 0.9


def _swing() -> dict[str, np.ndarray]:
    """A rotating shaft: grip fixed, head on a circle; blurred frames dropped."""
    angle = np.linspace(0.0, np.pi, FRAMES)
    grip = np.tile([400.0, 300.0], (FRAMES, 1))
    head = grip + SHAFT_PX * np.column_stack([np.cos(angle), np.sin(angle)])
    tangent = np.column_stack([-np.sin(angle), np.cos(angle)])
    start = head - 0.5 * STREAK_PX * tangent
    end = head + 0.5 * STREAK_PX * tangent
    head_conf = np.full(FRAMES, CONF)
    streak_conf = np.zeros(FRAMES)
    streak_start = np.full((FRAMES, 2), np.nan)
    streak_end = np.full((FRAMES, 2), np.nan)
    observed_head = head.copy()
    for f in BLURRED:
        observed_head[f] = np.nan
        head_conf[f] = 0.0
        streak_start[f], streak_end[f] = start[f], end[f]
        streak_conf[f] = CONF
    return {
        "grip_px": grip,
        "head_px": observed_head,
        "head_confidence": head_conf,
        "streak_start_px": streak_start,
        "streak_end_px": streak_end,
        "streak_confidence": streak_conf,
        "truth": head,
    }


def _recover(case: dict[str, np.ndarray]) -> RecoveredHeadTrack:
    return recover_head_from_blur_streaks(
        case["grip_px"],
        case["head_px"],
        case["head_confidence"],
        case["streak_start_px"],
        case["streak_end_px"],
        case["streak_confidence"],
    )


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_keypoint_frames_pass_through_untouched() -> None:
    case = _swing()
    track = _recover(case)
    keypoint = [f for f in range(FRAMES) if f not in BLURRED]
    assert all(track.source[f] == SOURCE_KEYPOINT for f in keypoint)
    np.testing.assert_array_equal(track.head_px[keypoint], case["head_px"][keypoint])
    np.testing.assert_array_equal(
        track.confidence[keypoint], case["head_confidence"][keypoint]
    )


def test_blurred_frames_take_the_streak_midpoint() -> None:
    case = _swing()
    track = _recover(case)
    for f in BLURRED:
        assert track.source[f] == SOURCE_BLUR_STREAK
        np.testing.assert_allclose(track.head_px[f], case["truth"][f])
        assert track.confidence[f] == CONF
    assert track.frames_recovered == len(BLURRED)


def test_the_midpoint_does_not_depend_on_endpoint_order() -> None:
    case = _swing()
    swapped = dict(case)
    swapped["streak_start_px"], swapped["streak_end_px"] = (
        case["streak_end_px"],
        case["streak_start_px"],
    )
    np.testing.assert_array_equal(_recover(case).head_px, _recover(swapped).head_px)


def test_a_low_confidence_keypoint_yields_to_the_streak() -> None:
    case = _swing()
    f = BLURRED[0]
    case["head_px"][f] = case["truth"][f] + 50.0  # a poor, unconfident guess
    case["head_confidence"][f] = 0.5 * DEFAULT_MIN_CONFIDENCE
    track = _recover(case)
    assert track.source[f] == SOURCE_BLUR_STREAK
    np.testing.assert_allclose(track.head_px[f], case["truth"][f])


def test_a_frame_with_neither_is_masked_never_interpolated() -> None:
    case = _swing()
    f = BLURRED[1]
    case["streak_start_px"][f] = np.nan
    case["streak_confidence"][f] = 0.0
    track = _recover(case)
    assert track.source[f] == SOURCE_MASKED
    assert np.isnan(track.head_px[f]).all()
    assert track.confidence[f] == 0.0
    # Both neighbours were recovered, yet the gap is not bridged.
    assert track.source[f - 1] == track.source[f + 1] == SOURCE_BLUR_STREAK


def test_an_unconfident_streak_is_masked() -> None:
    case = _swing()
    f = BLURRED[0]
    case["streak_confidence"][f] = (
        0.5 * load_blur_streak_settings().min_streak_confidence
    )
    assert _recover(case).source[f] == SOURCE_MASKED


def test_a_streak_off_the_shaft_circle_is_masked() -> None:
    """A midpoint far outside the shaft-length band is not the club head."""
    case = _swing()
    f = BLURRED[0]
    high = load_blur_streak_settings().length_band[1]
    shift = (high + 1.0) * SHAFT_PX * (case["truth"][f] - case["grip_px"][f]) / SHAFT_PX
    case["streak_start_px"][f] += shift
    case["streak_end_px"][f] += shift
    assert _recover(case).source[f] == SOURCE_MASKED


def test_a_streak_longer_than_allowed_is_masked() -> None:
    case = _swing()
    f = BLURRED[0]
    ratio = load_blur_streak_settings().max_streak_to_shaft_ratio
    centre = case["truth"][f]
    half = np.array([0.5 * (ratio + 1.0) * SHAFT_PX, 0.0])
    case["streak_start_px"][f], case["streak_end_px"][f] = centre - half, centre + half
    assert _recover(case).source[f] == SOURCE_MASKED


def test_a_frame_without_a_grip_is_masked_even_with_a_streak() -> None:
    case = _swing()
    f = BLURRED[0]
    case["grip_px"][f] = np.nan
    assert _recover(case).source[f] == SOURCE_MASKED


def test_the_track_is_a_non_authoritative_model_scenario() -> None:
    track = _recover(_swing())
    assert track.provenance_tag == "model_scenario"
    assert track.authoritative is False
    assert track.reference_shaft_length_px == pytest.approx(SHAFT_PX)


def test_recovered_frames_extend_the_club_shaft_track() -> None:
    """Fed to ``track_club_shaft``, the streak frames become observed frames."""
    case = _swing()
    keypoint_only = track_club_shaft(
        case["grip_px"], case["head_px"], case["head_confidence"], FPS
    )
    track = _recover(case)
    recovered = track_club_shaft(case["grip_px"], track.head_px, track.confidence, FPS)
    assert recovered.frames_observed == keypoint_only.frames_observed + len(BLURRED)
    assert np.isfinite(recovered.angle_deg[list(BLURRED)]).all()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_settings_load_from_the_config_file() -> None:
    raw = json.loads(BLUR_STREAK_SETTINGS_PATH.read_text(encoding="utf-8"))
    settings = load_blur_streak_settings()
    assert settings.min_streak_confidence == raw["min_streak_confidence"]
    assert settings.max_streak_to_shaft_ratio == raw["max_streak_to_shaft_ratio"]
    assert settings.min_reference_frames == raw["min_reference_frames"]


def test_settings_agree_with_the_club_track_gates() -> None:
    """A recovered frame must survive the shaft tracker's own gates."""
    settings = load_blur_streak_settings()
    assert settings.length_band == DEFAULT_LENGTH_BAND
    assert settings.min_keypoint_confidence == DEFAULT_MIN_CONFIDENCE
    assert settings.min_streak_confidence >= DEFAULT_MIN_CONFIDENCE


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("min_keypoint_confidence", 1.5, ValueError),
        ("min_keypoint_confidence", True, TypeError),
        ("min_streak_confidence", float("nan"), ValueError),
        ("min_streak_confidence", -0.1, ValueError),
        ("length_band", (1.5, 0.5), ValueError),
        ("length_band", (0.0, 1.5), ValueError),
        ("length_band", (0.5,), ValueError),
        ("max_streak_to_shaft_ratio", 0.0, ValueError),
        ("max_streak_to_shaft_ratio", float("inf"), ValueError),
        ("min_reference_frames", 0, ValueError),
        ("min_reference_frames", True, TypeError),
        ("min_reference_frames", 2.5, TypeError),
    ],
)
def test_invalid_settings_are_rejected(
    field: str, value: object, error: type[Exception]
) -> None:
    overrides: dict[str, Any] = {field: value}
    with pytest.raises(error, match=field):
        replace(load_blur_streak_settings(), **overrides)


@pytest.mark.parametrize("key", ["min_streak_confidence", "length_band"])
def test_a_missing_setting_names_the_file_and_field(tmp_path: Path, key: str) -> None:
    raw = json.loads(BLUR_STREAK_SETTINGS_PATH.read_text(encoding="utf-8"))
    del raw[key]
    path = tmp_path / "streak.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=f"streak.json.*{key}"):
        load_blur_streak_settings(path)


# ---------------------------------------------------------------------------
# Contract checks (must hold under python -O)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("grip_px", np.zeros((FRAMES, 3))),
        ("head_px", np.zeros((FRAMES - 1, 2))),
        ("streak_start_px", np.zeros(FRAMES)),
        ("head_confidence", np.zeros(FRAMES - 1)),
        ("streak_confidence", np.zeros((FRAMES, 1))),
    ],
)
def test_misshapen_inputs_are_rejected(name: str, value: np.ndarray) -> None:
    case = _swing()
    case[name] = value
    with pytest.raises(ValueError, match=name):
        _recover(case)


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1])
def test_confidences_must_be_finite_unit_values(bad: float) -> None:
    case = _swing()
    case["streak_confidence"][0] = bad
    with pytest.raises(ValueError, match="streak_confidence"):
        _recover(case)


def test_too_few_keypoint_frames_to_size_the_shaft_is_rejected() -> None:
    case = _swing()
    needed = load_blur_streak_settings().min_reference_frames
    case["head_confidence"][:] = 0.0
    case["head_confidence"][: needed - 1] = CONF
    with pytest.raises(ValueError, match="reference"):
        _recover(case)


def test_settings_must_be_blur_streak_settings() -> None:
    case = _swing()
    bad: Any = {"min_streak_confidence": 0.3}
    with pytest.raises(TypeError, match="settings"):
        recover_head_from_blur_streaks(
            case["grip_px"],
            case["head_px"],
            case["head_confidence"],
            case["streak_start_px"],
            case["streak_end_px"],
            case["streak_confidence"],
            settings=bad,
        )


def test_settings_type_is_exported() -> None:
    assert isinstance(load_blur_streak_settings(), BlurStreakSettings)
