"""Club-shaft track from 2-D grip/head keypoints (#16390).

The track is pure image-space geometry: a rigid shaft stroke, masked where the
detector is unconfident or the stroke is implausible, and never bridged across
a gap. It is a ``model_scenario`` (ADR 0041), not an observed measurement.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.motion_capture.reconstruct.club_track import (
    ClubShaftTrack,
    track_club_shaft,
)

pytestmark = pytest.mark.unit

FPS = 240.0
SHAFT_PX = 100.0


def _rotating_shaft(
    frames: int, deg_per_s: float, start_deg: float = 45.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(frames) / FPS
    angle = np.deg2rad(start_deg + deg_per_s * t)
    grip = np.zeros((frames, 2))
    head = np.column_stack((np.cos(angle), np.sin(angle))) * SHAFT_PX
    return grip, head, np.ones(frames)


def test_constant_rotation_recovers_angle_and_angular_velocity() -> None:
    grip, head, conf = _rotating_shaft(240, 180.0)
    track = track_club_shaft(grip, head, conf, FPS)
    assert isinstance(track, ClubShaftTrack)
    assert track.frames == 240
    assert track.frames_observed == 240
    assert track.shaft_length_px == pytest.approx(SHAFT_PX)
    interior = slice(2, -2)
    assert np.nanmean(track.angular_velocity_deg_s[interior]) == pytest.approx(180.0)
    # Central differences of a sampled circle are short by dtheta**2 / 6.
    assert track.peak_head_speed_px_s == pytest.approx(np.pi * SHAFT_PX, rel=1e-5)
    assert track.angle_deg[0] == pytest.approx(45.0)


def test_angle_unwraps_across_the_half_turn() -> None:
    grip, head, conf = _rotating_shaft(240, 180.0)
    track = track_club_shaft(grip, head, conf, FPS)
    angles = track.angle_deg[np.isfinite(track.angle_deg)]
    assert np.all(np.diff(angles) > 0)
    assert angles[-1] - angles[0] == pytest.approx(180.0 * 239.0 / 240.0)


def test_implausible_shaft_length_is_masked_not_fitted() -> None:
    grip, head, conf = _rotating_shaft(30, 0.0)
    head[10] *= 2.0
    track = track_club_shaft(grip, head, conf, FPS)
    assert np.isnan(track.angle_deg[10])
    assert track.frames_observed == 29


def test_low_confidence_gap_is_never_bridged() -> None:
    grip, head, conf = _rotating_shaft(30, 90.0)
    conf[12:15] = 0.0
    track = track_club_shaft(grip, head, conf, FPS)
    assert np.all(np.isnan(track.head_speed_px_s[12:15]))
    assert np.isfinite(track.head_speed_px_s[11])
    assert np.isfinite(track.head_speed_px_s[15])


def test_output_is_model_scenario_not_authoritative() -> None:
    grip, head, conf = _rotating_shaft(10, 0.0)
    track = track_club_shaft(grip, head, conf, FPS)
    assert track.provenance_tag == "model_scenario"
    assert track.authoritative is False
    assert "pixels" in track.units


def test_mismatched_shapes_are_rejected() -> None:
    grip, head, conf = _rotating_shaft(10, 0.0)
    with pytest.raises(Exception, match="same shape"):
        track_club_shaft(grip, head[:-1], conf, FPS)


def test_too_few_observed_frames_are_rejected() -> None:
    grip, head, conf = _rotating_shaft(10, 0.0)
    conf[:] = 0.0
    with pytest.raises(Exception, match="observed"):
        track_club_shaft(grip, head, conf, FPS)
