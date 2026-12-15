"""Animated flight video of the showpiece render (SHOW-C7, #14563)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.shared.python.impact_parameters.conditions import ImpactConditions
from src.shared.python.impact_parameters.flight_report import (
    FlightSummary,
    overlay_lines,
)
from src.shared.python.impact_parameters.flight_video import (
    file_sha256,
    flight_frames,
    frame_schedule,
    render_flight_video,
    trajectory_sha256,
)

pytestmark = pytest.mark.unit
CONDITIONS = ImpactConditions(110.0, -4.0, 1.0, 2.0)
SIZE = (240, 160)
FPS = 10.0
COARSE_FPS = 2.0  # few frames for the pixel tests


def _flight(*, valid: bool = True, times: bool = True) -> FlightSummary:
    """100 m carry, 4 s, 30 m apex parabola (or the same, flagged invalid)."""
    t = np.linspace(0.0, 4.0, 41)
    path = np.column_stack([25.0 * t, np.zeros_like(t), 30.0 * np.sin(np.pi * t / 4.0)])
    return FlightSummary(
        carry_m=100.0, lateral_m=0.0, max_height_m=30.0, flight_time_s=4.0,
        ball_speed_mph=160.0, launch_deg=12.0, spin_rpm=2500.0, down_range_m=100.0,
        trajectory_m=path, times_s=t if times else None,
        valid=valid, invalid_reason="" if valid else "down-range reverses",
    )  # fmt: skip


def test_frame_schedule_samples_the_whole_flight():
    schedule = frame_schedule(_flight(), FPS)
    times = schedule.sample_times_s
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(4.0)
    positions = schedule.interpolate(_flight().trajectory_m)
    assert positions.shape == (times.size, 3)
    assert positions[0] == pytest.approx([0.0, 0.0, 0.0])
    assert positions[-1] == pytest.approx([100.0, 0.0, 0.0])


def test_flight_without_times_is_refused():
    with pytest.raises(ValueError, match="time"):
        frame_schedule(_flight(times=False), FPS)


def test_fps_is_a_contract():
    with pytest.raises(ValueError, match="fps"):
        frame_schedule(_flight(), 0.0)


def test_invalid_flight_is_a_held_annotated_card():
    flight = _flight(valid=False)
    frames = list(flight_frames(flight, CONDITIONS, "bad", fps=FPS, size=SIZE))
    assert len(frames) == int(FPS)  # one second hold
    assert all(np.array_equal(frames[0], frame) for frame in frames)
    assert "down-range reverses" in "\n".join(overlay_lines("bad", CONDITIONS, flight))


def test_frames_move_the_ball_along_the_path():
    frames = list(flight_frames(_flight(), CONDITIONS, "t", fps=COARSE_FPS, size=SIZE))
    assert len(frames) == 9  # 0, 0.5, ..., 4 s
    assert frames[0].shape == (SIZE[1], SIZE[0], 3)
    assert frames[0].dtype == np.uint8
    assert not np.array_equal(frames[0], frames[-1])


def test_render_writes_an_mp4_and_a_matching_receipt(tmp_path):
    pytest.importorskip("cv2")
    receipt = render_flight_video(
        _flight(), CONDITIONS, "anchor", tmp_path / "flight.mp4", fps=FPS, size=SIZE
    )
    assert receipt.path.is_file()
    assert receipt.frames == 41
    # Both endpoints are frames: 41 frames at 10 fps play for 4.1 s.
    assert receipt.duration_s == pytest.approx(4.1)
    assert receipt.duration_s == pytest.approx(receipt.frames / receipt.fps)
    assert receipt.codec
    assert receipt.valid
    expected = hashlib.sha256(receipt.path.read_bytes()).hexdigest()
    assert receipt.sha256 == file_sha256(receipt.path) == expected


def test_receipt_is_a_committable_manifest(tmp_path):
    pytest.importorskip("cv2")
    receipt = render_flight_video(
        _flight(valid=False),
        CONDITIONS,
        "bad",
        tmp_path / "bad.mp4",
        fps=FPS,
        size=SIZE,
    )
    doc = receipt.to_dict()
    assert doc["flight_valid"] is False
    assert doc["path"] == "bad.mp4"
    assert doc["sha256"] == receipt.sha256
    assert doc["trajectory_sha256"] == trajectory_sha256(
        _flight(valid=False).trajectory_m
    )
    assert "n/a" in " ".join(doc["caption"])
    assert len(doc["trajectory_sha256"]) == 64


@pytest.mark.parametrize(
    ("out_name", "kwargs", "match"),
    [("flight.mp4", {"size": (0, 10)}, "size"), ("flight.gif", {}, "mp4")],
)
def test_render_inputs_are_contract_checked(tmp_path, out_name, kwargs, match):
    with pytest.raises(ValueError, match=match):
        render_flight_video(_flight(), CONDITIONS, "t", tmp_path / out_name, **kwargs)
