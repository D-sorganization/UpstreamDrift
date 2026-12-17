"""Operator screens: the missing-sensor offer and the one-screen Stop summary (#16853)."""

from __future__ import annotations

import re
from typing import Any

import pytest

from src.motion_capture.rig.hackmotion.settings import load_hackmotion_settings
from src.motion_capture.rig.hackmotion.summary import (
    StopSummary,
    missing_sensor_message,
)
from src.motion_capture.rig.plan import CaptureMode
from src.motion_capture.rig.session import CameraStats, CaptureOutcome, SessionManifest

pytestmark = pytest.mark.unit

SETTINGS = load_hackmotion_settings()
MODE = CaptureMode(width=640, height=480, fps=60)
DURATION_S = 2.0
FULL = int(DURATION_S * MODE.fps)


def _camera(view: str, frames: int, state: str = "ok") -> CameraStats:
    return CameraStats(
        view=view,
        identity=f"id-{view}",
        requested_mode=MODE,
        frames=frames,
        state=state,
    )


def _manifest(*cameras: CameraStats) -> SessionManifest:
    return SessionManifest(
        plan_name="p",
        started_utc="2026-12-16T00:00:00+00:00",
        duration_s=DURATION_S,
        cameras=cameras,
        outcome=CaptureOutcome.SUPPORTED,
    )


def _imu(verdict: str, present: list[str], quality: str) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "wrists": {"expected": list(SETTINGS.expected_wrists), "present": present},
        "timing": {"quality": quality},
    }


def test_stop_summary_fits_one_screen_with_every_count() -> None:
    manifest = _manifest(_camera("a", FULL), _camera("b", FULL), _camera("c", FULL - 3))
    imu = _imu("complete", list(SETTINGS.expected_wrists), "anchored_2tap")
    summary = StopSummary.from_session(manifest, imu)
    text = summary.render(SETTINGS.summary_max_lines)
    assert "Cameras 3/3" in text
    n = len(SETTINGS.expected_wrists)
    assert f"Wrists {n}/{n}" in text
    assert "Sync quality: anchored_2tap" in text
    assert "Frames dropped: 3" in text
    assert len(text.splitlines()) <= SETTINGS.summary_max_lines


def test_stop_summary_counts_a_dead_camera_and_a_lost_wrist() -> None:
    manifest = _manifest(_camera("a", FULL), _camera("b", 0, state="no_stream"))
    imu = _imu("partial_imu", [SETTINGS.expected_wrists[0]], "unanchored")
    text = StopSummary.from_session(manifest, imu).render(SETTINGS.summary_max_lines)
    assert "Cameras 1/2" in text
    assert f"Wrists 1/{len(SETTINGS.expected_wrists)}" in text
    assert f"Frames dropped: {FULL}" in text
    assert "partial" in text.lower()


def test_cameras_only_summary_says_so() -> None:
    manifest = _manifest(_camera("a", FULL))
    imu = _imu("cameras_only", [], "unanchored")
    text = StopSummary.from_session(manifest, imu).render(SETTINGS.summary_max_lines)
    assert "cameras only" in text.lower()


def test_summary_refuses_to_exceed_one_screen() -> None:
    manifest = _manifest(_camera("a", FULL))
    imu = _imu("complete", list(SETTINGS.expected_wrists), "anchored_2tap")
    with pytest.raises(ValueError, match="screen"):
        StopSummary.from_session(manifest, imu).render(1)


def test_missing_sensor_message_is_plain_and_offers_cameras_only() -> None:
    missing = [SETTINGS.expected_wrists[-1]]
    text = missing_sensor_message(missing)
    assert missing[0] in text
    assert "record cameras only" in text.lower()
    assert not re.search(r"0x[0-9a-f]|Traceback|Exception", text, re.IGNORECASE)


def test_missing_sensor_message_needs_a_missing_wrist() -> None:
    with pytest.raises(ValueError, match="missing"):
        missing_sensor_message([])
