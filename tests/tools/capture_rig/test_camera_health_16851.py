"""Camera health counters, skew, HUD cadence and verdict (#16851, capture_rig P1)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from src.tools.capture_rig.camera_health import (
    SETTINGS_PATH,
    UNAVAILABLE,
    CameraCounters,
    CameraReading,
    HealthSettings,
    HudThrottle,
    Verdict,
    camera_verdict,
    format_fps,
    format_percent,
    format_skew_ms,
    load_health_settings,
    paired_skew_ms,
    read_health,
    timestamp_skew_ms,
    verdict_for,
)

pytestmark = pytest.mark.unit

SETTINGS = load_health_settings()
REQUESTED_FPS = 60.0


def _feed(
    counters: CameraCounters, fps: float, seconds: float, start: float = 0.0
) -> float:
    count = int(fps * seconds)
    for i in range(count):
        counters.record_frame(start + i / fps)
    return start + count / fps


def test_settings_load_from_the_config_file() -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    assert raw["fps_window_s"]["value"] == SETTINGS.fps_window_s
    assert SETTINGS.hud_min_hz <= SETTINGS.hud_repaint_hz <= SETTINGS.hud_max_hz
    assert all(entry["basis"] for entry in raw.values())


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("hud_repaint_hz", 5.0),
        ("hud_repaint_hz", 1.0),
        ("fps_window_s", 0.0),
        ("fps_window_s", True),
        ("drop_warn_fraction", math.nan),
        ("skew_warn_ms", -1.0),
        ("fps_warn_below", "0.9"),
    ],
)
def test_settings_loader_rejects_bad_values(key: str, bad: Any, tmp_path: Path) -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    raw[key]["value"] = bad
    path = tmp_path / "s.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_health_settings(path)


def test_settings_loader_rejects_inverted_thresholds(tmp_path: Path) -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    raw["skew_fail_ms"]["value"] = raw["skew_warn_ms"]["value"] / 2
    path = tmp_path / "s.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="skew"):
        load_health_settings(path)


def test_settings_loader_rejects_non_path() -> None:
    with pytest.raises(TypeError, match="path"):
        load_health_settings(3)  # type: ignore[arg-type]


def test_settings_loader_rejects_an_empty_path() -> None:
    with pytest.raises(ValueError, match="path"):
        load_health_settings("")


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("hud_repaint_hz", 0.0),
        ("hud_repaint_hz", math.nan),
        ("hud_repaint_hz", SETTINGS.hud_max_hz + 1.0),
        ("hud_min_hz", True),
        ("fps_window_s", math.nan),
        ("fps_window_s", -1.0),
        ("max_frames_tracked", 1),
        ("max_frames_tracked", True),
        ("fps_warn_below", math.inf),
        ("drop_fail_fraction", -0.5),
        ("skew_fail_ms", SETTINGS.skew_warn_ms / 2),
    ],
)
def test_health_settings_reject_bad_direct_construction(field: str, bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        replace(SETTINGS, **{field: bad})


def test_health_settings_accept_valid_direct_construction() -> None:
    assert HealthSettings(**asdict(SETTINGS)) == SETTINGS


def test_fps_matches_the_feed_rate_over_the_window() -> None:
    counters = CameraCounters()
    now = _feed(counters, REQUESTED_FPS, 3.0)
    snap = counters.snapshot(now, SETTINGS)
    assert snap.fps == pytest.approx(REQUESTED_FPS, rel=0.05)
    assert snap.drop_fraction == 0.0


def test_fps_is_unavailable_before_two_frames() -> None:
    counters = CameraCounters()
    assert counters.snapshot(0.0, SETTINGS).fps is None
    counters.record_frame(0.0)
    assert counters.snapshot(0.1, SETTINGS).fps is None


def test_a_stalled_camera_reads_zero_not_its_old_rate() -> None:
    counters = CameraCounters()
    now = _feed(counters, REQUESTED_FPS, 1.0)
    snap = counters.snapshot(now + 10 * SETTINGS.fps_window_s, SETTINGS)
    assert snap.fps == 0.0


def test_drop_fraction_counts_drops_over_total() -> None:
    counters = CameraCounters()
    for i in range(90):
        counters.record_frame(i / REQUESTED_FPS)
    for _ in range(10):
        counters.record_drop()
    assert counters.snapshot(1.5, SETTINGS).drop_fraction == pytest.approx(0.1)


def test_drop_fraction_is_unavailable_with_no_traffic() -> None:
    assert CameraCounters().snapshot(0.0, SETTINGS).drop_fraction is None


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, -1.0, "1"])
def test_record_frame_rejects_bad_timestamps(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        CameraCounters().record_frame(bad)


def test_record_frame_rejects_time_going_backwards() -> None:
    counters = CameraCounters()
    counters.record_frame(1.0)
    with pytest.raises(ValueError, match="backwards"):
        counters.record_frame(0.5)


def test_skew_is_the_spread_of_the_newest_frames_in_ms() -> None:
    assert timestamp_skew_ms({"a": 1.000, "b": 1.004, "c": 1.002}) == pytest.approx(4.0)


@pytest.mark.parametrize(
    "latest", [{}, {"a": 1.0}, {"a": None, "b": 2.0}, {"a": None, "b": None}]
)
def test_skew_is_unavailable_below_two_readings(
    latest: dict[str, float | None],
) -> None:
    assert timestamp_skew_ms(latest) is None


@pytest.mark.parametrize("bad", [True, math.nan, "1"])
def test_skew_rejects_bad_timestamps(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        timestamp_skew_ms({"a": 1.0, "b": bad})


def test_unknown_readings_display_as_unavailable() -> None:
    assert format_fps(None) == UNAVAILABLE == "Unavailable"
    assert format_percent(None) == UNAVAILABLE
    assert format_skew_ms(None) == UNAVAILABLE
    assert format_fps(59.94) == "59.9 fps"
    assert format_percent(0.025) == "2.5%"
    assert format_skew_ms(4.0) == "4.0 ms"


def _snap(fps: float | None, drop: float | None) -> Any:
    counters = CameraCounters()
    snap = counters.snapshot(0.0, SETTINGS)
    return type(snap)(fps=fps, drop_fraction=drop)


def test_verdict_ok_when_all_readings_are_healthy() -> None:
    snaps = {"a": _snap(REQUESTED_FPS, 0.0), "b": _snap(REQUESTED_FPS, 0.0)}
    assert verdict_for(snaps, 1.0, REQUESTED_FPS, SETTINGS) is Verdict.READY


def test_verdict_warns_then_fails_on_low_fps() -> None:
    warn_fps = REQUESTED_FPS * (SETTINGS.fps_warn_below - 0.01)
    fail_fps = REQUESTED_FPS * (SETTINGS.fps_fail_below - 0.01)
    assert (
        verdict_for({"a": _snap(warn_fps, 0.0)}, None, REQUESTED_FPS, SETTINGS)
        is Verdict.WARNING
    )
    assert (
        verdict_for({"a": _snap(fail_fps, 0.0)}, None, REQUESTED_FPS, SETTINGS)
        is Verdict.NOT_READY
    )


def test_verdict_warns_then_fails_on_drops_and_skew() -> None:
    ok = _snap(REQUESTED_FPS, 0.0)
    warn = _snap(REQUESTED_FPS, SETTINGS.drop_warn_fraction * 1.5)
    fail = _snap(REQUESTED_FPS, SETTINGS.drop_fail_fraction * 1.5)
    assert verdict_for({"a": warn}, None, REQUESTED_FPS, SETTINGS) is Verdict.WARNING
    assert verdict_for({"a": fail}, None, REQUESTED_FPS, SETTINGS) is Verdict.NOT_READY
    assert (
        verdict_for({"a": ok}, SETTINGS.skew_warn_ms * 1.5, REQUESTED_FPS, SETTINGS)
        is Verdict.WARNING
    )
    assert (
        verdict_for({"a": ok}, SETTINGS.skew_fail_ms * 1.5, REQUESTED_FPS, SETTINGS)
        is Verdict.NOT_READY
    )


def test_a_failing_reading_beats_an_unknown_one() -> None:
    snaps = {"a": _snap(None, None), "b": _snap(1.0, 0.0)}
    assert verdict_for(snaps, None, REQUESTED_FPS, SETTINGS) is Verdict.NOT_READY


def test_unknown_readings_give_an_unknown_verdict_never_ready() -> None:
    assert (
        verdict_for({"a": _snap(None, None)}, None, REQUESTED_FPS, SETTINGS)
        is Verdict.UNKNOWN
    )
    assert verdict_for({}, None, REQUESTED_FPS, SETTINGS) is Verdict.UNKNOWN
    assert (
        verdict_for({"a": _snap(REQUESTED_FPS, 0.0)}, None, REQUESTED_FPS, SETTINGS)
        is Verdict.UNKNOWN
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, True])
def test_verdict_rejects_a_bad_requested_rate(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        verdict_for({"a": _snap(1.0, 0.0)}, None, bad, SETTINGS)


@pytest.mark.parametrize(
    ("fps", "drop"),
    [
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-1.0, 0.0),
        (True, 0.0),
        ("60", 0.0),
        (REQUESTED_FPS, math.nan),
        (REQUESTED_FPS, -0.5),
        (REQUESTED_FPS, 1.5),
    ],
)
def test_verdict_rejects_bad_camera_readings(fps: Any, drop: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        verdict_for({"a": _snap(fps, drop)}, 0.0, REQUESTED_FPS, SETTINGS)


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, -1.0, "1"])
def test_verdict_rejects_a_bad_skew(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        verdict_for({"a": _snap(REQUESTED_FPS, 0.0)}, bad, REQUESTED_FPS, SETTINGS)


def test_throttle_repaints_at_the_configured_cadence() -> None:
    throttle = HudThrottle(SETTINGS)
    interval = 1.0 / SETTINGS.hud_repaint_hz
    assert throttle.should_repaint(0.0) is True
    assert throttle.should_repaint(interval * 0.5) is False
    assert throttle.should_repaint(interval * 0.99) is False
    assert throttle.should_repaint(interval) is True
    assert throttle.should_repaint(interval * 1.5) is False


def test_throttle_caps_a_fast_caller_at_the_max_rate() -> None:
    throttle = HudThrottle(SETTINGS)
    repaints = sum(throttle.should_repaint(i * 0.001) for i in range(10_000))
    assert repaints <= SETTINGS.hud_max_hz * 10.0 + 1


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, "1"])
def test_throttle_rejects_bad_clock_values(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        HudThrottle(SETTINGS).should_repaint(bad)


# -- HUD reading: paired skew, bulk drops, per-camera verdicts (#16851 wiring) --


def test_bulk_drops_count_and_refuse_nonsense() -> None:
    counters = CameraCounters(SETTINGS)
    counters.record_frame(0.0)
    counters.record_drop(3)
    assert counters.snapshot(1.0, SETTINGS).drop_fraction == pytest.approx(0.75)
    with pytest.raises(ValueError, match="at least 1"):
        counters.record_drop(0)
    with pytest.raises(TypeError):
        counters.record_drop(True)


def test_recent_timestamps_are_oldest_first_after_the_ring_wraps() -> None:
    small = replace(SETTINGS, max_frames_tracked=4)
    counters = CameraCounters(small)
    for i in range(6):
        counters.record_frame(float(i))
    assert counters.recent_timestamps() == (2.0, 3.0, 4.0, 5.0)


def test_paired_skew_ignores_the_sampling_instant() -> None:
    """Two 60 fps cameras 2 ms out of phase read 2 ms whenever they are sampled."""
    cam_a = [i / 60 for i in range(30)]
    cam_b = [0.002 + i / 60 for i in range(30)]
    late = paired_skew_ms({"a": cam_a, "b": cam_b})
    early = paired_skew_ms({"a": cam_a, "b": cam_b[:-1]})  # b's frame not in yet
    assert late == pytest.approx(2.0)
    assert early == pytest.approx(2.0)
    assert timestamp_skew_ms({"a": cam_a[-1], "b": cam_b[-2]}) == pytest.approx(
        1000 / 60 - 2.0
    )


def test_paired_skew_is_unknown_below_two_cameras() -> None:
    assert paired_skew_ms({}) is None
    assert paired_skew_ms({"a": [0.0, 0.1], "b": []}) is None


def test_camera_verdict_matches_the_rate_it_was_asked_for() -> None:
    counters = CameraCounters(SETTINGS)
    now = _feed(counters, 60.0, 3.0)
    snap = counters.snapshot(now, SETTINGS)
    assert camera_verdict(snap, 60.0, SETTINGS) is Verdict.READY
    assert camera_verdict(snap, 120.0, SETTINGS) is Verdict.NOT_READY
    with pytest.raises(ValueError):
        camera_verdict(snap, 0.0, SETTINGS)


def test_read_health_reports_each_camera_against_its_own_rate() -> None:
    fast, slow = CameraCounters(SETTINGS), CameraCounters(SETTINGS)
    now = _feed(fast, 120.0, 3.0)
    _feed(slow, 60.0, 3.0)
    reading = read_health(
        {"cam_a": fast, "cam_b": slow}, {"cam_a": 120.0, "cam_b": 60.0}, now, SETTINGS
    )
    assert reading.cameras["cam_a"].fps == pytest.approx(120.0, rel=0.02)
    assert reading.cameras["cam_b"].requested_fps == 60.0
    assert reading.cameras["cam_b"].verdict is Verdict.READY
    assert reading.skew_ms is not None
    assert reading.verdict is Verdict.READY


def test_read_health_names_the_slow_camera_not_ready() -> None:
    good, bad = CameraCounters(SETTINGS), CameraCounters(SETTINGS)
    now = _feed(good, 60.0, 3.0)
    _feed(bad, 30.0, 3.0)
    reading = read_health(
        {"cam_a": good, "cam_b": bad}, {"cam_a": 60.0, "cam_b": 60.0}, now, SETTINGS
    )
    assert reading.cameras["cam_a"].verdict is Verdict.READY
    assert reading.cameras["cam_b"].verdict is Verdict.NOT_READY
    assert reading.verdict is Verdict.NOT_READY


def test_a_released_camera_reads_not_ready_never_unknown() -> None:
    live = CameraCounters(SETTINGS)
    now = _feed(live, 60.0, 3.0)
    reading = read_health(
        {"cam_a": live, "cam_b": None}, {"cam_a": 60.0, "cam_b": 60.0}, now, SETTINGS
    )
    assert reading.cameras["cam_b"] == CameraReading(
        None, None, 60.0, Verdict.NOT_READY
    )
    assert reading.verdict is Verdict.NOT_READY


def test_one_camera_alone_is_not_held_back_by_an_unknowable_skew() -> None:
    only = CameraCounters(SETTINGS)
    now = _feed(only, 60.0, 3.0)
    reading = read_health({"cam_a": only}, {"cam_a": 60.0}, now, SETTINGS)
    assert reading.skew_ms is None
    assert reading.verdict is Verdict.READY


def test_read_health_is_unknown_before_any_frame_and_with_no_camera() -> None:
    idle = CameraCounters(SETTINGS)
    waiting = read_health({"cam_a": idle}, {"cam_a": 60.0}, 1.0, SETTINGS)
    assert waiting.cameras["cam_a"].fps is None
    assert waiting.verdict is Verdict.UNKNOWN
    assert read_health({}, {}, 1.0, SETTINGS).verdict is Verdict.UNKNOWN


def test_read_health_refuses_a_camera_with_no_requested_rate() -> None:
    with pytest.raises(ValueError, match="no requested frame rate"):
        read_health({"cam_a": CameraCounters(SETTINGS)}, {}, 1.0, SETTINGS)
