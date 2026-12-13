"""Multi-view capture readiness contract for the WP-3 path (#16390)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.motion_capture.reconstruct.multiview_capture import (
    DERIVED,
    GLOBAL_SHUTTER,
    MAX_CAMERAS,
    MAX_FPS,
    MIN_CAMERAS,
    MIN_FPS,
    OBSERVED,
    ROLLING_SHUTTER,
    CameraStream,
    MultiViewCapture,
    validate_multiview_capture,
)

pytestmark = pytest.mark.unit

FPS = 200.0


def _stream(
    camera_id: str = "cam0",
    *,
    fps: float = FPS,
    frames: int = 60,
    start: float = 0.0,
    shutter: str = GLOBAL_SHUTTER,
) -> CameraStream:
    times = start + np.arange(frames) / fps
    return CameraStream(camera_id, fps, shutter, times)


def _rig(count: int = MIN_CAMERAS, **kwargs: object) -> tuple[CameraStream, ...]:
    return tuple(_stream(f"cam{i}", **kwargs) for i in range(count))


def test_a_synchronized_global_shutter_rig_is_observed() -> None:
    streams = (*_rig(MIN_CAMERAS - 1), _stream("cam_short", frames=30))
    capture = validate_multiview_capture(streams)
    assert isinstance(capture, MultiViewCapture)
    assert capture.authority == OBSERVED
    assert capture.derived_joints_authority == DERIVED
    assert capture.fps == pytest.approx(FPS)
    assert capture.frames == 30  # the shortest stream limits the take
    assert capture.max_sync_error_s <= 0.5 / FPS


@pytest.mark.parametrize("count", [MIN_CAMERAS, 6, MAX_CAMERAS])
def test_four_to_eight_cameras_are_accepted(count: int) -> None:
    assert len(validate_multiview_capture(_rig(count)).streams) == count


@pytest.mark.parametrize("count", [MIN_CAMERAS - 1, MAX_CAMERAS + 1])
def test_a_rig_outside_four_to_eight_cameras_is_refused(count: int) -> None:
    with pytest.raises(Exception, match="camera streams"):
        validate_multiview_capture(_rig(count))


def test_a_rolling_shutter_is_refused() -> None:
    streams = (*_rig(MIN_CAMERAS - 1), _stream("cam_rolling", shutter=ROLLING_SHUTTER))
    with pytest.raises(Exception, match="global shutter"):
        validate_multiview_capture(streams)


@pytest.mark.parametrize("fps", [MIN_FPS - 1.0, MAX_FPS + 1.0, 120.0, 240.0])
def test_a_rate_outside_the_band_is_refused(fps: float) -> None:
    with pytest.raises(Exception, match="fps"):
        validate_multiview_capture(_rig(fps=fps))


@pytest.mark.parametrize(
    "bad, match",
    [
        (_stream("cam_fast", fps=FPS + 2.0), "agree on rate"),
        (_stream("cam_late", start=0.6 / FPS), "synchron"),
        (_stream("cam0"), "unique"),
    ],
)
def test_a_malformed_rig_is_refused(bad: CameraStream, match: str) -> None:
    with pytest.raises(Exception, match=match):
        validate_multiview_capture((*_rig(MIN_CAMERAS - 1), bad))


@pytest.mark.parametrize(
    "times, match",
    [
        ([0.0, 0.0, 0.1], "increasing"),
        ([0.0, np.nan, 0.1], "finite"),
    ],
)
def test_a_stream_needs_a_finite_increasing_series(
    times: list[float], match: str
) -> None:
    with pytest.raises(Exception, match=match):
        CameraStream("cam0", FPS, GLOBAL_SHUTTER, times)


def test_a_declared_rate_must_match_the_measured_period() -> None:
    times = np.arange(60) / 100.0  # 100 fps series declared as 200 fps
    stream = CameraStream("cam0", FPS, GLOBAL_SHUTTER, times)
    with pytest.raises(Exception, match="measured"):
        validate_multiview_capture((*_rig(MIN_CAMERAS - 1), stream))


def test_a_capture_is_observed_and_never_rebadged() -> None:
    capture = validate_multiview_capture(_rig())
    with pytest.raises(Exception, match="observed"):
        replace(capture, authority=DERIVED)
    with pytest.raises(Exception, match="authority"):
        replace(capture, authority="authoritative")


def test_tolerances_must_be_positive() -> None:
    with pytest.raises(Exception, match="fps_tolerance"):
        validate_multiview_capture(_rig(), fps_tolerance=0.0)
    with pytest.raises(Exception, match="sync_tolerance_frames"):
        validate_multiview_capture(_rig(), sync_tolerance_frames=0.0)
    with pytest.raises(Exception, match="rate_tolerance"):
        validate_multiview_capture(_rig(), rate_tolerance=1.0)
