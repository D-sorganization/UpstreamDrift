"""Synthetic frames for the Tiger 2000 markerless ingest contract."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.pose_estimation.interface import PoseEstimationResult
from src.shared.python.shadow_tracker.historical_capture import CaptureWindow
from src.shared.python.shadow_tracker.tiger_markerless_ingest import (
    detect_dark_shaft,
    ingest_markerless_swing,
    tiger_2000_ingest_request,
)

pytestmark = pytest.mark.unit

_PIN = "6e2893fbcaa8daa45bb2d5e979eeff12e2f57f5c697962d95eb6c48c04219934"
_HANDS = (18 / 63, 32 / 63)


def test_tiger_2000_request_pins_window_and_unverified_timebase() -> None:
    request = tiger_2000_ingest_request()
    assert (request.video_id, request.subject_id, request.source_sha256) == (
        "9i7ok4rVkVM",
        "tiger-woods",
        _PIN,
    )
    assert request.window == CaptureWindow(start_s=36.036, end_s=50.06)
    assert request.window_role == "candidate_address_through_finish"
    assert request.timebase == "unverified"
    assert request.physical_time_verified is False
    assert request.qualification == "image_observations_only"
    assert request.recording_year is None and request.track_club is True
    note = request.timebase_note.lower()
    assert "slow motion" in note and "not measured" in note


def test_request_rejects_verified_physical_time() -> None:
    with pytest.raises(ValueError, match="physical time"):
        replace(tiger_2000_ingest_request(), physical_time_verified=True)


def test_dark_shaft_is_an_image_observation_or_missing() -> None:
    image = _shaft_image(0.0)
    found = detect_dark_shaft(image, _HANDS)
    assert found["status"] == "detected"
    assert found["clubhead"]["x"] > found["butt"]["x"]
    assert abs(found["angle_rad"]) < 0.25
    missing = detect_dark_shaft(np.full_like(image, 220), _HANDS)
    assert missing["status"] == "missing" and missing["clubhead"] is None
    absent = detect_dark_shaft(image, None)
    assert absent["reason"] == "wrists_absent"
    with pytest.raises(ValueError):
        detect_dark_shaft(image, (float("nan"), 0.2))


def test_ingest_refuses_unpinned_source(tmp_path: Path) -> None:
    source = tmp_path / "other.bin"
    source.write_bytes(b"not-the-pinned-swing")
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        ingest_markerless_swing(
            source,
            destination,
            tiger_2000_ingest_request(),
            _Wrists(),
            {"name": "synthetic-test-only"},
        )
    assert not destination.exists()


def test_ingest_windows_pose_and_club(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    pytest.importorskip("cv2")
    source = tmp_path / "fixture.mp4"
    _write_swing(av, source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    request = replace(
        tiger_2000_ingest_request(),
        source_sha256=digest,
        subject_id="synthetic-player",
        video_id="synthetic-fixture",
        window=CaptureWindow(start_s=0, end_s=5),
        window_role="requested_presentation_window",
    )
    destination = tmp_path / "capture"
    receipt = ingest_markerless_swing(
        source, destination, request, _Wrists(), {"name": "synthetic-test-only"}
    )
    observations = (destination / "observations.jsonl").read_bytes()
    rows = [json.loads(line) for line in observations.decode().splitlines()]
    assert receipt["schema_version"] == "historical-capture/1.0.0"
    assert receipt["qualification"] == "image_observations_only"
    assert receipt["physical_time_verified"] is False
    assert receipt["recording_year"] is None and receipt["timebase"] == "unverified"
    assert "slow motion" in receipt["timebase_note"].lower()
    assert receipt["phase_annotations"] == "unavailable"
    assert receipt["pose_3d"]["status"] == "unavailable"
    assert receipt["club"]["method"] == "dark-shaft-ray/1.0.0"
    assert receipt["source"]["content_sha256"] == digest
    assert receipt["observations_sha256"] == hashlib.sha256(observations).hexdigest()
    assert receipt["frame_count"] == len(rows) >= 5
    assert (
        receipt["club"]["rejected_count"] >= 1 and receipt["club"]["inlier_count"] >= 3
    )
    names = ("inlier_count", "rejected_count", "missing_count")
    assert sum(receipt["club"][name] for name in names) == len(rows)
    clubs = [row["observation"]["club"] for row in rows]
    rejected = next(club for club in clubs if club["status"] == "rejected")
    kept = next(club for club in clubs if club["status"] == "inlier")
    delta_x = kept["smoothed_clubhead"]["x"] - kept["smoothed_butt"]["x"]
    delta_y = kept["smoothed_clubhead"]["y"] - kept["smoothed_butt"]["y"]
    assert rejected["smoothed_clubhead"] is None
    assert rejected["clubhead"] != {"x": 0.0, "y": 0.0}
    assert abs(math.atan2(delta_y, delta_x)) < 0.35
    assert all(row["frame"]["physical_time_s"] is None for row in rows)
    assert all("left_wrist" in row["observation"]["landmarks"] for row in rows)


def _shaft_image(angle: float) -> np.ndarray:
    image = np.full((64, 64, 3), 220, np.uint8)
    for step in range(30):
        x = int(round(18 + step * math.cos(angle)))
        y = int(round(32 + step * math.sin(angle)))
        image[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = 0
    return image


class _Wrists:
    def estimate_from_image(
        self, image: np.ndarray, timestamp_ms: int
    ) -> PoseEstimationResult:
        point = np.array([_HANDS[0], _HANDS[1], 0.0])
        return PoseEstimationResult(
            {},
            0.9,
            float(timestamp_ms),
            {"left_wrist": point, "right_wrist": point.copy()},
            {"left_wrist": 0.9, "right_wrist": 0.9},
        )


def _write_swing(av: object, path: Path) -> None:
    with av.open(str(path), "w") as container:  # type: ignore[attr-defined]
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for index in range(7):
            frame = av.VideoFrame.from_ndarray(  # type: ignore[attr-defined]
                _shaft_image(1.5 if index == 3 else 0.0), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
