"""Windowed image ingest for the pinned 2000 Tiger Woods swing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .historical_capture import CaptureWindow, ImageEstimator, export_capture

_METHOD = "dark-shaft-ray/1.0.0"
_POSE_3D = "A single uncalibrated view cannot triangulate pose or club."
_NOTE = (
    "Container presentation time only. The upload is described as slow "
    "motion; the playback-to-physical scale is not measured."
)
_ROLES = {"candidate_address_through_finish", "requested_presentation_window"}


@dataclass(frozen=True, kw_only=True)
class MarkerlessIngestRequest:
    subject_id: str
    video_id: str
    source_sha256: str
    window: CaptureWindow
    window_role: str
    timebase: str
    timebase_note: str
    track_club: bool
    qualification: str
    physical_time_verified: bool
    recording_year: int | None

    def __post_init__(self) -> None:
        _text(self.subject_id, "subject_id")
        _text(self.video_id, "video_id")
        if len(self.source_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.source_sha256
        ):
            raise ValueError("source_sha256 must be 64 lowercase hex characters")
        if not isinstance(self.window, CaptureWindow):
            raise TypeError("window must be CaptureWindow")
        if self.window_role not in _ROLES:
            raise ValueError("window_role is not a known ingest role")
        if self.timebase != "unverified":
            raise ValueError("timebase must stay unverified")
        if not self.timebase_note.strip():
            raise ValueError("timebase_note must describe the unverified clock")
        if self.track_club is not True:
            raise ValueError("this ingest requires club tracking")
        if self.qualification != "image_observations_only":
            raise ValueError("qualification must stay image_observations_only")
        if self.physical_time_verified:
            raise ValueError("physical time is not verified for this ingest")
        if self.recording_year is not None:
            raise ValueError("recording_year must stay unknown")


def tiger_2000_ingest_request() -> MarkerlessIngestRequest:
    """Return indices 1080–1500 as presentation time, not a physical clock."""
    return MarkerlessIngestRequest(
        subject_id="tiger-woods",
        video_id="9i7ok4rVkVM",
        source_sha256="6e2893fbcaa8daa45bb2d5e979eeff12e2f57f5c697962d95eb6c48c04219934",
        window=CaptureWindow(start_s=36.036, end_s=50.06),
        window_role="candidate_address_through_finish",
        timebase="unverified",
        timebase_note=_NOTE,
        track_club=True,
        qualification="image_observations_only",
        physical_time_verified=False,
        recording_year=None,
    )


def detect_dark_shaft(
    image: np.ndarray, hands_xy: tuple[float, float] | None
) -> dict[str, Any]:
    """Return one image-space shaft, or a miss with no clubhead."""
    if getattr(image, "ndim", 0) != 3 or image.shape[2] != 3:
        raise ValueError("club detection requires an HxWx3 image")
    if hands_xy is None:
        return _club(status="missing", reason="wrists_absent")
    if len(hands_xy) != 2 or not all(math.isfinite(value) for value in hands_xy):
        raise ValueError("hand coordinates must be a finite pair")
    height, width = image.shape[:2]
    origin = (hands_xy[0] * (width - 1), hands_xy[1] * (height - 1))
    if not (0 <= origin[0] < width and 0 <= origin[1] < height):
        return _club(status="missing", reason="hands_outside_frame")
    luma = 0.114 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.299 * image[:, :, 2]
    best = _best_ray(luma, origin)
    if best is None:
        return _club(status="missing", reason="no_shaft")
    return best


def clean_and_smooth_club_track(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop angular spikes. Rejected rows keep the raw point and no fill."""
    checked = [_validated(sample) for sample in samples]
    detected = [
        sample["angle_rad"] for sample in checked if sample["status"] == "detected"
    ]
    median = _circular_median(detected)
    cleaned: list[dict[str, Any]] = []
    for sample in checked:
        item = dict(sample, smoothed_butt=None, smoothed_clubhead=None)
        if sample["status"] != "detected":
            item["status"] = "missing"
        elif len(detected) >= 3 and _angle_delta(sample["angle_rad"], median) > 0.6:
            item["status"] = "rejected"
            item["reject_reason"] = "angular_spike"
        else:
            item["status"] = "inlier"
        cleaned.append(item)
    for index, item in enumerate(cleaned):
        if item["status"] != "inlier":
            continue
        window = [
            sample
            for sample in cleaned[max(0, index - 1) : index + 2]
            if sample["status"] == "inlier"
        ]
        angle = _circular_mean([sample["angle_rad"] for sample in window])
        length = sum(sample["length_norm"] for sample in window) / len(window)
        butt = {
            "x": sum(sample["butt"]["x"] for sample in window) / len(window),
            "y": sum(sample["butt"]["y"] for sample in window) / len(window),
        }
        item["smoothed_butt"] = butt
        item["smoothed_clubhead"] = {
            "x": butt["x"] + length * math.cos(angle),
            "y": butt["y"] + length * math.sin(angle),
        }
        if not math.isfinite(item["smoothed_clubhead"]["x"]):
            raise ValueError("inlier club track is missing a finite clubhead")
    return cleaned


def ingest_markerless_swing(
    source: Path,
    destination: Path,
    request: MarkerlessIngestRequest,
    estimator: ImageEstimator,
    detector_identity: dict[str, Any],
) -> dict[str, Any]:
    """Ingest a pinned window. Physical time stays unverified and 3-D stays unavailable."""
    if not isinstance(request, MarkerlessIngestRequest):
        raise TypeError("request must be MarkerlessIngestRequest")
    if not isinstance(detector_identity, dict):
        raise TypeError("detector_identity must be a dict")
    if not source.is_file():
        raise FileNotFoundError(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != request.source_sha256:
        raise ValueError("Source SHA-256 does not match the ingest pin")
    receipt = export_capture(
        source,
        destination,
        request.window,
        subject_id=request.subject_id,
        estimator=estimator,
        detector_identity=detector_identity,
    )
    text = (destination / "observations.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    tracked = clean_and_smooth_club_track(
        [_detect_row(destination, row) for row in rows]
    )
    pose_3d = {"status": "unavailable", "reason": _POSE_3D}
    for row, club in zip(rows, tracked, strict=True):
        row["observation"]["club"] = club
        row["observation"]["pose_3d"] = pose_3d
    payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode()
    (destination / "observations.jsonl").write_bytes(payload)
    counts = [club["status"] for club in tracked]
    receipt.update(
        video_id=request.video_id,
        window_role=request.window_role,
        timebase=request.timebase,
        timebase_note=request.timebase_note,
        phase_annotations="unavailable",
        phase_reason="Independent phase boundaries are not annotated.",
        pose_3d=pose_3d,
        club={
            "method": _METHOD,
            "coordinate_system": "normalized_image_xy",
            "inlier_count": counts.count("inlier"),
            "rejected_count": counts.count("rejected"),
            "missing_count": counts.count("missing"),
        },
        observations_sha256=hashlib.sha256(payload).hexdigest(),
    )
    total = sum(
        receipt["club"][key]
        for key in ("inlier_count", "rejected_count", "missing_count")
    )
    if receipt["physical_time_verified"] or total != len(rows):
        raise ValueError("ingest receipt failed its honesty postcondition")
    (destination / "receipt.json").write_bytes(
        (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
    )
    return receipt


def _detect_row(destination: Path, row: dict[str, Any]) -> dict[str, Any]:
    import cv2

    image = cv2.imread(str(destination / row["image"]))
    if image is None:
        raise OSError(f"Could not read {row['image']}")
    marks = row["observation"]["landmarks"]
    found = [marks[name] for name in ("left_wrist", "right_wrist") if name in marks]
    if not found:
        return detect_dark_shaft(image, None)
    hands = (
        sum(float(point["x"]) for point in found) / len(found),
        sum(float(point["y"]) for point in found) / len(found),
    )
    return detect_dark_shaft(image, hands)


def _best_ray(luma: np.ndarray, origin: tuple[float, float]) -> dict[str, Any] | None:
    height, width = int(luma.shape[0]), int(luma.shape[1])
    background = float(np.median(luma))
    best: tuple[float, dict[str, Any]] | None = None
    for step in range(36):
        cosine, sine = math.cos(step * math.pi / 18), math.sin(step * math.pi / 18)
        points: list[tuple[int, int, float]] = []
        for distance in range(4, max(width, height)):
            x = int(round(origin[0] + distance * cosine))
            y = int(round(origin[1] + distance * sine))
            if not (0 <= x < width and 0 <= y < height):
                break
            points.append((x, y, float(luma[y, x])))
        if len(points) < 8:
            continue
        contrast = background - sum(point[2] for point in points) / len(points)
        midpoint = (background + sum(point[2] for point in points) / len(points)) / 2
        dark = [index for index, point in enumerate(points) if point[2] <= midpoint]
        if contrast < 25 or len(dark) < 8 or dark[-1] == len(points) - 1:
            continue
        butt, head = points[dark[0]], points[dark[-1]]
        record = _club(
            status="detected",
            butt={"x": butt[0] / (width - 1), "y": butt[1] / (height - 1)},
            clubhead={"x": head[0] / (width - 1), "y": head[1] / (height - 1)},
            contrast=contrast,
        )
        dx = record["clubhead"]["x"] - record["butt"]["x"]
        dy = record["clubhead"]["y"] - record["butt"]["y"]
        record["angle_rad"] = math.atan2(dy, dx)
        record["length_norm"] = math.hypot(dx, dy)
        if best is None or contrast > best[0]:
            best = (contrast, record)
    return None if best is None else best[1]


def _finite(value: Any) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("detected club sample must have finite geometry")
    return float(value)


def _validated(sample: dict[str, Any]) -> dict[str, Any]:
    status = sample.get("status")
    if status == "missing":
        return _club(status="missing", reason=sample.get("reason"))
    if status != "detected":
        raise ValueError("club sample status must be detected or missing")
    butt, head = sample.get("butt"), sample.get("clubhead")
    if not isinstance(butt, dict) or not isinstance(head, dict):
        raise ValueError("detected club sample must have finite geometry")
    angle, length = _finite(sample.get("angle_rad")), _finite(sample.get("length_norm"))
    if length < 0:
        raise ValueError("club length must be non-negative")
    return _club(
        status="detected",
        butt={"x": _finite(butt.get("x")), "y": _finite(butt.get("y"))},
        clubhead={"x": _finite(head.get("x")), "y": _finite(head.get("y"))},
        angle_rad=angle,
        length_norm=length,
        contrast=sample.get("contrast"),
    )


def _club(**fields: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "status": "missing",
        "butt": None,
        "clubhead": None,
        "angle_rad": None,
        "length_norm": None,
        "contrast": None,
        "reason": None,
    }
    record.update(fields)
    return record


def _text(value: str, name: str) -> None:
    if not value or value.strip() != value:
        raise ValueError(f"{name} must be non-empty and trimmed")


def _circular_mean(angles: list[float]) -> float:
    return math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))


def _circular_median(angles: list[float]) -> float:
    if not angles:
        return 0.0
    center = _circular_mean(angles)

    def offset(angle: float) -> float:
        return (angle - center + math.pi) % (2 * math.pi) - math.pi

    return sorted(angles, key=offset)[len(angles) // 2]


def _angle_delta(angle: float, origin: float) -> float:
    return abs((angle - origin + math.pi) % (2 * math.pi) - math.pi)
