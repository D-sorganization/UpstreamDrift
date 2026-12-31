"""Offline intake of pre-aligned, constant-rate, undistorted phone clips.

Run python -m scripts.motion_capture.phone_intake path/to/job.json.
See docs/motion_capture/phone_intake.md for the input and evidence contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.motion_capture import export_markers_to_c3d
from src.motion_capture.reconstruct import PinholeCamera
from src.motion_capture.reconstruct.geometry import triangulate
from src.motion_capture.rig.ingest import RegisteredFrameEstimator
from src.shared.python.analysis.swing_events import detect_swing_events
from src.shared.python.data_io.native_dll_guard import import_ezc3d
from src.shared.python.pose_estimation import CameraCalibration
from src.shared.python.pose_estimation.rtmpose_onnx_estimator import COCO17_KEYPOINTS

Job = dict[str, Any]
WRISTS = ("left_wrist", "right_wrist")


def _recording_path(view: Job, root: Path) -> Path:
    path = (root / view["video"]).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root.resolve()):
        raise ValueError("expected a local recording within the job folder")
    return path


def _sha256(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _read(view: Job, path: Path, fps: float) -> tuple[list[Job], tuple[int, int]]:
    import cv2

    source = cv2.VideoCapture(str(path))
    detector = None
    rows: list[Job] = []
    try:
        if not source.isOpened() or not np.isclose(
            source.get(cv2.CAP_PROP_FPS), fps, rtol=1e-4
        ):
            raise ValueError("recording clock differs from declared fps")
        size = (
            int(source.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(source.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        supplied = view.get("tracks")
        if "tracks" not in view:
            detector = RegisteredFrameEstimator("rtmpose_onnx")
        while True:
            ok, frame = source.read()
            if not ok:
                break
            if frame.shape[:2] != size[::-1]:
                raise ValueError("decoded size changed")
            if detector is None:
                if not isinstance(supplied, list) or len(rows) >= len(supplied):
                    raise ValueError("missing track frame")
                rows.append(supplied[len(rows)])
            else:
                pose = detector.estimate(frame, round(len(rows) * 1000 / fps))
                row = {}
                if pose is not None:
                    for i, name in enumerate(detector.layout.keypoint_names):
                        if pose.confidence[i] > 0:
                            row[name] = [
                                *pose.keypoints_norm[i] * size,
                                pose.confidence[i],
                            ]
                rows.append(row)
        if (
            len(rows) < 3
            or len(rows) != int(source.get(cv2.CAP_PROP_FRAME_COUNT))
            or (supplied is not None and len(rows) != len(supplied))
        ):
            raise ValueError("incomplete recording or track length mismatch")
        return rows, size
    finally:
        source.release()
        if detector is not None:
            detector.close()


def _stereo(
    views: list[Job], sizes: list[tuple[int, int]], tracks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cams = []
    for view, size in zip(views, sizes, strict=True):
        cam = PinholeCamera.from_calibration(
            CameraCalibration.from_dict(view["camera"])
        )
        if cam.image_size_px != size or (
            cam.distortion is not None and np.any(cam.distortion)
        ):
            raise ValueError("need matching undistorted calibration")
        cams.append(cam)
    if cams[0].camera_id == cams[1].camera_id:
        raise ValueError("distinct camera IDs required")
    xyz = np.empty(tracks.shape[1:])
    errors = np.empty(xyz.shape[:2])
    for t, j in np.ndindex(errors.shape):
        pair = tracks[:, t, j]
        point = triangulate(cams, pair[:, :2], pair[:, 2])
        if (
            not point.ok
            or max(point.residuals_px.values()) > 8
            or any(c.camera_from_world(point.point_m)[0, 2] <= 0 for c in cams)
        ):
            raise ValueError(f"unreliable geometry at frame {t}, joint {j}")
        xyz[t, j] = point.point_m
        errors[t, j] = max(point.residuals_px.values())
    return xyz, errors


def _export(folder: Path, job: Job, quality: Job, points: np.ndarray) -> None:
    tmp = folder / "pending.c3d"
    export_markers_to_c3d(
        points, quality["labels"], float(job["fps"]), tmp, up_axis="y"
    )
    doc = import_ezc3d().c3d(str(tmp))
    doc.add_parameter("PROCESSING", "HEIGHT", [float(job["height_m"])])
    doc.add_parameter("PROCESSING", "BODYMASS", [float(job["mass_kg"])])
    doc.add_parameter("VIDEO", "SOURCE", ["estimated stereo keypoints"])
    doc.add_parameter("VIDEO", "FORCES", ["unavailable"])
    for label, index in quality["events"].items():
        doc.add_event([0.0, index / job["fps"]], label=label)
    doc.write(str(tmp))
    tmp.rename(folder / "capture.c3d")


def run(job: Job, root: Path) -> Job:
    """Write raw pixel observations and quality, emitting C3D only for stereo."""
    if job.get("consent") is not True:
        raise ValueError("consent required")
    views = job["views"]
    if len(views) not in (1, 2) or (
        len(views) == 2 and job.get("synchronized") is not True
    ):
        raise ValueError("need one clip or a synchronized pair")
    if not isinstance(job["club"], str) or not job["club"].strip():
        raise ValueError("club required")
    for key in ("height_m", "mass_kg", "fps"):
        if (
            type(job[key]) not in (float, int)
            or not np.isfinite(job[key])
            or job[key] <= 0
        ):
            raise ValueError(f"invalid {key}")
    paths = [_recording_path(view, root) for view in views]
    if len(paths) == 2:
        first, second = paths
        if first.samefile(second) or (
            first.stat().st_size == second.stat().st_size
            and _sha256(first) == _sha256(second)
        ):
            raise ValueError("distinct recordings required")
    fps = job["fps"]
    folder = root / "result"
    folder.mkdir()
    rows, sizes = zip(
        *[_read(view, path, fps) for view, path in zip(views, paths, strict=True)],
        strict=True,
    )
    (folder / "pixels.json").write_text(
        json.dumps(rows, allow_nan=False), encoding="utf8"
    )
    labels = job.get("labels", list(COCO17_KEYPOINTS[5:]))
    if not set(WRISTS) <= set(labels) <= set(COCO17_KEYPOINTS) or len(
        set(labels)
    ) != len(labels):
        raise ValueError("unique COCO labels including both wrists required")
    tracks = np.array(
        [
            [[row.get(name, [0, 0, 0]) for name in labels] for row in track]
            for track in rows
        ],
        float,
    )
    if (
        tracks.shape != (len(views), len(rows[0]), len(labels), 3)
        or not np.isfinite(tracks).all()
    ):
        raise ValueError("invalid tracks")
    scores = tracks[..., 2]
    pixels = tracks[..., :2]
    if (
        scores.min() < 0.3
        or scores.max() > 1
        or (pixels < 0).any()
        or (pixels >= np.asarray(sizes)[:, None, None, :]).any()
    ):
        raise ValueError("missing, low-score or out-of-frame pose")
    quality: Job = {
        "labels": labels,
        "fps": fps,
        "club": job["club"],
        "height_m": job["height_m"],
        "mass_kg": job["mass_kg"],
        "detector": ["supplied" if "tracks" in v else "rtmpose_onnx" for v in views],
        "min_view_score": scores.min(axis=0).tolist(),
        "club_tracking": "unavailable",
        "forces": "unavailable",
        "impact": "unavailable",
        "events": {},
        "event_confidence": "unvalidated wrist speed heuristic",
        "scale": "pixels",
        "smoothing": "centered 1:2:1, endpoints unchanged",
    }
    points = pixels[0]
    if len(views) == 2:
        points, residuals = _stereo(views, list(sizes), tracks)
        quality.update(scale="metric calibration", residual_px=residuals.tolist())
    filtered = points.copy()
    filtered[1:-1] = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
    hands = filtered[:, [labels.index(name) for name in WRISTS]].mean(axis=1)
    speed = np.linalg.norm(np.gradient(hands, axis=0), axis=1) * fps
    events = detect_swing_events(speed, fps)
    if speed.max() > 1e-6 and events.address < events.top < events.peak < events.finish:
        quality["events"] = asdict(events)
    (folder / "quality.json").write_text(
        json.dumps(quality, allow_nan=False), encoding="utf8"
    )
    if len(views) == 2:
        _export(folder, job, quality, filtered)
    return quality


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    run(json.loads(args.job.read_text(encoding="utf8")), args.job.parent)
