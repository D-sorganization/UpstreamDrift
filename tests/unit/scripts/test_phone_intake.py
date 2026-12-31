"""Synthetic phone intake through real video decoding and C3D serialization."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.motion_capture.phone_intake import run
from src.motion_capture.reconstruct.cameras import PinholeCamera, look_at
from src.shared.python.data_io.native_dll_guard import import_ezc3d

pytestmark = pytest.mark.unit


def job(root: Path) -> dict:
    cv2 = pytest.importorskip("cv2")
    views = []
    for name, position in (("face", [0, 1, 4]), ("line", [-4, 1, 0])):
        center = np.array(position)
        camera = PinholeCamera(
            name,
            np.array([[300, 0, 160], [0, 300, 120], [0, 0, 1]]),
            look_at(center, np.array([0, 1, 0])),
            center,
            (320, 240),
        )
        video = root / (name + ".avi")
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240)
        )
        assert writer.isOpened()
        rows = []
        for x in (
            [0.0] * 8 + [0.05, 0.1, 0.15, 0.15, 0.15, 0.1, -0.2, -0.4] + [-0.4] * 7
        ):
            pixels, _ = camera.project(np.array([[x, 1, 0.2], [x + 0.1, 1, 0.2]]))
            rows.append(
                {
                    side + "_wrist": [*xy, 0.9]
                    for side, xy in zip(("left", "right"), pixels, strict=True)
                }
            )
            shade = 0 if name == "face" else 128
            writer.write(np.full((240, 320, 3), shade, np.uint8))
        writer.release()
        views.append(
            {
                "video": video.name,
                "tracks": rows,
                "camera": camera.to_calibration().to_dict(),
            }
        )
    return {
        "labels": ["left_wrist", "right_wrist"],
        "consent": True,
        "height_m": 1.8,
        "mass_kg": 75,
        "club": "iron",
        "fps": 30,
        "synchronized": True,
        "views": views,
    }


def test_stereo(tmp_path: Path) -> None:
    pytest.importorskip("ezc3d")
    result = run(job(tmp_path), tmp_path)
    doc = import_ezc3d().c3d(str(tmp_path / "result/capture.c3d"))
    np.testing.assert_allclose(doc["data"]["points"][:3, 0, 0], [0, -0.2, 1], atol=1e-6)
    assert doc["parameters"]["PROCESSING"]["BODYMASS"]["value"][0] == 75
    assert result["events"]["peak"] in (14, 15)
    assert result["club_tracking"] == "unavailable"
    assert max(np.ravel(result["residual_px"])) < 1e-6
    assert json.loads((tmp_path / "result/quality.json").read_text())["labels"] == [
        "left_wrist",
        "right_wrist",
    ]


def test_mono(tmp_path: Path) -> None:
    spec = job(tmp_path)
    spec["views"].pop()
    del spec["views"][0]["camera"]
    assert run(spec, tmp_path)["events"]
    assert not (tmp_path / "result/capture.c3d").exists()


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("consent", "consent required"),
        ("synchronized", "need one clip or a synchronized pair"),
        ("confidence", "missing, low-score or out-of-frame pose"),
        ("geometry", "unreliable geometry"),
        ("clock", "recording clock differs from declared fps"),
    ],
)
def test_reject(tmp_path: Path, reason: str, message: str) -> None:
    spec = job(tmp_path)
    if reason == "confidence":
        spec["views"][1]["tracks"][2]["left_wrist"][2] = 0
    elif reason == "geometry":
        spec["views"][1]["tracks"][2]["left_wrist"][1] += 70
    elif reason == "clock":
        spec["fps"] = 60
    else:
        spec[reason] = False
    with pytest.raises(ValueError, match=message):
        run(spec, tmp_path)
    assert not (tmp_path / "result/capture.c3d").exists()


def test_detector_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from src.motion_capture.rig.ingest import FramePose
    from scripts.motion_capture import phone_intake

    spec = job(tmp_path)
    spec["views"].pop()
    rows = spec["views"][0].pop("tracks")
    detector = Mock()
    detector.layout.keypoint_names = spec["labels"]
    detector.estimate.side_effect = [
        FramePose(np.array(list(row.values()))[:, :2] / [320, 240], np.ones(2))
        for row in rows
    ]
    monkeypatch.setattr(phone_intake, "RegisteredFrameEstimator", lambda name: detector)
    assert run(spec, tmp_path)["events"]["peak"] == 14
    detector.close.assert_called_once()
    assert detector.estimate.call_count == len(rows)


def test_duplicate_clip(tmp_path: Path) -> None:
    spec = job(tmp_path)
    spec["views"][1]["video"] = spec["views"][0]["video"]
    with pytest.raises(ValueError, match="distinct recordings"):
        run(spec, tmp_path)


def test_copied_clip(tmp_path: Path) -> None:
    spec = job(tmp_path)
    shutil.copyfile(tmp_path / "face.avi", tmp_path / "line.avi")
    with pytest.raises(ValueError, match="distinct recordings required"):
        run(spec, tmp_path)
    assert not (tmp_path / "result").exists()
