"""Unit tests for the video API route."""

import asyncio
import io

import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from src.api.routes.video import (
    _looks_like_supported_video_bytes,
    _validate_video_upload,
    router,
)
from src.api.dependencies import get_task_manager, get_video_pipeline


class MockVideoPipeline:
    def __init__(self):
        pass

    async def run_pipeline(self, request, task_manager=None, task_id=None):
        pass


class MockTaskManager:
    def __init__(self):
        self.tasks = {"existing_video": {"status": "completed"}}

    def exists(self, task_id):
        return task_id in self.tasks

    def get(self, task_id):
        return self.tasks.get(task_id)

    def set(self, task_id, value):
        self.tasks[task_id] = value


@pytest.fixture
def mock_video_pipeline():
    return MockVideoPipeline()


@pytest.fixture
def mock_task_manager():
    return MockTaskManager()


@pytest.fixture
def app(mock_video_pipeline, mock_task_manager) -> FastAPI:
    test_app = FastAPI()
    from src.api.rate_limit import limiter

    test_app.state.limiter = limiter
    test_app.include_router(router)
    test_app.dependency_overrides[get_video_pipeline] = lambda: mock_video_pipeline
    test_app.dependency_overrides[get_task_manager] = lambda: mock_task_manager
    return test_app


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def _make_upload(
    filename: str | None,
    content: bytes,
    content_type: str = "video/mp4",
) -> UploadFile:
    """Build an ``UploadFile`` with the given metadata and payload."""
    headers = Headers({"content-type": content_type})
    return UploadFile(
        file=io.BytesIO(content),
        size=len(content),
        filename=filename,
        headers=headers,
    )


_MP4_FTYP_BYTES = b"\x00\x00\x00\x20ftypisommore-bytes"
_MKV_EBML_BYTES = b"\x1a\x45\xdf\xa3" + b"\x00" * 8


@pytest.fixture
def landmark_preview(client, monkeypatch):
    """Run the multipart endpoint with the exact estimator result class."""
    from types import SimpleNamespace

    import numpy as np

    from src.api.routes import video
    from src.shared.python.pose_estimation.interface import PoseEstimationResult

    def preview(estimator, points, scores=None):
        pose = PoseEstimationResult(
            timestamp=np.float32(0.125),
            confidence=np.float32(0.875),
            joint_angles={"elbow": np.float32(1.5), "wrist": np.nan},
            raw_keypoints={
                k: np.asarray(v, dtype=np.float32) for k, v in points.items()
            },
            raw_confidences=scores,
        )
        result = SimpleNamespace(
            total_frames=1,
            valid_frames=1,
            average_confidence=0.875,
            quality_metrics={},
            pose_results=[pose],
        )

        def factory(config):
            return SimpleNamespace(process_video=lambda path: result)

        monkeypatch.setattr(
            video, "_load_video_pipeline_classes", lambda: (factory, dict)
        )
        res = client.post(
            "/analyze/video",
            params={"estimator_type": estimator},
            files={"file": ("clip.mp4", _MP4_FTYP_BYTES, "video/mp4")},
        )
        assert res.status_code == 200
        return res.json()["pose_data"][0]

    return preview


@pytest.mark.unit
@pytest.mark.parametrize("name", ["mediapipe", "openpose_dnn", "rtmpose_onnx"])
def test_landmarks_preserve_normalized_measurements_and_unknown_scores(
    name, landmark_preview
):
    row = landmark_preview(
        name,
        {"elbow": [0.25, 0.5, -0.125], "wrist": [1.125, 0.75, 0.875]},
        {"elbow": 0.0},
    )
    assert row["coordinate_system"] == "normalized_image_xy"
    assert row["keypoints"] == {
        "elbow": [0.25, 0.5, -0.125],
        "wrist": [1.125, 0.75, 0.875],
    }
    assert row["keypoint_confidence"] == {"elbow": 0.0}
    assert row["joint_angles"] == {"elbow": 1.5}
    assert row["timestamp"] == 0.125 and row["confidence"] == 0.875


@pytest.mark.unit
def test_openpose_retains_pixels_and_uses_only_its_own_score_field(landmark_preview):
    row = landmark_preview(
        "openpose",
        {"hip": [400, 300, 0.625], "knee": [0.25, 0.5], "wrist": [12, 32, 0.25]},
        {"wrist": 0.75},
    )
    assert row["coordinate_system"] == "image_pixels"
    assert row["keypoints"]["hip"] == [400, 300, 0.625]
    assert row["keypoints"]["knee"] == [0.25, 0.5]
    assert row["keypoint_confidence"] == {"hip": 0.625, "wrist": 0.75}


@pytest.mark.unit
def test_missing_and_invalid_landmarks_do_not_remove_other_points(landmark_preview):
    row = landmark_preview(
        "mediapipe",
        {
            "a": [0.25, 0.5, 0.75],
            "b": [1, float("nan")],
            "c": [[3, 4]],
            "d": [0.5],
            "e": [0.25, 0.75],
            "f": [0.25, 0.125],
        },
        {"e": 2, "f": float("inf"), "unused": 0.99},
    )
    assert set(row["keypoints"]) == {"a", "e", "f"}
    assert row["keypoint_confidence"] == {}


def test_analyze_video(client: TestClient) -> None:
    # A placeholder test because the route requires a multipart form with a file.
    # We will simulate a failure since we're not passing a file.
    response = client.post("/analyze/video")
    assert response.status_code == 422  # Missing required field 'file'


@pytest.mark.unit
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_request_pipeline_released_on_completion_or_failure(
    client,
    mock_task_manager,
    mock_video_pipeline,
    monkeypatch,
    tmp_path,
    failure,
    background,
):
    """Only the per-request pipeline owns the detector for this analysis."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src.api.routes import video

    pipeline = Mock()
    pipeline.process_video.return_value = SimpleNamespace(
        total_frames=1,
        valid_frames=0,
        average_confidence=0.0,
        quality_metrics={},
        pose_results=[],
    )
    if failure:
        pipeline.process_video.side_effect = OSError("decoder unavailable")
    mock_video_pipeline.close = Mock()
    monkeypatch.setattr(
        video, "_load_video_pipeline_classes", lambda: (lambda config: pipeline, dict)
    )
    if background:
        src = tmp_path / "test.mp4"
        src.write_bytes(_MP4_FTYP_BYTES)
        asyncio.run(
            video._process_video_background(
                "item", src, src.name, "mediapipe", 0.5, "digest", mock_task_manager
            )
        )
        assert mock_task_manager.get("item")["status"] == (
            "failed" if failure else "completed"
        )
        assert not src.exists()
    else:
        response = client.post(
            "/analyze/video", files={"file": ("test.mp4", _MP4_FTYP_BYTES, "video/mp4")}
        )
        assert response.status_code == (500 if failure else 200)
    pipeline.close.assert_called_once_with()
    mock_video_pipeline.close.assert_not_called()


def test_video_signature_detection_accepts_mp4_header() -> None:
    assert _looks_like_supported_video_bytes(b"\x00\x00\x00\x20ftypisommore-bytes")


def test_video_signature_detection_rejects_non_video_header() -> None:
    assert not _looks_like_supported_video_bytes(b"PK\x03\x04not-a-video")


def test_analyze_video_rejects_fake_video_payload(client: TestClient) -> None:
    response = client.post(
        "/analyze/video",
        files={
            "file": (
                "fake.mp4",
                io.BytesIO(b"PK\x03\x04this-is-a-zip"),
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Uploaded file content does not match a supported video format."
    )


def test_analyze_video_async_rejects_fake_video_payload(client: TestClient) -> None:
    response = client.post(
        "/analyze/video/async",
        files={
            "file": (
                "fake.mp4",
                io.BytesIO(b"PK\x03\x04this-is-a-zip"),
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Uploaded file content does not match a supported video format."
    )


@pytest.mark.unit
@pytest.mark.parametrize("suffix", [".mp4", ".mov", ".mkv", ".avi", ".webm"])
def test_validate_video_upload_derives_supported_suffix(suffix: str) -> None:
    upload = _make_upload(f"clip{suffix}", _MKV_EBML_BYTES, "video/x-matroska")
    assert asyncio.run(_validate_video_upload(upload)) == suffix


@pytest.mark.unit
def test_validate_video_upload_rejects_unsupported_extension() -> None:
    upload = _make_upload("clip.txt", _MP4_FTYP_BYTES)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(_validate_video_upload(upload))
    assert exc_info.value.status_code == 400
    assert "extension" in exc_info.value.detail


@pytest.mark.unit
def test_validate_video_upload_rejects_missing_filename() -> None:
    upload = _make_upload(None, _MP4_FTYP_BYTES)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(_validate_video_upload(upload))
    assert exc_info.value.status_code == 400


@pytest.mark.unit
def test_analyze_video_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/analyze/video",
        files={"file": ("clip.txt", io.BytesIO(_MP4_FTYP_BYTES), "video/mp4")},
    )

    assert response.status_code == 400
    assert "extension" in response.json()["detail"]


@pytest.mark.unit
def test_analyze_video_async_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/analyze/video/async",
        files={"file": ("clip.txt", io.BytesIO(_MP4_FTYP_BYTES), "video/mp4")},
    )

    assert response.status_code == 400
    assert "extension" in response.json()["detail"]


@pytest.fixture
def analyze_preview(client, monkeypatch):
    """Use a fake detector, preserving the actual upload and response path."""
    from types import SimpleNamespace

    from src.api.routes import video

    def analyze(n, query=""):
        # Skip a block of missed detections, but keep the true acquisition times.
        poses = [
            SimpleNamespace(
                timestamp=(i + (35 if i >= 10 else 0)) / 240,
                confidence=0.8,
                joint_angles={"hip": float(i)},
                raw_keypoints={"wrist": [i, 22]},
            )
            for i in range(n)
        ]
        result = SimpleNamespace(
            total_frames=n + 35,
            valid_frames=n,
            average_confidence=0.8,
            quality_metrics={},
            pose_results=poses,
        )
        pipeline = SimpleNamespace(process_video=lambda path: result)
        monkeypatch.setattr(
            video,
            "_load_video_pipeline_classes",
            lambda: (lambda config: pipeline, dict),
        )
        return client.post(
            "/analyze/video" + query,
            files={"file": ("swing.mp4", _MP4_FTYP_BYTES, "video/mp4")},
        )

    return analyze


@pytest.mark.unit
def test_preview_spreads_original_detections_across_swing(analyze_preview):
    response = analyze_preview(298, "?pose_preview=spread")
    assert response.status_code == 200
    data = response.json()
    assert data["valid_frames"] == 298
    assert data["total_frames"] == 333
    rows = data["pose_data"]
    assert len(rows) == 100
    for i, row in enumerate(rows):
        source = i * 3
        expected = {
            "timestamp": (source + (35 if source >= 10 else 0)) / 240,
            "confidence": 0.8,
            "joint_angles": {"hip": float(source)},
            "keypoints": {"wrist": [source, 22]},
        }
        assert {key: row[key] for key in expected} == expected


@pytest.mark.unit
@pytest.mark.parametrize("n", [0, 1, 12, 100, 101, 251, 721])
def test_spread_includes_both_ends_without_duplicates(analyze_preview, n):
    data = analyze_preview(n, "?pose_preview=spread").json()
    indices = [p["joint_angles"]["hip"] for p in data["pose_data"]]
    assert len(indices) == min(n, 100)
    assert indices == sorted(set(indices))
    if n:
        assert indices[0] == 0 and indices[-1] == n - 1


@pytest.mark.unit
def test_default_pose_preview_retains_first_hundred(analyze_preview):
    rows = analyze_preview(251).json()["pose_data"]
    assert [p["joint_angles"]["hip"] for p in rows] == list(range(100))


@pytest.mark.unit
def test_unknown_preview_mode_rejected(analyze_preview):
    assert analyze_preview(4, "?pose_preview=upsample").status_code == 422
