"""The API must stay usable without a default pose detector (#17628)."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import video
from src.shared.python.pose_estimation import registry

pytestmark = pytest.mark.unit
UPLOAD = {"file": ("demo.mp4", b"\x00\x00\x00\x20ftypisommore-bytes", "video/mp4")}


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    """Exercise real dependency wiring without databases, engines or native code."""
    from src.api import server

    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    for name in (
        "init_db",
        "EngineManager",
        "SimulationService",
        "AnalysisService",
        "ChatService",
    ):
        monkeypatch.setattr(server, name, Mock())
    app = FastAPI(lifespan=server.lifespan)
    app.include_router(video.router)
    return app


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    """Start one isolated lifespan per API scenario."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("suffix", ["", "/async"])
def test_missing_estimator_is_actionable_before_scheduling(client, suffix, monkeypatch):
    """A missing package cannot produce an apparently successful job."""
    monkeypatch.setattr(registry, "find_spec", lambda name: None)
    load = Mock(side_effect=AssertionError("should not load"))
    monkeypatch.setattr(video, "_load_video_pipeline_classes", load)
    response = client.post("/analyze/video" + suffix, files=UPLOAD)
    assert response.status_code == 503
    assert "mediapipe" in response.json()["detail"].lower()
    load.assert_not_called()


def test_startup_skips_default_detector(app, monkeypatch):
    """Fail on any attempt to instantiate or import a detector at startup."""
    original = builtins.__import__

    def forbid_detector(name, *args, **kwargs):
        if name == "src.shared.python.gui_pkg.video_pose_pipeline":
            raise AssertionError("startup tried to load the video pipeline")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_detector)
    with TestClient(app):
        assert app.state.task_manager is not None


@pytest.mark.parametrize("suffix", ["", "/async"])
def test_non_default_backend_without_mediapipe(client, suffix, monkeypatch):
    """Each upload requests one configured detector of the chosen kind."""
    probes = Mock(
        side_effect=lambda name: object() if name in ("cv2", "pyopenpose") else None
    )
    monkeypatch.setattr(registry, "find_spec", probes)
    monkeypatch.setattr("importlib.util.find_spec", probes)
    result = SimpleNamespace(
        total_frames=5,
        valid_frames=3,
        average_confidence=0.7,
        quality_metrics={},
        pose_results=[],
    )
    factory = Mock()
    factory.return_value.process_video.return_value = result
    monkeypatch.setattr(video, "_load_video_pipeline_classes", lambda: (factory, dict))
    response = client.post(
        "/analyze/video" + suffix,
        params={"estimator_type": "openpose", "min_confidence": 0.43},
        files=UPLOAD,
    )
    assert response.status_code == 200
    factory.assert_called_once()
    config = factory.call_args.args[0]
    assert config["estimator_type"] == "openpose"
    assert config["min_confidence"] == 0.43
    assert "mediapipe" not in [call.args[0] for call in probes.call_args_list]
    if suffix:
        assert (
            client.app.state.task_manager.get(response.json()["task_id"])["status"]
            == "completed"
        )


def test_unknown_backend_is_invalid_input(client):
    response = client.post(
        "/analyze/video", params={"estimator_type": "unknown"}, files=UPLOAD
    )
    assert response.status_code == 400


def test_unavailable_model_never_exposes_server_path(client, monkeypatch, tmp_path):
    """Package discovery alone is insufficient to accept a MediaPipe job."""
    monkeypatch.setattr(registry, "find_spec", lambda name: object())
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setenv("MEDIAPIPE_POSE_MODEL_PATH", str(tmp_path / "absent.task"))
    response = client.post("/analyze/video/async", files=UPLOAD)
    assert response.status_code == 503
    assert "MEDIAPIPE_POSE_MODEL_PATH" in response.json()["detail"]
    assert str(tmp_path) not in response.text


def test_unavailable_decoder(client, monkeypatch):
    """Even other pose backends need a video decoder."""
    monkeypatch.setattr(registry, "find_spec", lambda name: object())
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    response = client.post(
        "/analyze/video", params={"estimator_type": "openpose"}, files=UPLOAD
    )
    assert response.status_code == 503
    assert "OpenCV" in response.json()["detail"]


@pytest.mark.parametrize("failure", [ImportError, RuntimeError, OSError, ValueError])
def test_detector_failure_has_safe_message(failure):
    """Native initialization errors must not disclose internal paths."""
    from fastapi import HTTPException
    from src.api.services.video_runtime import detector_factory

    create = detector_factory(Mock(side_effect=failure("sensitive detail")))
    with pytest.raises(HTTPException) as error:
        create(SimpleNamespace(estimator_type="openpose"))
    assert error.value.status_code == 503
    assert "OpenPose" in error.value.detail
    assert "sensitive detail" not in error.value.detail


def test_invalid_upload_does_not_build_detector(client, monkeypatch):
    """Capability probes can run before validation. Construction must wait."""
    monkeypatch.setattr(registry, "find_spec", lambda name: object())
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    load = Mock(side_effect=AssertionError("unexpected construction"))
    monkeypatch.setattr(video, "_load_video_pipeline_classes", load)
    response = client.post(
        "/analyze/video",
        params={"estimator_type": "openpose"},
        files={"file": ("bad.mp4", b"bad", "video/mp4")},
    )
    assert response.status_code == 400
    load.assert_not_called()
