"""Pipeline ownership and decoder behavior without loading optional detectors."""

from __future__ import annotations

import sys
from collections.abc import Generator
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.shared.python.pose_estimation.interface import PoseEstimationResult

if TYPE_CHECKING:
    from src.shared.python.gui_pkg.video_pose_pipeline import VideoPosePipeline

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def video_module() -> ModuleType:
    """Limit the optional OpenCV stub to importing the module under test."""
    with patch.dict(sys.modules, {"cv2": MagicMock()}):
        return import_module("src.shared.python.gui_pkg.video_pose_pipeline")


@pytest.fixture
def mock_cv2(video_module: ModuleType) -> Generator[MagicMock, None, None]:
    with patch.object(video_module, "cv2") as decoder:
        yield decoder


@pytest.fixture
def pipeline(
    mock_cv2, video_module: ModuleType
) -> Generator[VideoPosePipeline, None, None]:
    config = video_module.VideoProcessingConfig(
        estimator_type="mediapipe", min_confidence=0.5
    )
    with (
        patch.object(video_module, "create_estimator"),
        patch.object(video_module, "OutputManager"),
    ):
        instance = video_module.VideoPosePipeline(config)
        try:
            yield instance
        finally:
            instance.close()


def test_pipeline_releases_owned_detector_once(pipeline):
    detector = pipeline.estimator
    pipeline.close()
    pipeline.close()
    detector.close.assert_called_once_with()
    assert pipeline.estimator is None


def test_metadata_failure_releases_decoder(pipeline, mock_cv2, tmp_path):
    video_path = tmp_path / "test.mp4"
    video_path.touch()
    cap = mock_cv2.VideoCapture.return_value
    cap.get.side_effect = RuntimeError("metadata")
    with pytest.raises(RuntimeError, match="metadata"):
        pipeline.process_video(video_path)
    cap.release.assert_called_once_with()


def test_video_pose_pipeline_initialization(pipeline) -> None:
    """Test pipeline initialization."""
    assert pipeline.config.estimator_type == "mediapipe"
    assert pipeline.estimator is not None
    # Verify load_model was called on the instance
    pipeline.estimator.load_model.assert_called_once()


def test_process_video_file_not_found(pipeline) -> None:
    """Test processing a non-existent video."""
    with pytest.raises(FileNotFoundError):
        pipeline.process_video(Path("non_existent.mp4"))


def test_process_video_success(pipeline, mock_cv2, video_module: ModuleType) -> None:
    """Test successful video processing."""
    video_path = Path("test_video.mp4")

    # Setup CV2 constants
    mock_cv2.CAP_PROP_FRAME_COUNT = 7
    mock_cv2.CAP_PROP_FPS = 5

    # Mock file existence
    with patch.object(Path, "exists", return_value=True):
        # Mock cv2.VideoCapture
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True

        # Simplified get_prop
        mock_cap.get.return_value = 10.0

        # Mock reading frames: 1 success, then fail
        mock_cap.read.side_effect = [(True, np.zeros((100, 100, 3))), (False, None)]
        mock_cv2.VideoCapture.return_value = mock_cap

        # Mock estimator result
        mock_pose_result = PoseEstimationResult(
            raw_keypoints={"nose": np.array([0.5, 0.5, 0.0])},
            confidence=0.9,
            timestamp=0.0,
            joint_angles={},
        )

        # Force estimator to be a MagicMock that returns our result
        pipeline.estimator = MagicMock()
        # Delete estimate_from_video to force frame-by-frame processing path
        del pipeline.estimator.estimate_from_video
        pipeline.estimator.estimate_from_image.return_value = mock_pose_result

        # Run processing
        result = pipeline.process_video(video_path)

        assert isinstance(result, video_module.VideoProcessingResult)
        assert result.total_frames == 10
        assert result.processed_frames == 1
        assert result.average_confidence == 0.9


def test_filter_by_quality(pipeline) -> None:
    """Test quality filtering logic."""
    results = [
        PoseEstimationResult(
            joint_angles={}, confidence=0.9, timestamp=0.0, raw_keypoints={}
        ),
        PoseEstimationResult(
            joint_angles={}, confidence=0.1, timestamp=0.1, raw_keypoints={}
        ),  # Low confidence
        PoseEstimationResult(
            joint_angles={}, confidence=0.8, timestamp=0.2, raw_keypoints={}
        ),
    ]

    filtered = pipeline._filter_by_quality(results)
    assert len(filtered) == 2
    assert filtered[0].confidence == 0.9
    assert filtered[1].confidence == 0.8


def test_is_outlier(pipeline) -> None:
    """Test outlier detection."""
    # Create a set of consistent results with slight variance to ensure std > 0
    consistent_results = []
    for i in range(10):
        consistent_results.append(
            PoseEstimationResult(
                raw_keypoints={},
                confidence=0.9,
                timestamp=0.0,
                joint_angles={"elbow": 90.0 + (i % 2) * 0.1},  # 90.0 and 90.1
            )
        )

    # Outlier result (elbow angle far from ~90)
    outlier = PoseEstimationResult(
        raw_keypoints={}, confidence=0.9, timestamp=0.0, joint_angles={"elbow": 180.0}
    )

    # Normal result
    normal = PoseEstimationResult(
        raw_keypoints={}, confidence=0.9, timestamp=0.0, joint_angles={"elbow": 90.05}
    )

    assert pipeline._is_outlier(outlier, consistent_results) is True
    assert pipeline._is_outlier(normal, consistent_results) is False


def test_process_batch(pipeline) -> None:
    """Test batch processing."""
    video_paths = [Path("vid1.mp4"), Path("vid2.mp4")]
    output_dir = Path("output")

    with patch.object(pipeline, "process_video") as mock_process:
        mock_process.return_value = MagicMock(
            valid_frames=10, total_frames=20, average_confidence=0.8
        )

        results = pipeline.process_batch(video_paths, output_dir)

        assert len(results) == 2
        assert mock_process.call_count == 2
        pipeline.output_manager.save_simulation_results.assert_called()  # Batch summary


def test_per_frame_decode_failure_releases_decoder(pipeline, mock_cv2, tmp_path):
    """Fallback estimators must release their second handle after a bad read."""
    video_path = tmp_path / "clip.mp4"
    video_path.touch()
    reader = mock_cv2.VideoCapture.return_value
    reader.get.return_value = 30
    reader.read.side_effect = OSError("bad read")
    del pipeline.estimator.estimate_from_video
    with pytest.raises(OSError, match="bad read"):
        pipeline.process_video(video_path)
    assert reader.release.call_count == 2
