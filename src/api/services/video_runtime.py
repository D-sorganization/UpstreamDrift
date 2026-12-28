"""Request-time video availability without an application-wide detector."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import TYPE_CHECKING

from fastapi import HTTPException

from src.shared.python.core.error_utils import ModelError
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.pose_estimation.registry import (
    EstimatorInfo,
    estimator_availability,
    get_estimator_info,
)

if TYPE_CHECKING:
    from src.shared.python.gui_pkg.video_pose_pipeline import (
        VideoPosePipeline,
        VideoProcessingConfig,
    )

logger = get_logger(__name__)


def require_video_backend(estimator_type: str) -> EstimatorInfo:
    """Check only the selected detector and decoder before accepting an upload."""
    try:
        info = get_estimator_info(estimator_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    available, reason = estimator_availability(estimator_type)
    if not available:
        raise HTTPException(status_code=503, detail=reason or info.install_hint)

    try:
        decoder = importlib.util.find_spec("cv2")
    except (ImportError, ValueError):
        decoder = None
    if decoder is None:
        raise HTTPException(
            status_code=503,
            detail="OpenCV is required to decode video. Install opencv-python.",
        )
    if estimator_type == "mediapipe":
        from src.shared.python.pose_estimation.mediapipe_models import (
            resolve_pose_model,
        )

        try:
            resolve_pose_model()
        except (ModelError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="MediaPipe pose model unavailable. Check MEDIAPIPE_POSE_MODEL_PATH.",
            ) from exc
    return info


def detector_factory(
    pipeline: type[VideoPosePipeline],
) -> Callable[[VideoProcessingConfig], VideoPosePipeline]:
    """Map native construction errors to a safe response, leaving processing errors alone."""

    def build(config: VideoProcessingConfig) -> VideoPosePipeline:
        try:
            return pipeline(config)
        except (
            ImportError,
            AttributeError,
            ModelError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            info = get_estimator_info(config.estimator_type)
            logger.warning(
                "Could not initialize %s video detector: %s",
                info.name,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Could not initialize {info.display_name}. Check the installation and local model files.",
            ) from exc

    return build
