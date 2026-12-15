"""Per-photo pose stage: scaled-orthographic alignment of 2D face landmarks onto
the canonical head frame (#16719). No mocks: exact projections of the pinned CC0
head's own landmark rows, plus occlusion, weights, degeneracy and determinism.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.model_appearance.face_pose import (
    PhotoPose,
    canonical_landmarks,
    estimate_photo_pose,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit


def _rotation(axis: object, angle: float) -> np.ndarray:
    """Right-handed rotation matrix about ``axis`` by ``angle`` radians."""
    unit = np.asarray(axis, dtype=float)
    unit = unit / np.linalg.norm(unit)
    skew = np.array(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew


@pytest.fixture(scope="module")
def landmarks() -> np.ndarray:
    """Front-of-head skin rows with real depth spread (a non-planar landmark set)."""
    vertices = load_head_asset().skin.vertices
    rows = vertices[
        (vertices[:, 0] > 0.1)
        & (vertices[:, 2] > 0.15)
        & (vertices[:, 2] < 0.65)
        & (np.abs(vertices[:, 1]) < 0.25)
    ]
    chosen = rows[:: max(1, len(rows) // 40)][:40]
    assert np.linalg.matrix_rank(chosen - chosen.mean(axis=0)) == 3
    return chosen


@pytest.fixture(scope="module")
def camera() -> tuple[float, np.ndarray, np.ndarray]:
    """A 3/4 view of a 250 px-per-head-length camera, as (scale, rotation, offset)."""
    return 250.0, _rotation([0.3, -0.8, 0.2], 0.35), np.array([320.0, 240.0])


def _observed(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> np.ndarray:
    scale, rotation, offset = camera
    return scale * landmarks @ rotation[:2].T + offset


def test_recovers_the_generating_pose_and_reprojects_exactly(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> None:
    scale, rotation, offset = camera
    observed = _observed(landmarks, camera)
    pose = estimate_photo_pose(landmarks, observed)
    assert isinstance(pose, PhotoPose)
    assert pose.scale == pytest.approx(scale, rel=1e-9)
    assert np.allclose(pose.rotation, rotation, atol=1e-9)
    assert np.allclose(pose.translation, offset, atol=1e-9)
    assert pose.residual_rms < 1e-9
    assert np.allclose(pose.project(landmarks), observed, atol=1e-9)


def test_rotation_is_always_a_proper_orthonormal_frame(landmarks: np.ndarray) -> None:
    mirrored = _observed(
        landmarks, (200.0, _rotation([1.0, 0.0, 0.0], 0.2), np.zeros(2))
    )
    mirrored[:, 1] *= -1.0  # orthographically this is the back view, never a reflection
    pose = estimate_photo_pose(landmarks, mirrored)
    assert np.allclose(pose.rotation @ pose.rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(pose.rotation) == pytest.approx(1.0, abs=1e-12)
    assert pose.scale > 0.0
    assert np.allclose(pose.project(landmarks), mirrored, atol=1e-9)


def test_occluded_rows_are_skipped(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> None:
    observed = _observed(landmarks, camera)
    observed[[3, 17], :] = np.nan
    pose = estimate_photo_pose(landmarks, observed)
    keep = np.isfinite(observed).all(axis=1)
    alone = estimate_photo_pose(landmarks[keep], observed[keep])
    assert np.array_equal(pose.rotation, alone.rotation)
    assert pose.scale == alone.scale
    assert np.allclose(
        landmarks[keep] @ pose.rotation[:2].T * pose.scale + pose.translation,
        observed[keep],
        atol=1e-9,
    )


def test_zero_weight_landmarks_do_not_enter_the_fit(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> None:
    observed = _observed(landmarks, camera)
    outlier = observed.copy()
    outlier[0] += 1e4  # a grossly wrong landmark
    weights = np.ones(len(landmarks))
    weights[0] = 0.0
    weighted = estimate_photo_pose(landmarks, outlier, weights)
    dropped = estimate_photo_pose(landmarks[1:], observed[1:])
    assert weighted.scale == pytest.approx(dropped.scale, rel=1e-9)
    assert np.allclose(weighted.rotation, dropped.rotation, atol=1e-9)


def test_degenerate_or_malformed_inputs_raise(landmarks: np.ndarray) -> None:
    observed = _observed(landmarks, (250.0, np.eye(3), np.zeros(2)))
    line = np.outer(np.linspace(0.0, 1.0, len(landmarks)), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="collinear|degenerate"):
        estimate_photo_pose(line, line[:, :2])
    with pytest.raises(ValueError, match="degenerate"):
        estimate_photo_pose(landmarks, np.tile(observed[0], (len(landmarks), 1)))
    with pytest.raises(ValueError, match="at least 3"):
        estimate_photo_pose(landmarks[:2], observed[:2])
    with pytest.raises(ValueError, match="shape"):
        estimate_photo_pose(landmarks, observed[:-1])
    broken = landmarks.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimate_photo_pose(broken, observed)
    with pytest.raises(ValueError, match="weight"):
        estimate_photo_pose(landmarks, observed, -np.ones(len(landmarks)))
    with pytest.raises(ValueError, match="weight"):
        estimate_photo_pose(landmarks, observed, np.zeros(len(landmarks)))


def test_canonical_back_projection_keeps_model_depth_and_reprojects(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> None:
    observed = _observed(landmarks, camera)
    observed[5, :] = np.nan
    pose = estimate_photo_pose(landmarks, observed)
    back = canonical_landmarks(pose, observed, landmarks)
    assert back.shape == landmarks.shape
    assert np.isnan(back[5]).all()
    keep = np.isfinite(observed).all(axis=1)
    assert np.allclose(pose.project(back)[keep], observed[keep], atol=1e-9)
    depth = landmarks[keep] @ pose.rotation[2]
    assert np.allclose(back[keep] @ pose.rotation[2], depth, atol=1e-9)


def test_estimate_is_bitwise_deterministic(
    landmarks: np.ndarray, camera: tuple[float, np.ndarray, np.ndarray]
) -> None:
    observed = _observed(landmarks, camera)
    first = estimate_photo_pose(landmarks, observed)
    second = estimate_photo_pose(landmarks, observed)
    assert np.array_equal(first.rotation, second.rotation)
    assert first.scale == second.scale
    assert np.array_equal(first.translation, second.translation)
    assert first.residual_rms == second.residual_rms
