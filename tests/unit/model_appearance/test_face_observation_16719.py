"""Face Landmarker observation contract: canonical landmark map validation,
iris exclusion, normalized-to-pixel lift, occlusion, pose-then-fit composition,
determinism and import hygiene (#16719). No mocks: pinned head asset, seeded
synthetic photos.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance import face_observation
from src.shared.python.model_appearance.face_fit import (
    FaceBasis,
    fit_face_identity,
    morph_basis,
)
from src.shared.python.model_appearance.face_observation import (
    FACE_MESH_LANDMARKS,
    MEDIAPIPE_FACE_LANDMARKER_LANDMARKS,
    AlignedView,
    LandmarkCorrespondence,
    align_face_photos,
    mediapipe_points,
)
from src.shared.python.model_appearance.face_pose import align_view
from src.shared.python.model_appearance.head_identity import (
    IdentityBoundary,
    face_weights,
)
from src.shared.python.model_appearance.head_mesh import load_head_asset

pytestmark = pytest.mark.unit

BOX = IdentityBoundary()
N_VIEWS = 4
WIDTH, HEIGHT = 640, 480
PIXELS_PER_HEAD_LENGTH = 312.5


@pytest.fixture(scope="module")
def bind() -> np.ndarray:
    """Skin vertices of the pinned CC0 canonical head."""
    return load_head_asset().skin.vertices


@pytest.fixture(scope="module")
def basis(bind) -> FaceBasis:
    """Face core rows plus sealed rows spread over hairline, ears and neck."""
    weights = face_weights(bind, BOX)
    core = np.flatnonzero(weights == 1.0)
    core = core[(bind[core][:, 0] > 0.15) & (bind[core][:, 2] < 0.58)]
    core = core[:: max(1, len(core) // 48)][:48]
    sealed = np.flatnonzero(weights == 0.0)
    sealed = sealed[:: max(1, len(sealed) // 12)][:12]
    return morph_basis(bind, np.concatenate([core, sealed]))


@pytest.fixture(scope="module")
def correspondence(basis) -> LandmarkCorrespondence:
    """A distinct face-mesh index for every canonical basis landmark row."""
    return LandmarkCorrespondence(np.arange(0, 2 * len(basis.vertex_indices), 2))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A seeded proper rotation (QR of a Gaussian, sign-fixed)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _camera(rng: np.random.Generator) -> tuple[np.ndarray, float, np.ndarray]:
    scale = PIXELS_PER_HEAD_LENGTH * rng.uniform(0.6, 1.4)
    return _rotation(rng), scale, rng.uniform(-400.0, 400.0, 3)


def _to_photo(canonical: np.ndarray, rotation, scale, shift) -> np.ndarray:
    """Canonical-frame points as a posed detector reports them, in pixels."""
    return ((canonical - shift) @ rotation) / scale


def _normalized(points: np.ndarray) -> np.ndarray:
    """Pixel points in MediaPipe's normalized image coordinates (z like x)."""
    return points / np.array([WIDTH, HEIGHT, WIDTH])


def _detection(rows, correspondence: LandmarkCorrespondence) -> np.ndarray:
    """A full Face Landmarker detection with only the mapped rows observed."""
    out = np.full((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3), np.nan)
    out[correspondence.detector_indices] = rows
    return out


def test_mediapipe_points_lift_normalized_landmarks_to_pixels() -> None:
    normalized = np.array([[0.5, 0.25, 0.0], [-0.1, 1.2, 0.03]])
    points = mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)
    assert points.shape == normalized.shape
    np.testing.assert_allclose(points[0], [WIDTH * 0.5, HEIGHT * 0.25, 0.0])
    np.testing.assert_allclose(points[1], [-WIDTH * 0.1, HEIGHT * 1.2, WIDTH * 0.03])
    np.testing.assert_array_equal(
        points,
        mediapipe_points(normalized.copy(), image_width=WIDTH, image_height=HEIGHT),
    )


def test_mediapipe_points_keep_an_occluded_row_absent() -> None:
    normalized = np.array([[0.1, 0.2, 0.3], [np.nan, np.nan, np.nan]])
    points = mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)
    assert np.isfinite(points[0]).all()
    assert np.isnan(points[1]).all()


@pytest.mark.parametrize(
    ("normalized", "message"),
    [
        (np.zeros((2, 2)), "shape"),
        (np.array([[0.1, 0.2, np.nan]]), "wholly"),
        (np.array([[np.inf, 0.2, 0.3]]), "wholly"),
    ],
)
def test_mediapipe_points_reject_a_partial_row_and_a_wrong_shape(
    normalized, message
) -> None:
    with pytest.raises(ValueError, match=message):
        mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_width": 0, "image_height": HEIGHT},
        {"image_width": WIDTH, "image_height": -1},
        {"image_width": True, "image_height": HEIGHT},
        {"image_width": 640.0, "image_height": HEIGHT},
    ],
)
def test_mediapipe_points_require_a_positive_integer_pixel_size(kwargs) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        mediapipe_points(np.zeros((1, 3)), **kwargs)


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        (np.array([0, 0, 1]), "unique"),
        (np.array([0.0, 1.0]), "integer"),
        (np.array([0, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS]), "outside"),
        (np.array([-1, 0]), "outside"),
        (np.zeros((2, 2), dtype=int), "one-dimensional"),
        (np.array([], dtype=int), "non-empty"),
    ],
)
def test_correspondence_rejects_a_malformed_index_map(indices, message) -> None:
    with pytest.raises(ValueError, match=message):
        LandmarkCorrespondence(indices)


@pytest.mark.parametrize(
    "index", [FACE_MESH_LANDMARKS, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS - 1]
)
def test_iris_landmarks_have_no_canonical_head_vertex(index) -> None:
    with pytest.raises(ValueError, match="iris"):
        LandmarkCorrespondence(np.array([0, 1, index]))
    LandmarkCorrespondence(np.array([0, 1, FACE_MESH_LANDMARKS - 1]))


@pytest.mark.parametrize("count", [0, -1, True, 478.0])
def test_correspondence_requires_a_positive_integer_detector_count(count) -> None:
    with pytest.raises(ValueError, match="detector_count"):
        LandmarkCorrespondence(np.array([0, 1]), detector_count=count)


def test_gather_selects_the_mapped_rows_in_canonical_order(correspondence) -> None:
    landmarks = np.arange(MEDIAPIPE_FACE_LANDMARKER_LANDMARKS * 3, dtype=float).reshape(
        -1, 3
    )
    gathered = correspondence.gather(landmarks)
    np.testing.assert_array_equal(gathered, landmarks[correspondence.detector_indices])
    gathered[0, 0] = -1.0
    assert landmarks[correspondence.detector_indices[0], 0] == 0.0


def test_gather_requires_one_row_per_detector_landmark(correspondence) -> None:
    with pytest.raises(ValueError, match="rows"):
        correspondence.gather(np.zeros((FACE_MESH_LANDMARKS, 3)))


def test_posed_mediapipe_photos_through_the_map_then_fit_recover_the_face(
    basis, correspondence
) -> None:
    """End to end: normalized detections -> index map -> pose -> multi-view fit."""
    rng = np.random.default_rng(16719)
    c = rng.uniform(-0.5, 0.5, basis.identity.shape[2])
    s = rng.uniform(-0.5, 0.5, (N_VIEWS, basis.expression.shape[2]))
    base = basis.bind[basis.vertex_indices]
    photos = []
    for v in range(N_VIEWS):
        canonical = base + basis.identity @ c + basis.expression @ s[v]
        photo = _to_photo(canonical, *_camera(rng))
        photos.append(_detection(_normalized(photo), correspondence))
    pixel = [
        mediapipe_points(photo, image_width=WIDTH, image_height=HEIGHT)
        for photo in photos
    ]
    views = align_face_photos(basis, correspondence, pixel)
    assert len(views) == N_VIEWS
    fit = fit_face_identity(basis, [view.points for view in views])
    assert np.allclose(fit.coefficients, c, rtol=1e-4, atol=1e-5)
    assert np.allclose(fit.view_expression, s, rtol=1e-4, atol=1e-5)
    assert np.all(fit.view_rms < 1e-8)
    assert not fit.clamped


def test_occluded_mapped_rows_stay_absent_in_the_aligned_view(
    basis, correspondence
) -> None:
    rng = np.random.default_rng(23)
    rotation, scale, shift = _camera(rng)
    photo = _detection(
        _to_photo(basis.bind[basis.vertex_indices], rotation, scale, shift),
        correspondence,
    )
    basis_rows = np.array(
        [len(basis.vertex_indices) - 1, len(basis.vertex_indices) - 2]
    )
    photo[correspondence.detector_indices[basis_rows]] = np.nan
    view = align_face_photos(basis, correspondence, [photo])[0]
    assert np.isnan(view.points[basis_rows]).all()
    assert np.isfinite(view.points[: len(basis.vertex_indices) - 2]).all()
    assert not np.isin(basis_rows, view.pose.anchor_rows).any()
    assert len(view.pose.anchor_rows) == 10


def test_a_mirrored_photo_is_refused_by_the_map(basis, correspondence) -> None:
    photo = _detection(
        _to_photo(
            basis.bind[basis.vertex_indices], *_camera(np.random.default_rng(31))
        ),
        correspondence,
    )
    photo[correspondence.detector_indices] *= np.array([1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="mirrored"):
        align_face_photos(basis, correspondence, [photo])


def test_a_map_that_does_not_cover_the_basis_is_refused(basis, correspondence) -> None:
    short = LandmarkCorrespondence(correspondence.detector_indices[:-1])
    photo = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    with pytest.raises(ValueError, match="correspondence maps"):
        align_face_photos(basis, short, [photo])


def test_alignment_needs_at_least_one_photo(basis, correspondence) -> None:
    with pytest.raises(ValueError, match="at least one photo"):
        align_face_photos(basis, correspondence, [])


def test_alignment_rejects_a_photo_with_the_wrong_landmark_count(
    basis, correspondence
) -> None:
    with pytest.raises(ValueError, match="rows"):
        align_face_photos(basis, correspondence, [np.zeros((FACE_MESH_LANDMARKS, 3))])


def test_alignment_is_bitwise_repeatable(basis, correspondence) -> None:
    photo = _detection(
        _to_photo(basis.bind[basis.vertex_indices], *_camera(np.random.default_rng(5))),
        correspondence,
    )
    first = align_face_photos(basis, correspondence, [photo])
    second = align_face_photos(basis, correspondence, [photo.copy()])
    np.testing.assert_array_equal(first[0].points, second[0].points)
    np.testing.assert_array_equal(first[0].pose.rotation, second[0].pose.rotation)
    assert first[0].pose.scale == second[0].pose.scale


def test_aligned_view_rejects_a_bad_shape_or_a_foreign_pose(
    basis, correspondence
) -> None:
    photo = _detection(basis.bind[basis.vertex_indices], correspondence)
    pose = align_view(basis, correspondence.gather(photo))[1]
    with pytest.raises(ValueError, match="shape"):
        AlignedView(np.zeros((3, 2)), pose)
    with pytest.raises(ValueError, match="anchor"):
        AlignedView(np.zeros((10, 3)), pose)


def test_observation_stage_imports_no_detector_or_copyleft_code() -> None:
    tree = ast.parse(Path(face_observation.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "dataclasses", "typing", "numpy", "src"}
