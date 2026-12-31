"""Face Landmarker observation contract: canonical landmark map validation,
iris exclusion, normalized-to-pixel lift, occlusion, pose-then-fit composition,
determinism and import hygiene (#16719). No mocks: pinned head asset, seeded
synthetic photos.
"""

from __future__ import annotations

import ast
import traceback
from fractions import Fraction
from numbers import Integral, Rational, Real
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
    SCALAR_DOMAIN_CODE,
    AlignedView,
    DetectorAsset,
    DetectorRunReceipt,
    DetectorTopology,
    LandmarkCorrespondence,
    ObservedDetectorArtifact,
    ScalarDomainRefusal,
    align_face_photos,
    bind_detector_run,
    mediapipe_points,
    pinned_landmarker_asset,
)
from src.shared.python.model_appearance.face_pose import align_view
from src.shared.python.model_appearance.face_provenance import load_provenance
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
    return LandmarkCorrespondence(
        np.arange(0, 2 * len(basis.vertex_indices), 2), basis.vertex_indices
    )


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


def test_mediapipe_points_report_a_wholly_nonfinite_row_only_as_absent() -> None:
    """Occlusion policy: non-finite in every component in, wholly NaN out."""
    normalized = np.array(
        [[np.nan, np.nan, np.nan], [np.inf, np.inf, np.inf], [-np.inf] * 3]
    )
    points = mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)
    assert np.isnan(points).all()


def test_mediapipe_points_refuse_a_finite_row_that_lifts_past_the_float_range() -> None:
    """A finite input must never become a non-finite observed coordinate."""
    normalized = np.array([[np.finfo(float).max, 0.0, 0.0]])
    with pytest.raises(ValueError, match="float range"):
        mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)


def test_mediapipe_points_keep_a_large_finite_row_finite() -> None:
    normalized = np.array([[1e300, -1e300, 1e300]])
    points = mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)
    assert np.isfinite(points).all()
    np.testing.assert_allclose(
        points[0], [1e300 * WIDTH, -1e300 * HEIGHT, 1e300 * WIDTH]
    )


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
    "normalized",
    [
        np.array([[True, False, False]]),
        np.array([["0.1", "0.2", "0.3"]]),
        np.array([[1.0, 2.0, 3.0]], dtype=complex),
        [[True, 0.5, 0.5]],
        [["0.1", "0.2", "0.3"]],
        [1.0, "2.0", 3.0],
        "0.1 0.2 0.3",
        {"x": 0.1},
    ],
)
def test_mediapipe_points_reject_untyped_input(normalized) -> None:
    """A bool, a numeric-looking string or a non-array is refused, never cast."""
    with pytest.raises(ValueError, match="real numbers"):
        mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)


def test_mediapipe_points_reject_a_scalar_container() -> None:
    with pytest.raises(ValueError, match="shape"):
        mediapipe_points(1.0, image_width=WIDTH, image_height=HEIGHT)


def test_gather_rejects_untyped_landmarks(correspondence) -> None:
    strings = np.array([["1", "2", "3"]] * MEDIAPIPE_FACE_LANDMARKER_LANDMARKS)
    with pytest.raises(ValueError, match="real numbers"):
        correspondence.gather(strings)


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
        (np.array([0.0, 1.5]), "integral"),
        (np.array([0, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS]), "outside"),
        (np.array([-1, 0]), "outside"),
        (np.zeros((2, 2), dtype=int), "one-dimensional"),
        (np.array([], dtype=int), "non-empty"),
    ],
)
def test_correspondence_rejects_a_malformed_index_map(indices, message) -> None:
    rows = np.arange(np.asarray(indices).size)
    with pytest.raises(ValueError, match=message):
        LandmarkCorrespondence(indices, rows)


@pytest.mark.parametrize(
    "index", [FACE_MESH_LANDMARKS, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS - 1]
)
def test_iris_landmarks_have_no_canonical_head_vertex(index) -> None:
    with pytest.raises(ValueError, match="iris"):
        LandmarkCorrespondence(np.array([0, 1, index]), np.array([0, 1, 2]))
    LandmarkCorrespondence(
        np.array([0, 1, FACE_MESH_LANDMARKS - 1]), np.array([0, 1, 2])
    )


@pytest.mark.parametrize(
    ("count", "dimensions"),
    [(0, 3), (-1, 3), (True, 3), (478.0, 3), (478, 0), (478, 2.0)],
)
def test_detector_topology_requires_positive_integer_dimensions(
    count, dimensions
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DetectorTopology(keypoint_count=count, point_dimensions=dimensions)


def test_correspondence_needs_one_detector_index_per_basis_row() -> None:
    with pytest.raises(ValueError, match="one detector index per basis row"):
        LandmarkCorrespondence(np.array([0, 1]), np.array([0, 1, 2]))


def test_correspondence_basis_rows_are_unique_and_nonnegative() -> None:
    with pytest.raises(ValueError, match="unique"):
        LandmarkCorrespondence(np.array([0, 1]), np.array([3, 3]))
    with pytest.raises(ValueError, match="non-negative"):
        LandmarkCorrespondence(np.array([0, 1]), np.array([-1, 3]))


def test_correspondence_index_arrays_are_sealed(correspondence) -> None:
    """A caller cannot write through the mapping into its own state."""
    for sealed in (correspondence.detector_indices, correspondence.basis_rows):
        assert not sealed.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            sealed[0] = 1


def test_correspondence_owns_its_index_arrays() -> None:
    detector, rows = np.array([0, 2, 4]), np.array([7, 8, 9])
    correspondence = LandmarkCorrespondence(detector, rows)
    detector[0] = 99
    rows[0] = 99
    np.testing.assert_array_equal(correspondence.detector_indices, [0, 2, 4])
    np.testing.assert_array_equal(correspondence.basis_rows, [7, 8, 9])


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
    short = LandmarkCorrespondence(
        correspondence.detector_indices[:-1], correspondence.basis_rows[:-1]
    )
    photo = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    with pytest.raises(ValueError, match="correspondence maps"):
        align_face_photos(basis, short, [photo])


def test_a_map_pinned_to_a_different_basis_row_set_is_refused(
    basis, correspondence
) -> None:
    """Same length, different rows: the row identity is pinned, not just the count."""
    other = basis.vertex_indices.copy()
    other[-1] = int(other.max()) + 1
    wrong = LandmarkCorrespondence(correspondence.detector_indices, other)
    photo = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    with pytest.raises(ValueError, match="different basis rows"):
        align_face_photos(basis, wrong, [photo])


def test_a_map_with_permuted_basis_rows_is_refused(basis, correspondence) -> None:
    """The same row set in another order is refused: the map is row-ordered."""
    wrong = LandmarkCorrespondence(
        correspondence.detector_indices, basis.vertex_indices[::-1]
    )
    photo = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    with pytest.raises(ValueError, match="out of basis order"):
        align_face_photos(basis, wrong, [photo])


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
    assert roots <= {
        "__future__",
        "dataclasses",
        "math",
        "numbers",
        "typing",
        "numpy",
        "src",
    }


# One non-finite row policy: the same row must be classified the same way by all
# three readers, or the same photo would be dropped in one path and kept in another.
NON_FINITE_ROWS = {
    "observed": (np.array([0.12, 0.30, 0.00]), "observed"),
    "occluded nan": (np.array([np.nan, np.nan, np.nan]), "occluded"),
    "occluded inf": (np.array([np.inf, -np.inf, np.inf]), "occluded"),
    "partly observed": (np.array([np.nan, 0.30, 0.00]), "malformed"),
}


@pytest.fixture(scope="module")
def pose(basis, correspondence):
    """A pose estimated from a fully observed synthetic photo."""
    photo = _detection(
        _to_photo(
            basis.bind[basis.vertex_indices], *_camera(np.random.default_rng(77))
        ),
        correspondence,
    )
    return align_view(basis, correspondence.gather(photo))[1]


def _classification(points: np.ndarray) -> str:
    """``observed``, ``occluded`` or ``malformed`` for a single classified row."""
    if np.isnan(points).all():
        return "occluded"
    assert np.isfinite(points).all()
    return "observed"


def _classification_or_malformed(reader) -> str:
    try:
        return _classification(reader())
    except ValueError as error:
        assert "wholly" in str(error), str(error)
        return "malformed"


def test_all_three_readers_classify_a_nonfinite_row_identically(
    basis, correspondence, pose
) -> None:
    """The lift, the mapped gather and the aligned view share one row rule."""
    landmarker = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    for label, (row, expected) in NON_FINITE_ROWS.items():
        normalized = (row / np.array([WIDTH, HEIGHT, WIDTH]))[None, :]
        mapped = landmarker.copy()
        mapped[correspondence.detector_indices[0]] = row
        aligned = landmarker.copy()
        aligned[correspondence.detector_indices] = 0.0
        aligned[correspondence.detector_indices[0]] = row
        seen = {
            "mediapipe_points": _classification_or_malformed(
                lambda row=normalized: mediapipe_points(
                    row, image_width=WIDTH, image_height=HEIGHT
                )[0]
            ),
            "gather": _classification_or_malformed(
                lambda frame=mapped: correspondence.gather(frame)[0]
            ),
            "AlignedView": _classification_or_malformed(
                lambda view=aligned: AlignedView(view, pose).points[0]
            ),
        }
        assert set(seen.values()) == {expected}, (label, seen)


def test_an_occluded_row_is_normalized_to_nan_by_every_reader(
    correspondence, pose
) -> None:
    """An infinite row means occluded, so no reader passes it on as infinity."""
    inf_row = np.array([np.inf, -np.inf, np.inf])
    mapped = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3))
    mapped[correspondence.detector_indices] = 0.0
    mapped[correspondence.detector_indices[0]] = inf_row
    assert np.isnan(correspondence.gather(mapped)[0]).all()
    normalized = (inf_row / np.array([WIDTH, HEIGHT, WIDTH]))[None, :]
    lifted = mediapipe_points(normalized, image_width=WIDTH, image_height=HEIGHT)
    assert np.isnan(lifted).all()


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ([0, 2, 4], [0, 2, 4]),
        (np.array([0, 2, 4], dtype=np.int32), [0, 2, 4]),
        ([0, 2.0, 4.0], [0, 2, 4]),
        (np.array([0.0, 2.0, 4.0]), [0, 2, 4]),
        ([0, Fraction(2, 1), 4], [0, 2, 4]),
    ],
)
def test_correspondence_accepts_exactly_integral_indices(indices, expected) -> None:
    correspondence = LandmarkCorrespondence(indices, np.array([0, 1, 2]))
    np.testing.assert_array_equal(correspondence.detector_indices, expected)
    assert correspondence.detector_indices.dtype == np.int64


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([0, 2.7, 4], "integral"),
        (np.array([0.0, 2.5, 4.0]), "integral"),
        ([0, float("nan"), 4], "integral"),
        ([0, float("inf"), 4], "integral"),
        ([0, True, 4], "bool"),
        (np.array([True, False]), "bool"),
        ([0, "2", 4], "str"),
        (np.array([0, "2", 4]), "str"),
        ([0, Fraction(3, 2), 4], "integral"),
        # Rounds to exactly 1.0 in binary float; exact integrality must refuse it.
        ([0, Fraction(2**53 + 1, 2**53), 4], "integral"),
        ([0, Fraction(10**17 + 1, 10**17), 4], "integral"),
        ([0, Fraction(2**53 - 1, 2**53), 4], "integral"),
    ],
)
def test_correspondence_refuses_a_nonintegral_or_untyped_index(
    indices, message
) -> None:
    """Validate integrality first: never truncate 2.7, never read True as 1."""
    with pytest.raises(ValueError, match=message):
        LandmarkCorrespondence(indices, np.array([0, 1, 2]))


def test_correspondence_refuses_an_index_outside_the_int64_range() -> None:
    with pytest.raises(ValueError, match="int64"):
        LandmarkCorrespondence([0, 2**70], np.array([0, 1]))


# The admitted scalar domain, closed and checked before any conversion. These
# scalars are synthetic on purpose: no production corpus is exercised here, and
# the point is the type gate, not a detector runtime.
_FLOAT64_BYTES = np.dtype(np.float64).itemsize


class _LossyReal:
    """An exact real reachable only through the float lattice.

    Registered virtually on ``numbers.Real``, so it is a real number to the ABC
    without being a ``Rational``: ``__float__`` and ``__int__`` both answer
    through float division, which is what an arbitrary-precision real that
    keeps a float summary does for a module that narrows through ``float``.
    """

    def __init__(self, numerator: int, denominator: int = 1) -> None:
        self._numerator = numerator
        self._denominator = denominator

    def __float__(self) -> float:
        return self._numerator / self._denominator

    def __int__(self) -> int:
        return int(float(self))

    def __repr__(self) -> str:
        return "_LossyReal(<payload withheld>)"


class _PathLeakingReal:
    """A real whose conversion raises an interpreter error naming a file path."""

    def __float__(self) -> float:
        raise FileNotFoundError(2, "No such file", "/vault/subject-9-face.png")

    def __repr__(self) -> str:
        return "_PathLeakingReal()"


Real.register(_LossyReal)
Real.register(_PathLeakingReal)


def _diagnostic_text(error: BaseException) -> str:
    """Everything a caller could log about a refusal, chained errors included."""
    parts = [str(error), repr(error), *(repr(arg) for arg in error.args)]
    parts.extend(traceback.format_exception(type(error), error, error.__traceback__))
    cause, context = error.__cause__, error.__context__
    if cause is not None or context is not None:
        parts.append("chained-error-present")
    return "\n".join(parts)


def test_an_exact_integer_outside_the_float_lattice_is_refused_not_narrowed() -> None:
    """2**53+1 has no float64 image, so the float hop names a different integer."""
    exact = _LossyReal(2**53 + 1)
    assert isinstance(exact, Real)
    assert not isinstance(exact, (Integral, Rational))
    assert float(exact) != 2**53 + 1
    with pytest.raises(ScalarDomainRefusal) as raised:
        LandmarkCorrespondence([0, exact, 4], np.array([0, 1, 2]))
    assert raised.value.code == SCALAR_DOMAIN_CODE


def test_a_real_one_unit_in_the_last_place_off_an_integer_is_refused() -> None:
    """1 + 2**-60 converts to exactly 1.0, so no float check can see the residue."""
    one_ulp_off = _LossyReal(2**60 + 1, 2**60)
    assert float(one_ulp_off) == 1.0
    assert int(one_ulp_off) == 1
    with pytest.raises(ScalarDomainRefusal) as raised:
        LandmarkCorrespondence([0, one_ulp_off, 4], np.array([0, 1, 2]))
    assert raised.value.type_name == "_LossyReal"


def test_a_wide_float_index_is_refused_rather_than_narrowed_through_float64() -> None:
    """np.longdouble is a Real but not a Rational: float() loses its low bits."""
    if np.dtype(np.longdouble).itemsize <= _FLOAT64_BYTES:
        pytest.skip("longdouble is float64 on this build")
    wide = np.longdouble(1) + np.longdouble(2) ** -62
    assert float(wide) == 1.0
    with pytest.raises(ScalarDomainRefusal):
        LandmarkCorrespondence([0, wide, 4], np.array([0, 1, 2]))


def test_a_wide_float_landmark_frame_is_refused_before_the_lift() -> None:
    """The dtype fast path cannot skip the domain rule the element path applies."""
    if np.dtype(np.longdouble).itemsize <= _FLOAT64_BYTES:
        pytest.skip("longdouble is float64 on this build")
    correspondence = LandmarkCorrespondence(np.arange(3), np.array([0, 1, 2]))
    frame = np.ones((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3), dtype=np.longdouble)
    with pytest.raises(ScalarDomainRefusal) as raised:
        correspondence.gather(frame)
    assert raised.value.code == SCALAR_DOMAIN_CODE


def test_the_scalar_refusal_is_typed_redacted_and_names_its_type() -> None:
    """Code and type travel; the payload, a path and a chained error do not."""
    error: BaseException | None = None
    try:
        LandmarkCorrespondence([0, _LossyReal(10**30 + 7), 4], np.array([0, 1, 2]))
    except ScalarDomainRefusal as refusal:
        error = refusal
    assert error is not None
    assert isinstance(error, ValueError)
    text = _diagnostic_text(error)
    assert SCALAR_DOMAIN_CODE in text
    assert "_LossyReal" in text
    assert "1000000000000000000000000000007" not in text
    assert "/vault" not in text


def test_a_refusal_never_runs_the_conversion_it_was_meant_to_guard() -> None:
    """The domain is checked by type first, so __float__ is never called."""
    error: BaseException | None = None
    try:
        LandmarkCorrespondence([0, _PathLeakingReal(), 4], np.array([0, 1, 2]))
    except ScalarDomainRefusal as refusal:
        error = refusal
    assert error is not None
    text = _diagnostic_text(error)
    assert "/vault/subject-9-face.png" not in text
    assert "FileNotFoundError" not in text
    assert "chained-error-present" not in text


def test_the_pixel_lift_applies_the_same_admitted_scalar_domain() -> None:
    """An exact rational is still a coordinate; an unreachable real is not."""
    lifted = mediapipe_points(
        [[Fraction(1, 2), Fraction(1, 4), 0.0]], image_width=WIDTH, image_height=HEIGHT
    )
    assert lifted[0][0] == 0.5 * WIDTH
    with pytest.raises(ScalarDomainRefusal):
        mediapipe_points(
            [[_LossyReal(2**60 + 1, 2**60), 0.2, 0.3]],
            image_width=WIDTH,
            image_height=HEIGHT,
        )


def test_the_admitted_scalar_domain_is_documented_not_implied() -> None:
    doc = (face_observation.__doc__ or "").lower()
    for phrase in ("integral", "rational", "binary float", "scalar"):
        assert phrase in doc


def test_the_wiring_carries_the_pinned_canonical_asset_and_version(
    basis, correspondence
) -> None:
    """Provenance survives the wiring boundary instead of being re-inferred later."""
    manifest = load_provenance()
    pinned = next(
        item
        for item in manifest.artifacts
        if item.artifact_id == "mediapipe_face_landmarker"
    )
    asset = DetectorAsset.from_provenance(manifest, "mediapipe_face_landmarker")
    assert asset.artifact_id == pinned.artifact_id
    assert asset.version == pinned.pin
    assert asset.sha256 == pinned.sha256
    wired = LandmarkCorrespondence(
        correspondence.detector_indices, correspondence.basis_rows, asset=asset
    )
    assert wired.asset == asset
    photo = _detection(
        _to_photo(basis.bind[basis.vertex_indices], *_camera(np.random.default_rng(9))),
        wired,
    )
    view = align_face_photos(basis, wired, [photo])[0]
    assert view.asset == asset
    assert view.asset.artifact_id == "mediapipe_face_landmarker"


def test_the_default_wiring_carries_the_packaged_landmarker_pin(correspondence) -> None:
    pinned = pinned_landmarker_asset()
    assert correspondence.asset == pinned
    assert pinned.artifact_id == "mediapipe_face_landmarker"
    assert len(pinned.sha256 or "") == 64


@pytest.mark.parametrize(
    "artifact_id", ["", "unknown_detector", "mpfb2_basis", "opencv_zoo_sface\n"]
)
def test_detector_asset_refuses_an_uncanonical_artifact(artifact_id) -> None:
    with pytest.raises(ValueError, match="checkpoint artifact"):
        DetectorAsset(artifact_id, "some pin")


@pytest.mark.parametrize("version", ["", None, 20261215])
def test_detector_asset_requires_a_version(version) -> None:
    with pytest.raises(ValueError, match="version"):
        DetectorAsset("mediapipe_face_landmarker", version)


@pytest.mark.parametrize("sha", ["", "nothex", "A" * 64, "a" * 63])
def test_detector_asset_requires_a_sha256_pin_when_given_one(sha) -> None:
    with pytest.raises(ValueError, match="sha256"):
        DetectorAsset("mediapipe_face_landmarker", "pin", sha)


def test_the_declared_topology_round_trips_a_nondefault_keypoint_count() -> None:
    """A mesh-only detector is honored, not read as the 478-point default."""
    topology = DetectorTopology(keypoint_count=FACE_MESH_LANDMARKS)
    correspondence = LandmarkCorrespondence(
        np.array([0, 2, 4]), np.array([0, 1, 2]), topology=topology
    )
    assert correspondence.topology == topology
    assert correspondence.topology.landmark_shape == (FACE_MESH_LANDMARKS, 3)
    assert correspondence.detector_count == FACE_MESH_LANDMARKS
    landmarks = np.arange(FACE_MESH_LANDMARKS * 3, dtype=float).reshape(-1, 3)
    gathered = correspondence.gather(landmarks)
    assert gathered.shape == (3, 3)
    np.testing.assert_array_equal(gathered, landmarks[[0, 2, 4]])
    with pytest.raises(ValueError, match="468 rows"):
        correspondence.gather(np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3)))


def test_the_declared_topology_round_trips_a_nondefault_landmark_shape() -> None:
    """A two-coordinate detector round trips: the reader asks, it does not assume."""
    topology = DetectorTopology(point_dimensions=2)
    correspondence = LandmarkCorrespondence(
        np.array([0, 2]), np.array([0, 1]), topology=topology
    )
    assert correspondence.topology.landmark_shape == (
        MEDIAPIPE_FACE_LANDMARKER_LANDMARKS,
        2,
    )
    gathered = correspondence.gather(np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 2)))
    assert gathered.shape == (2, 2)
    with pytest.raises(ValueError, match="shape"):
        correspondence.gather(np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 3)))


def test_a_two_coordinate_detection_cannot_reach_the_pixel_lift_or_the_pose(
    basis,
) -> None:
    """The lift and the pose still need three coordinates, and say so."""
    topology = DetectorTopology(point_dimensions=2)
    correspondence = LandmarkCorrespondence(
        np.arange(0, 2 * len(basis.vertex_indices), 2),
        basis.vertex_indices,
        topology=topology,
    )
    photo = np.zeros((MEDIAPIPE_FACE_LANDMARKER_LANDMARKS, 2))
    with pytest.raises(ValueError, match="shape"):
        align_face_photos(basis, correspondence, [photo])


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, HEIGHT), (-1, HEIGHT), (True, HEIGHT), (WIDTH / 2, HEIGHT),
     (WIDTH, 0), (WIDTH, -HEIGHT), (WIDTH, False), (WIDTH, HEIGHT / 2)],
)  # fmt: skip
def test_one_bad_pixel_dimension_reports_the_same_error_either_way(
    width, height
) -> None:
    """Width or height, the reader translates a bad dimension into one refusal."""
    with pytest.raises(ValueError) as raised:
        mediapipe_points(np.zeros((1, 3)), image_width=width, image_height=height)
    assert str(raised.value).startswith(
        "image size must be a positive integer in every dimension"
    )


def test_a_single_row_detection_keeps_its_row_shape_through_the_mask() -> None:
    """The finiteness mask is one-dimensional: one row in, one (1, 3) row out."""
    observed = mediapipe_points(
        np.array([[0.5, 0.25, 0.0]]), image_width=WIDTH, image_height=HEIGHT
    )
    assert observed.shape == (1, 3)
    occluded = mediapipe_points(
        np.array([[np.nan, np.nan, np.nan]]), image_width=WIDTH, image_height=HEIGHT
    )
    assert occluded.shape == (1, 3)
    assert np.isnan(occluded).all()
    malformed = np.array([[np.inf, 0.25, 0.0]])
    with pytest.raises(ValueError, match="wholly"):
        mediapipe_points(malformed, image_width=WIDTH, image_height=HEIGHT)


@pytest.mark.parametrize("element", [2**1024, Fraction(10**400, 3)])
def test_correspondence_refuses_an_index_that_overflows_before_int64(
    element,
) -> None:
    """A magnitude past float conversion still fails as the documented ValueError."""
    with pytest.raises(ValueError, match="int64"):
        LandmarkCorrespondence([0, element], np.array([0, 1]))


def test_conversion_refusals_do_not_echo_the_raw_payload() -> None:
    """Privacy boundary: refusals name the contract and the type, never the value."""
    with pytest.raises(ValueError) as raised:
        LandmarkCorrespondence([0, "iris-secret", 4], np.array([0, 1, 2]))
    assert "iris-secret" not in str(raised.value)
    assert "str" in str(raised.value)
    with pytest.raises(ValueError) as raised:
        LandmarkCorrespondence([np.uint64(2**64 - 1), 0], np.array([0, 1]))
    assert "18446744073709551615" not in str(raised.value)
    assert "int64" in str(raised.value)
    with pytest.raises(ValueError) as raised:
        LandmarkCorrespondence([0, 2**70], np.array([0, 1]))
    assert "1180591620717411303424" not in str(raised.value)
    with pytest.raises(ValueError) as raised:
        mediapipe_points(
            [["photo-face-0.3", "0.2", "0.3"]], image_width=WIDTH, image_height=HEIGHT
        )
    assert "photo-face-0.3" not in str(raised.value)


def test_declared_asset_docstring_marks_it_a_declaration_not_a_receipt() -> None:
    """Naming says what the type is: a caller declaration, not an execution proof."""
    doc = (DetectorAsset.__doc__ or "").lower()
    assert "declar" in doc
    assert "receipt" in doc


def test_an_observed_artifact_reports_what_was_seen_even_outside_the_registry() -> None:
    """Observation is representable freedom; refusal of the odd case is the receipt's job."""
    observed = ObservedDetectorArtifact("unlisted_build", "v9", "a" * 64)
    assert observed.artifact_id == "unlisted_build"
    with pytest.raises(ValueError, match="sha256"):
        ObservedDetectorArtifact("mediapipe_face_landmarker", "v9", "nothex")
    with pytest.raises(ValueError, match="version"):
        ObservedDetectorArtifact("mediapipe_face_landmarker", "", "a" * 64)


def test_bind_detector_run_receipts_a_matching_declaration() -> None:
    declared = DetectorAsset("mediapipe_face_landmarker", "pin-1", "b" * 64)
    receipt = bind_detector_run(
        declared,
        ObservedDetectorArtifact("mediapipe_face_landmarker", "pin-1", "b" * 64),
    )
    assert isinstance(receipt, DetectorRunReceipt)
    assert receipt.declared is declared
    assert receipt.observed.sha256 == "b" * 64


def test_bind_detector_run_refuses_mismatches_without_echoing_digests() -> None:
    declared = DetectorAsset("mediapipe_face_landmarker", "pin-1", "b" * 64)
    mismatches = {
        "artifact id": ObservedDetectorArtifact("opencv_zoo_sface", "pin-1", "b" * 64),
        "version": ObservedDetectorArtifact("mediapipe_face_landmarker", "pin-2", "b" * 64),
        "digest": ObservedDetectorArtifact("mediapipe_face_landmarker", "pin-1", "c" * 64),
    }  # fmt: skip
    for field, observed in mismatches.items():
        with pytest.raises(ValueError) as raised:
            bind_detector_run(declared, observed)
        assert field in str(raised.value), (field, str(raised.value))
        assert "bbbb" not in str(raised.value)
        assert "cccc" not in str(raised.value)
    with pytest.raises(ValueError, match="pins no digest"):
        bind_detector_run(
            DetectorAsset("mediapipe_face_landmarker", "pin-1"),
            ObservedDetectorArtifact("mediapipe_face_landmarker", "pin-1", "b" * 64),
        )


def test_a_receipt_only_binds_the_two_halves_of_the_claim() -> None:
    """Types say declaration and observation are distinct: neither field is a bare string."""
    with pytest.raises(TypeError):
        DetectorRunReceipt("mediapipe_face_landmarker", "pin-1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        DetectorRunReceipt(
            DetectorAsset("mediapipe_face_landmarker", "pin-1", "b" * 64),
            ("mediapipe_face_landmarker", "pin-1", "b" * 64),
        )  # type: ignore[arg-type]


def test_the_receipt_wording_claims_no_observed_execution() -> None:
    """Forged-record guard: docs say caller-supplied agreement, never proof of a run.

    Direct construction succeeds (both halves are caller-built), so no
    wording may claim the receipt is constructable only through
    ``bind_detector_run`` or proves a detector loaded anything.
    """
    import src.shared.python.model_appearance.face_observation as module

    for doc in (
        module.__doc__,
        DetectorRunReceipt.__doc__,
        ObservedDetectorArtifact.__doc__,
        bind_detector_run.__doc__,
    ):
        text = (doc or "").lower()
        assert "constructable only" not in text
        assert "constructed only" not in text
    assert "caller-supplied" in (DetectorRunReceipt.__doc__ or "").lower()
    assert "not proof" in (DetectorRunReceipt.__doc__ or "").lower()
    declared = DetectorAsset("mediapipe_face_landmarker", "pin-1", "b" * 64)
    direct = DetectorRunReceipt(
        declared,
        ObservedDetectorArtifact("mediapipe_face_landmarker", "pin-1", "b" * 64),
    )
    assert direct.declared is declared
