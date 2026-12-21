"""Face Landmarker observation contract for the canonical head (#16719).

NecroMatcher Phase 1: a photo reaches the fit through three stages. The
detector reports :data:`MEDIAPIPE_FACE_LANDMARKER_LANDMARKS` landmarks in
normalized image coordinates; :func:`mediapipe_points` lifts them to a pixel
frame; :class:`LandmarkCorrespondence` names which detector landmark observes
each canonical basis row; :func:`align_face_photos` gathers those rows and
hands each photo to :func:`~face_pose.align_view`. The result is exactly what
:func:`~face_fit.fit_face_identity` expects.

The correspondence is caller-supplied and validated, because a detector index
means a vertex on the canonical CC0 head only through the asset's own landmark
placement; there is no universal table to invent here. Two facts bound it: the
Face Landmarker's first :data:`FACE_MESH_LANDMARKS` indices are the face mesh,
and indices :data:`FACE_MESH_LANDMARKS` .. 477 are the ten iris points, which
have no eyeball vertex on the canonical skin to bind to. A map naming an iris
row is refused rather than fitted to an unrelated skin vertex.

No detector, image, checkpoint or GPL/AGPL code is imported or read: the
caller's arrays are numeric observations, and every failure is a ``ValueError``
naming the contract it broke. Output is bitwise repeatable for fixed inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.face_fit import FaceBasis
from src.shared.python.model_appearance.face_pose import PoseAlignment, align_view
from src.shared.python.model_appearance.geometry import Array

# Face Landmarker topology: the 468-point face mesh, then 5 iris points per eye.
FACE_MESH_LANDMARKS = 468
MEDIAPIPE_FACE_LANDMARKER_LANDMARKS = 478
IRIS_LANDMARKS = range(FACE_MESH_LANDMARKS, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS)


def _real_elements(name: str, value: object) -> None:
    """Refuse bools, strings and other non-real elements before any coercion."""
    try:
        elements = np.asarray(value, dtype=object).flat
    except ValueError as error:
        raise ValueError(
            f"{name} must be a rectangular array of real numbers"
        ) from error
    for element in elements:
        if isinstance(element, (bool, np.bool_)) or not isinstance(element, Real):
            raise ValueError(
                f"{name} must contain real numbers, got "
                f"{type(element).__name__} {element!r}"
            )


def _points(name: str, value: object) -> Array:
    """A float (N, 3) array; non-finite rows are allowed and mean occluded.

    Element types are validated before any coercion: a bool where a number is
    expected, a string that merely looks numeric, or a non-array container is
    refused rather than silently cast.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise ValueError(
                f"{name} must be an array of real numbers, got dtype {value.dtype}"
            )
        out = np.array(value, dtype=float)
    else:
        _real_elements(name, value)
        try:
            out = np.array(value, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{name} must be a rectangular array of real numbers"
            ) from error
    if out.ndim != 2 or out.shape[1] != 3 or len(out) == 0:
        raise ValueError(f"{name} must have shape (N, 3), got {out.shape}")
    return out


def _pixels(value: object, name: str) -> int:
    """A positive pixel count (bools and floats rejected)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def mediapipe_points(
    normalized: object, *, image_width: int, image_height: int
) -> Array:
    """Face Landmarker normalized landmarks as pixel-scale (N, 3) points.

    MediaPipe reports x and y in normalized image coordinates and z at roughly
    the same scale as x with the head centre as origin, so the lift is
    ``x * image_width``, ``y * image_height``, ``z * image_width``.

    Occlusion policy: a landmark row whose every component is non-finite is
    occluded; it is returned wholly NaN and never as an observed coordinate. A
    row that is only partly non-finite is a malformed detection and is refused.
    A finite row must stay finite after the lift, so a row that overflows the
    float range at this image size is refused rather than reported as an
    infinite observation.
    """
    width = _pixels(image_width, "image_width")
    height = _pixels(image_height, "image_height")
    points = _points("normalized landmarks", normalized)
    finite = np.isfinite(points).all(axis=1)
    occluded = ~np.isfinite(points).any(axis=1)
    if not np.all(finite | occluded):
        raise ValueError(
            "a landmark row must be wholly finite or wholly non-finite "
            "(occluded), not partly observed"
        )
    lifted = np.full_like(points, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        lifted[finite] = points[finite] * np.array([width, height, width], dtype=float)
    if not np.isfinite(lifted[finite]).all():
        raise ValueError(
            f"a finite landmark overflows the float range when lifted to "
            f"{width}x{height} pixels; refusing to report it as observed"
        )
    return lifted


def _index(name: str, value: object) -> NDArray[np.int64]:
    """A non-empty one-dimensional integer index array, as a sealed copy."""
    index = np.asarray(value)
    if index.ndim != 1 or index.size == 0:
        raise ValueError(
            f"{name} must be a non-empty one-dimensional integer array, "
            f"got shape {index.shape}"
        )
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError(f"{name} must be an integer array, got dtype {index.dtype}")
    sealed = np.array(index, dtype=np.int64)
    sealed.flags.writeable = False
    return sealed


@dataclass(frozen=True)
class LandmarkCorrespondence:
    """Per canonical basis landmark row, the Face Landmarker index observing it.

    Preconditions: a positive integer ``detector_count``; unique in-range
    face-mesh ``detector_indices`` (below :data:`FACE_MESH_LANDMARKS`), never an
    iris row, because the canonical head has no eyeball vertex; ``basis_rows``
    the canonical basis landmark rows this map was built for, unique,
    non-negative, in basis row order, one per detector index. Both index arrays
    are sealed read-only copies.
    """

    detector_indices: NDArray[np.int64]
    basis_rows: NDArray[np.int64]
    detector_count: int = MEDIAPIPE_FACE_LANDMARKER_LANDMARKS

    def __post_init__(self) -> None:
        if (
            isinstance(self.detector_count, bool)
            or not isinstance(self.detector_count, int)
            or self.detector_count <= 0
        ):
            raise ValueError(
                f"detector_count must be a positive integer, got {self.detector_count!r}"
            )
        index = _index("correspondence indices", self.detector_indices)
        if len(np.unique(index)) != len(index):
            raise ValueError(
                f"correspondence indices must be unique, got {index.tolist()}"
            )
        if index.min() < 0 or index.max() >= self.detector_count:
            raise ValueError(
                f"correspondence index {int(index.min())}..{int(index.max())} is "
                f"outside 0..{self.detector_count - 1}"
            )
        iris = index[index >= FACE_MESH_LANDMARKS]
        if iris.size:
            raise ValueError(
                f"correspondence index {int(iris.min())} is an iris landmark "
                f"({FACE_MESH_LANDMARKS}..{MEDIAPIPE_FACE_LANDMARKER_LANDMARKS - 1}); "
                "the canonical head has no eyeball vertex to bind it to"
            )
        rows = _index("correspondence basis rows", self.basis_rows)
        if len(np.unique(rows)) != len(rows):
            raise ValueError(
                f"correspondence basis rows must be unique, got {rows.tolist()}"
            )
        if np.any(rows < 0):
            raise ValueError(
                "correspondence basis rows must be non-negative, got "
                f"{rows[rows < 0].tolist()}"
            )
        if len(rows) != len(index):
            raise ValueError(
                "correspondence needs one detector index per basis row, got "
                f"{len(index)} indices for {len(rows)} rows"
            )
        object.__setattr__(self, "detector_indices", index)
        object.__setattr__(self, "basis_rows", rows)

    def gather(self, landmarks: object) -> Array:
        """The detector landmarks for this map's rows, in canonical order.

        Precondition: one (N, 3) row per detector landmark. Postcondition: an
        independent (L, 3) copy, non-finite rows preserved as occluded.
        """
        points = _points("Face Landmarker landmarks", landmarks)
        if len(points) != self.detector_count:
            raise ValueError(
                f"Face Landmarker landmarks must have {self.detector_count} rows, "
                f"got {len(points)}"
            )
        return points[self.detector_indices].copy()


@dataclass(frozen=True)
class AlignedView:
    """One photo's landmarks in basis row order, posed into the canonical frame."""

    points: Array
    pose: PoseAlignment

    def __post_init__(self) -> None:
        points = _points("aligned view points", self.points)
        if not isinstance(self.pose, PoseAlignment):
            raise TypeError("pose must be a PoseAlignment")
        anchors = self.pose.anchor_rows
        if len(anchors) and anchors.max() >= len(points):
            raise ValueError("pose anchor rows index past the aligned view")
        object.__setattr__(self, "points", points)


def align_face_photos(
    basis: FaceBasis,
    correspondence: LandmarkCorrespondence,
    photos: Sequence[object],
) -> tuple[AlignedView, ...]:
    """Gather each photo's mapped landmarks and pose-align it into the canonical frame.

    Preconditions: ``correspondence`` maps one Face Landmarker index per basis
    landmark row, pinned to exactly this basis's rows in basis row order; at
    least one photo; every photo has ``detector_count`` (N, 3) rows with
    non-finite rows occluded. Postconditions: one :class:`AlignedView` per
    photo, in photo order, bitwise repeatable for fixed inputs; the mirror,
    collinearity and too-few-anchor refusals of :func:`~face_pose.align_view`
    propagate unchanged.
    """
    if not isinstance(correspondence, LandmarkCorrespondence):
        raise TypeError("correspondence must be a LandmarkCorrespondence")
    expected = basis.vertex_indices
    pinned = correspondence.basis_rows
    if len(pinned) != len(expected):
        raise ValueError(
            f"correspondence maps {len(pinned)} canonical rows, "
            f"the basis has {len(expected)}"
        )
    if not np.array_equal(pinned, expected):
        if np.array_equal(np.sort(pinned), np.sort(expected)):
            raise ValueError(
                "correspondence rows are out of basis order: row i of the map "
                "must be basis row i"
            )
        raise ValueError(
            "correspondence was pinned to different basis rows than this basis"
        )
    batch = tuple(photos)
    if not batch:
        raise ValueError("a face alignment needs at least one photo")
    out = []
    for photo in batch:
        aligned, pose = align_view(basis, correspondence.gather(photo))
        out.append(AlignedView(aligned, pose))
    return tuple(out)
