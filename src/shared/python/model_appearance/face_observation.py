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

Three readers see the same detection — :func:`mediapipe_points`,
:meth:`LandmarkCorrespondence.gather` and :class:`AlignedView` — so they share
one row rule, applied once in :func:`_occlusion`: a wholly non-finite row is
occluded and comes back wholly NaN, a partly observed row is malformed and is
refused. The detector's declared topology (keypoints per frame and coordinates
per keypoint) and its declared checkpoint provenance travel with the wiring as
:class:`DetectorTopology` and :class:`DetectorAsset`; readers ask for them
instead of assuming the Face Landmarker default or re-deriving the pin later.
Both are caller declarations — what the wiring says the detector was
configured with — not receipts of what executed. :class:`DetectorRunReceipt`
records only that a declaration and caller-supplied observed metadata agree
field-for-field (see :func:`bind_detector_run`); this module observed no
detector execution, and direct construction of the receipt is possible and
proves nothing beyond that agreement.

No detector, image, checkpoint or GPL/AGPL code is imported or read. Scalar
validation uses ``isinstance`` and therefore trusts subclasses and registered
``Integral`` / ``Rational`` implementations; NumPy array conversion may invoke
caller-defined container protocols. The module validates ordinary inputs but
does not sandbox hostile objects or promise that caller methods cannot execute.
For ordinary numeric arrays and containers, contract refusals are ``ValueError``
instances naming the violated contract. Output is bitwise repeatable for fixed
inputs.

Admitted scalars. Every numeric element this module reads must be inside a
closed domain, checked by type before any conversion (see
:func:`_admitted_scalar`): a :class:`numbers.Integral` (never a ``bool``), a
:class:`numbers.Rational` whose integrality is decided on the exact value, or a
binary float whose ``float()`` is exact (``float``, ``np.float16``/``float32``/
``float64``). Anything else — ``Decimal``, an extended-precision
``np.longdouble``, an arbitrary-precision or lazily computed
:class:`numbers.Real``, a string, a bool — is refused by
:class:`ScalarDomainRefusal` with a stable code and the offending type name,
never the value and never a path. The domain is closed rather than probed
because every probe of an unknown real (``__float__``, ``__int__``, ``__eq__``)
runs caller code whose fidelity that same object controls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Rational
from typing import Any, NoReturn, Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.face_fit import FaceBasis
from src.shared.python.model_appearance.face_pose import PoseAlignment, align_view
from src.shared.python.model_appearance.face_provenance import (
    CHECKPOINT_ARTIFACTS,
    ProvenanceManifest,
    load_provenance,
)
from src.shared.python.model_appearance.geometry import Array

# Face Landmarker topology: the 468-point face mesh, then 5 iris points per eye.
FACE_MESH_LANDMARKS = 468
MEDIAPIPE_FACE_LANDMARKER_LANDMARKS = 478
IRIS_LANDMARKS = range(FACE_MESH_LANDMARKS, MEDIAPIPE_FACE_LANDMARKER_LANDMARKS)
#: Hex digits of a pinned checkpoint digest.
_SHA256_LENGTH = 64
_SHA256_DIGITS = frozenset("0123456789abcdef")
#: Widest float whose conversion to a Python float is exact (float64).
_EXACT_FLOAT_WIDENING_BYTES = 8
#: Stable code carried by every scalar-domain refusal.
SCALAR_DOMAIN_CODE = "face-observation-scalar-domain"


class ScalarDomainRefusal(ValueError):
    """A scalar outside the documented domain, named by code and type only.

    The module documents :func:`_admitted_scalar` as the closed set of scalars
    it accepts; anything else is refused by this error before any conversion.
    It carries a stable ``code`` and the offending ``type_name`` and never the
    rejected value, because these refusals cross a privacy boundary: the payload
    is a person's measurement, the diagnosis is not. A ``ValueError`` subclass,
    so the module's documented failure family is unchanged.
    """

    def __init__(self, message: str, *, code: str, type_name: str) -> None:
        self.code = code
        self.type_name = type_name
        super().__init__(message)


def _refuse_outside_domain(name: str, contract: str, type_name: str) -> NoReturn:
    """Raise the typed refusal for a scalar the documented domain does not admit."""
    raise ScalarDomainRefusal(
        f"{name} {contract}, got {type_name}; the admitted scalar domain is an "
        f"integer, an exact rational or a binary float (refused before any "
        f"conversion, code {SCALAR_DOMAIN_CODE})",
        code=SCALAR_DOMAIN_CODE,
        type_name=type_name,
    )


def _admitted_scalar(
    name: str, contract: str, element: object
) -> Integral | Rational | float | np.floating[Any]:
    """Return an admitted scalar or raise a typed domain refusal.

    Every probe of a non-Rational ``numbers.Real`` — ``__float__``, ``__int__``,
    ``__eq__`` — executes caller code this module cannot inspect, so an unknown
    real is refused by its type rather than narrowed through a conversion whose
    fidelity is asserted by the same object being tested. These ``isinstance``
    checks trust subclasses and registered ABC implementations; see the module
    boundary note. A float is admitted
    only when ``float()`` is exact for it: binary float16/32/64 yes, an
    extended-precision ``np.longdouble`` no.
    """
    if isinstance(element, (bool, np.bool_)):
        _refuse_outside_domain(name, contract, type(element).__name__)
    if isinstance(element, (Integral, Rational, float)):
        return element
    if isinstance(element, np.floating):
        if element.itemsize > _EXACT_FLOAT_WIDENING_BYTES:
            _refuse_outside_domain(name, contract, type(element).__name__)
        return element
    _refuse_outside_domain(name, contract, type(element).__name__)


def _real_elements(name: str, value: object) -> None:
    """Refuse out-of-domain elements at the trusted Python boundary.

    ``isinstance`` trusts numeric ABC registrations and subclasses, while
    ``np.asarray`` may invoke container protocols. This does not sandbox caller
    objects or guarantee that caller-defined methods cannot run.
    """
    try:
        elements = np.asarray(value, dtype=object).flat
    except ValueError as error:
        raise ValueError(
            f"{name} must be a rectangular array of real numbers"
        ) from error
    for element in elements:
        _admitted_scalar(name, "must contain real numbers", element)


def _occlusion(name: str, points: Array) -> Array:
    """The one non-finite row rule every reader of this module applies.

    A row that is non-finite in *every* component is occluded: it is returned
    wholly NaN, which is how the pose stage skips it. A row that is non-finite in
    *some* but not all components is a malformed detection, not a partial
    observation, and is refused here, so no reader can keep a row another drops.
    """
    finite: NDArray[np.bool_] = np.atleast_1d(np.isfinite(points).all(axis=1))
    occluded: NDArray[np.bool_] = np.atleast_1d(~np.isfinite(points).any(axis=1))
    if not np.all(finite | occluded):
        raise ValueError(
            f"{name} must have rows that are wholly finite or wholly non-finite "
            "(occluded), not partly observed"
        )
    return np.where(finite[:, None], points, np.nan)


def _points(name: str, value: object, dimensions: int = 3) -> Array:
    """A float (N, ``dimensions``) array, classified by :func:`_occlusion`.

    Elements are checked against the admitted scalar domain before any coercion:
    a bool where a number is expected, a string that merely looks numeric, a
    float too wide for ``float()`` to hold exactly, or a non-array container is
    refused rather than silently cast. The row rule is applied here and only
    here, so gather, :class:`AlignedView` and :func:`mediapipe_points` cannot
    disagree about what a non-finite row means.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise ValueError(
                f"{name} must be an array of real numbers, got dtype {value.dtype}"
            )
        if (
            value.dtype.kind == "f"
            and value.dtype.itemsize > _EXACT_FLOAT_WIDENING_BYTES
        ):
            _refuse_outside_domain(name, "must contain real numbers", str(value.dtype))
        out = np.array(value, dtype=float)
    else:
        _real_elements(name, value)
        try:
            out = np.array(value, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{name} must be a rectangular array of real numbers"
            ) from error
    if out.ndim != 2 or out.shape[1] != dimensions or len(out) == 0:
        raise ValueError(f"{name} must have shape (N, {dimensions}), got {out.shape}")
    return _occlusion(name, out)


def _image_size(width: object, height: object) -> tuple[int, int]:
    """Both pixel dimensions, or one refusal that does not depend on which is bad.

    A width that is zero or a height that is fractional is the same malformed
    image, so the caller reads the same sentence whichever dimension it passed.
    """
    if not (
        isinstance(width, int)
        and not isinstance(width, bool)
        and width > 0
        and isinstance(height, int)
        and not isinstance(height, bool)
        and height > 0
    ):
        raise ValueError(
            "image size must be a positive integer in every dimension, got "
            f"image_width={width!r}, image_height={height!r}"
        )
    return width, height


def mediapipe_points(
    normalized: object, *, image_width: int, image_height: int
) -> Array:
    """Face Landmarker normalized landmarks as pixel-scale (N, 3) points.

    MediaPipe reports x and y in normalized image coordinates and z at roughly
    the same scale as x with the head centre as origin, so the lift is
    ``x * image_width``, ``y * image_height``, ``z * image_width``.

    Occlusion is the module rule of :func:`_occlusion`: a wholly non-finite row
    comes back wholly NaN and a partly non-finite row is refused. A finite row
    must stay finite after the lift, so a row that overflows the float range at
    this image size is refused rather than reported as an infinite observation.
    """
    width, height = _image_size(image_width, image_height)
    points = _points("normalized landmarks", normalized)
    finite: NDArray[np.bool_] = np.atleast_1d(np.isfinite(points).all(axis=1))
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
    """A non-empty one-dimensional index array of exactly integral values.

    Values are validated against the admitted scalar domain before any coercion,
    so a mixed sequence cannot hide a non-integer behind the dtype its neighbours
    choose: a bool is refused rather than read as 0 or 1, a string is refused
    rather than parsed, and a float is read as an index only when it is exactly
    the integer it names (``2.0`` is 2, ``2.7`` is refused and never truncated).
    Integrality of a :class:`numbers.Rational` is decided on the exact value,
    never on its float image, and a real that is not rational at all — so whose
    integrality could only be probed through a conversion the caller defines —
    is refused by :class:`ScalarDomainRefusal` rather than narrowed. Every
    failure — a huge magnitude that overflows before the int64 conversion
    included — is the documented ``ValueError``, and no refusal echoes the raw
    values: a privacy-boundary diagnostic names the contract and the offending
    type, nothing more.
    Postcondition: a sealed read-only int64 copy owned by the caller's class.
    """
    try:
        values = np.asarray(value, dtype=object)
    except ValueError as error:
        raise ValueError(
            f"{name} must be a non-empty one-dimensional sequence of integers"
        ) from error
    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            f"{name} must be a non-empty one-dimensional integer array, "
            f"got shape {values.shape}"
        )
    integers: list[int] = []
    for element in values:
        scalar = _admitted_scalar(name, "must contain integers", element)
        if isinstance(scalar, Integral):
            integers.append(int(scalar))
            continue
        if isinstance(scalar, Rational):
            # Decide integrality on the exact value, never its float image:
            # Fraction(2**53 + 1, 2**53) rounds to 1.0 in binary float.
            numerator = int(scalar.numerator)
            denominator = int(scalar.denominator)
            if denominator != 1:
                if (
                    numerator > (2**63 - 1) * denominator
                    or numerator < -(2**63) * denominator
                ):
                    raise ValueError(f"{name} holds a value outside the int64 range")
                raise ValueError(
                    f"{name} must be exactly integral; refusing to truncate "
                    "a fractional element"
                )
            integers.append(numerator)
            continue
        # What is left is a binary float, so float() is exact and its image does
        # answer the finiteness and integrality questions this contract states.
        magnitude = float(scalar)
        if not math.isfinite(magnitude):
            raise ValueError(
                f"{name} must be exactly integral; a non-finite element is not an index"
            )
        if not magnitude.is_integer():
            raise ValueError(
                f"{name} must be exactly integral; refusing to truncate "
                "a fractional element"
            )
        integers.append(int(magnitude))
    try:
        sealed = np.array(integers, dtype=np.int64)
    except (OverflowError, TypeError) as error:
        raise ValueError(f"{name} holds a value outside the int64 range") from error
    sealed.flags.writeable = False
    return sealed


@dataclass(frozen=True)
class DetectorTopology:
    """What the caller declares one wired detector emits per frame.

    A declaration about the wiring, not a measurement of an executed run.
    Readers ask for it rather than assuming the Face Landmarker default: a
    detector wired at the 468 mesh keypoints, or one that reports two
    coordinates per keypoint, round trips through the wiring and is enforced by
    :meth:`LandmarkCorrespondence.gather`. The pixel lift and the pose stage
    still need three coordinates, and refuse a wider or narrower row.
    """

    keypoint_count: int = MEDIAPIPE_FACE_LANDMARKER_LANDMARKS
    point_dimensions: int = 3

    def __post_init__(self) -> None:
        for name in ("keypoint_count", "point_dimensions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    @property
    def landmark_shape(self) -> tuple[int, int]:
        """The ``(keypoints, coordinates)`` shape one detection frame has."""
        return (self.keypoint_count, self.point_dimensions)


@dataclass(frozen=True)
class DetectorAsset:
    """A caller's declaration of the canonical checkpoint a detector was built from.

    The wiring carries the declared artifact id, version pin and digest, so a
    reader knows which checkpoint the caller says produced the landmarks instead
    of re-inferring the pin later. A declaration is not an execution receipt: it
    never proves which model actually ran. :class:`DetectorRunReceipt`
    records caller-supplied metadata agreement at :func:`bind_detector_run`;
    it is not proof that any model ran.
    """

    artifact_id: str
    version: str
    sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.artifact_id, str)
            or self.artifact_id not in CHECKPOINT_ARTIFACTS
        ):
            raise ValueError(
                f"detector asset {self.artifact_id!r} is not a canonical checkpoint "
                f"artifact {sorted(CHECKPOINT_ARTIFACTS)}"
            )
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("a detector asset needs a non-empty version")
        if self.sha256 is not None and (
            not isinstance(self.sha256, str)
            or len(self.sha256) != _SHA256_LENGTH
            or not set(self.sha256) <= _SHA256_DIGITS
        ):
            raise ValueError("a detector asset sha256 must be 64 lowercase hex digits")

    @classmethod
    def from_provenance(
        cls, manifest: ProvenanceManifest, artifact_id: str
    ) -> DetectorAsset:
        """The asset id, version pin and digest the packaged manifest declares."""
        for artifact in manifest.artifacts:
            if artifact.artifact_id == artifact_id:
                return cls(artifact.artifact_id, artifact.pin, artifact.sha256)
        raise ValueError(f"provenance manifest has no artifact {artifact_id!r}")


def pinned_landmarker_asset() -> DetectorAsset:
    """The packaged manifest's declared Face Landmarker checkpoint and version pin."""
    return DetectorAsset.from_provenance(load_provenance(), "mediapipe_face_landmarker")


@dataclass(frozen=True)
class ObservedDetectorArtifact:
    """Caller-supplied metadata claiming to report an artifact a run loaded.

    The observed half of the declaration/agreement split. This module did not
    observe any run: callers fill these fields (id, version, sha256) with
    whatever they supply, and nothing here verifies that a bundle was loaded.
    An observation is free to name an artifact outside the canonical
    registry — refusing a declaration it disagrees with is the receipt's job.
    """

    artifact_id: str
    version: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("an observed artifact needs a non-empty artifact id")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("an observed artifact needs a non-empty version")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != _SHA256_LENGTH
            or not set(self.sha256) <= _SHA256_DIGITS
        ):
            raise ValueError(
                "an observed artifact needs a caller-supplied sha256, "
                "as 64 lowercase hex digits"
            )


@dataclass(frozen=True)
class DetectorRunReceipt:
    """Record that a declaration and caller-supplied observed metadata agree.

    Not proof that any execution occurred or loaded anything: both halves are
    caller-built dataclasses, direct construction is possible, and the
    agreement checked here is field-for-field only — ``observed`` must match
    every field of ``declared``, digest included. A mismatch refusal names
    the failed field and never echoes the raw ids or digests.
    """

    declared: DetectorAsset
    observed: ObservedDetectorArtifact

    def __post_init__(self) -> None:
        if not isinstance(self.declared, DetectorAsset):
            raise TypeError("declared must be a DetectorAsset")
        if not isinstance(self.observed, ObservedDetectorArtifact):
            raise TypeError("observed must be an ObservedDetectorArtifact")
        if self.declared.sha256 is None:
            raise ValueError("receipt: declared asset pins no digest to verify")
        if self.declared.artifact_id != self.observed.artifact_id:
            raise ValueError(
                "receipt: observed artifact id differs from the declaration"
            )
        if self.declared.version != self.observed.version:
            raise ValueError("receipt: observed version differs from the declaration")
        if self.declared.sha256 != self.observed.sha256:
            raise ValueError("receipt: observed digest differs from the declaration")


def bind_detector_run(
    declared: DetectorAsset, observed: ObservedDetectorArtifact
) -> DetectorRunReceipt:
    """Record agreement between a declaration and caller-supplied metadata.

    The named seam a future detector ingress should call once per detector
    construction; it performs no observation itself. Calling it (or
    constructing :class:`DetectorRunReceipt` directly) proves only that the
    two caller-built values agree field-for-field.
    """
    return DetectorRunReceipt(declared, observed)


@dataclass(frozen=True)
class LandmarkCorrespondence:
    """Per canonical basis landmark row, the Face Landmarker index observing it.

    Preconditions: a :class:`DetectorTopology` declaring the wired detector's
    keypoint count per frame (unique in-range face-mesh ``detector_indices`` below
    :data:`FACE_MESH_LANDMARKS`, never an iris row, because the canonical head has
    no eyeball vertex); ``basis_rows`` the canonical basis landmark rows this map
    was built for, unique, non-negative, in basis row order, one per detector
    index; a :class:`DetectorAsset` declaring the checkpoint and version the
    detector was built from. Both index arrays are sealed read-only copies.
    """

    detector_indices: NDArray[np.int64]
    basis_rows: NDArray[np.int64]
    topology: DetectorTopology = DetectorTopology()
    asset: DetectorAsset = field(default_factory=pinned_landmarker_asset)

    def __post_init__(self) -> None:
        if not isinstance(self.topology, DetectorTopology):
            raise TypeError("topology must be a DetectorTopology")
        if not isinstance(self.asset, DetectorAsset):
            raise TypeError("asset must be a DetectorAsset")
        count = self.topology.keypoint_count
        index = _index("correspondence indices", self.detector_indices)
        if len(np.unique(index)) != len(index):
            raise ValueError(
                f"correspondence indices must be unique, got {index.tolist()}"
            )
        if index.min() < 0 or index.max() >= count:
            raise ValueError(
                f"correspondence index {int(index.min())}..{int(index.max())} is "
                f"outside 0..{count - 1}"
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

    @property
    def detector_count(self) -> int:
        """Keypoints the wired detector declares per frame."""
        return self.topology.keypoint_count

    def gather(self, landmarks: object) -> Array:
        """The detector landmarks for this map's rows, in canonical order.

        Precondition: one ``(keypoint_count, point_dimensions)`` frame of the
        declared topology, rows wholly finite or wholly non-finite. Postcondition:
        an independent (L, point_dimensions) copy, occluded rows as NaN.
        """
        topology = self.topology
        points = _points(
            "Face Landmarker landmarks", landmarks, topology.point_dimensions
        )
        if len(points) != topology.keypoint_count:
            raise ValueError(
                f"Face Landmarker landmarks must have {topology.keypoint_count} "
                f"rows, got {len(points)}"
            )
        return points[self.detector_indices].copy()


@dataclass(frozen=True)
class AlignedView:
    """One photo's landmarks in basis row order, posed into the canonical frame.

    ``asset`` is the correspondence's declaration of the checkpoint and version
    the detector was built from; it is carried from
    :class:`LandmarkCorrespondence`, not guessed from the packaged manifest
    here. It states what the wiring declares, not — by itself — what executed;
    :class:`DetectorRunReceipt` records only caller-supplied metadata
    agreement, not an observed execution.
    """

    points: Array
    pose: PoseAlignment
    asset: DetectorAsset = field(default_factory=pinned_landmarker_asset)

    def __post_init__(self) -> None:
        points = _points("aligned view points", self.points)
        if not isinstance(self.pose, PoseAlignment):
            raise TypeError("pose must be a PoseAlignment")
        if not isinstance(self.asset, DetectorAsset):
            raise TypeError("asset must be a DetectorAsset")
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
    least one photo; every photo has the declared topology's
    ``(keypoint_count, point_dimensions)`` frame with non-finite rows occluded.
    Postconditions: one :class:`AlignedView` per photo, in photo order, carrying
    the correspondence's declared asset and version unchanged, bitwise
    repeatable for fixed inputs; the mirror, collinearity and too-few-anchor
    refusals of :func:`~face_pose.align_view` propagate unchanged.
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
        out.append(AlignedView(aligned, pose, correspondence.asset))
    return tuple(out)
