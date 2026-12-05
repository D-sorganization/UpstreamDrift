"""Shared frame contract, roll ownership, and immutable buffers (#15445)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.core.handedness import Handedness, validate_handedness
from src.shared.python.grip_spec.shaft_roll import (
    APPEARANCE_GRIP_SHAFT_AXIS,
    apply_shaft_roll,
    resolved_shaft_roll_deg,
)
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends.types import (
    HAND_SIDES,
    HandSide,
    HandVisualResult,
)

if TYPE_CHECKING:
    from src.shared.python.grip_spec.types import GripSpec

SCHEMA_VERSION = "grip-hand-frame-v1"

# Each label names the club-body-frame direction that local axis maps to, as
# ``grip_hands.grip_hand_frame`` actually builds it: column 2 is ``_GRIP_AXIS``
# (butt -> head) and ``face_square_axes`` returns the toe axis and ``-normal``.
# Pinned against that geometry, not against this tuple, by
# ``test_hand_backend_frame_conformance_15445.py`` (#16033 review, finding P2).
CANONICAL_AXES = ("+x_toe_axis", "+y_minus_face_normal", "+z_to_head")
_BASIS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

#: Triangles at or below this area (m^2) count as degenerate.
MIN_FACE_AREA_M2 = 1e-14

#: Shaft roll is a double-precision rigid rotation, so a correctly rolled mesh
#: reproduces it far below this bound. It matches the tolerance the existing
#: backend conformance suite already passes at (#15138, #16033 review).
SINGLE_APPLICATION_ATOL_M = 1e-6


def _validate_right_handed_axes(axes: tuple[str, str, str]) -> None:
    """Ensure ``axes`` is right-handed orthonormal and matches ``CANONICAL_AXES``."""
    if not isinstance(axes, tuple) or len(axes) != 3:
        raise ValueError(f"axes must be a 3-tuple, got {axes!r}")
    cols: list[NDArray[np.float64]] = []
    for label in axes:
        if (
            not isinstance(label, str)
            or len(label) < 2
            or label[0] not in "+-"
            or label[1] not in _BASIS
        ):
            raise ValueError(f"invalid axis label {label!r}")
        cols.append((1.0 if label[0] == "+" else -1.0) * np.asarray(_BASIS[label[1]]))
    if not math.isclose(float(np.linalg.det(np.column_stack(cols))), 1.0, abs_tol=1e-9):
        raise ValueError(f"frame axes must be right-handed, got {axes!r}")
    if axes != CANONICAL_AXES:
        raise ValueError(f"axes must be {CANONICAL_AXES!r}, got {axes!r}")


@dataclass(frozen=True)
class GripHandFrameSpec:
    """Canonical coordinate-frame specification for grip hand visual outputs."""

    schema_version: str = SCHEMA_VERSION
    origin: str = "grip_center_at_z0"
    axes: tuple[str, str, str] = CANONICAL_AXES
    handedness: Handedness = "right"
    units: str = "m"
    roll_ownership: str = "single_application_per_hand"

    def __post_init__(self) -> None:
        """Validate schema version, right-handed frame axes, and handedness."""
        for name, val, exp in (
            ("schema_version", self.schema_version, SCHEMA_VERSION),
            ("origin", self.origin, "grip_center_at_z0"),
            ("units", self.units, "m"),
            ("roll_ownership", self.roll_ownership, "single_application_per_hand"),
        ):
            if val != exp:
                raise ValueError(f"{name} must be {exp!r}, got {val!r}")
        _validate_right_handed_axes(self.axes)
        validate_handedness(self.handedness)


def _coerce_vertex_array(vertices: object) -> NDArray[np.float64]:
    """Validate and copy ``vertices`` as a finite ``(V, 3)`` float64 array."""
    arr = np.asarray(vertices)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"vertices must have numeric dtype, got {arr.dtype}")
    verts = np.array(arr, dtype=np.float64, copy=True)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 1:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if not np.isfinite(verts).all():
        raise ValueError("vertices contain non-finite values")
    return verts


def _coerce_face_array(faces: object, vertex_count: int) -> NDArray[np.int64]:
    """Validate and copy ``faces`` as an in-range ``(F, 3)`` int64 array."""
    arr = np.asarray(faces)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"faces must have integer dtype, got {arr.dtype}")
    tris = np.array(arr, dtype=np.int64, copy=True)
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError(f"faces must have shape (F, 3), got {tris.shape}")
    if int(tris.min()) < 0 or int(tris.max()) >= vertex_count:
        raise ValueError(f"face indices must be in [0, {vertex_count})")
    return tris


@dataclass(frozen=True)
class ImmutableRestBuffers:
    """Read-only rest-pose vertex and triangle-index buffers."""

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]

    def __post_init__(self) -> None:
        """Fail closed if buffers are malformed or still writeable."""
        raw_v, raw_f = self.vertices, self.faces
        verts = _coerce_vertex_array(raw_v)
        _coerce_face_array(raw_f, verts.shape[0])
        if raw_v.flags.writeable or raw_f.flags.writeable:
            raise ValueError("buffers must be read-only; use freeze_rest_buffers()")


def freeze_rest_buffers(vertices: ArrayLike, faces: ArrayLike) -> ImmutableRestBuffers:
    """Return read-only ``(V, 3)`` float64 and ``(F, 3)`` int64 buffer views."""
    verts = _coerce_vertex_array(vertices)
    tris = _coerce_face_array(faces, verts.shape[0])
    verts.setflags(write=False)
    tris.setflags(write=False)
    return ImmutableRestBuffers(vertices=verts, faces=tris)


@dataclass(frozen=True)
class MeshIntegrityReport:
    """Structured mesh integrity verification output.

    Every field is a property of the *geometry*: winding orientation,
    degenerate faces and outward-facing normals. None of them can identify
    which anatomical hand a mesh represents, because this repo builds a left
    hand by mirroring and rewinding (``myohand.mirror_y_vertices``,
    ``mujoco_extract.py`` ``flip_winding``), which leaves signed volume and
    centroid-to-face-dot unchanged. The subject's handedness is therefore
    carried by :attr:`GripHandFrameSpec.handedness` and checked against the
    posed mesh by :func:`verify_roll_ownership`, never inferred here.
    """

    is_valid: bool
    vertex_count: int
    face_count: int
    degenerate_face_count: int
    signed_volume: float
    mean_outward_dot: float
    violations: tuple[str, ...] = ()


def _face_cross(
    verts: NDArray[np.float64], tris: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Per-face edge cross product; half its norm is the face area."""
    tri = verts[tris]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.asarray(cross, dtype=np.float64)


def _compute_mesh_metrics(
    verts: NDArray[np.float64], tris: NDArray[np.int64], min_area_m2: float
) -> tuple[int, float, float]:
    """Compute degenerate face count, signed volume, and mean outward alignment."""
    tri = verts[tris]
    cross = _face_cross(verts, tris)
    norms = np.linalg.norm(cross, axis=1)
    degen = int((0.5 * norms <= min_area_m2).sum())
    vol = float(
        np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    )
    unit_n = cross / np.maximum(norms[:, None], 1e-30)
    dots = np.einsum("ij,ij->i", tri.mean(axis=1) - verts.mean(axis=0), unit_n)
    return degen, vol, float(dots.mean())


def validate_mesh_integrity(
    vertices: object,
    faces: object,
    *,
    min_outward_dot: float = 0.0,
    min_face_area_m2: float = MIN_FACE_AREA_M2,
    max_degenerate_faces: int = 0,
    raise_on_error: bool = False,
) -> MeshIntegrityReport:
    """Verify finiteness, valid indices, non-degenerate faces, and outward normals.

    Deliberately takes no handedness argument: mirroring and rewinding a mesh
    leaves both ``signed_volume`` and ``mean_outward_dot`` unchanged, so no
    geometry quantity here can confirm which anatomical hand a mesh is. The
    subject handedness travels with the frame spec instead.

    Relation to ``qa.py::skinning_defects``: that helper audits skinning
    quality — it needs a ``rest_asset`` and bone transforms, and its
    ``flipped`` count flags crease faces folded into a flexed joint, which
    uncorrected skinned poses legitimately produce (pinned > 0 by
    ``test_correctives_unfold_the_webs_and_seat_the_palm_pad``). This
    validator is instead domain-free well-formedness for *every* backend's
    posed triangle soup — capsule and procedural results carry no rest
    asset, so delegating here would fail closed on valid output. Skinned
    backends get both audits, and they answer different questions.
    """
    if (
        not math.isfinite(min_outward_dot)
        or min_face_area_m2 < 0.0
        or max_degenerate_faces < 0
    ):
        raise ValueError("mesh thresholds must be finite and non-negative")
    violations: list[str] = []
    verts: NDArray[np.float64] | None = None
    tris: NDArray[np.int64] | None = None
    try:
        verts = _coerce_vertex_array(vertices)
        tris = _coerce_face_array(faces, verts.shape[0])
    except ValueError as exc:
        violations.append(str(exc))
    degen, vol, mean_dot = 0, 0.0, 0.0
    if verts is not None and tris is not None:
        degen, vol, mean_dot = _compute_mesh_metrics(verts, tris, min_face_area_m2)
        if degen > max_degenerate_faces:
            violations.append(f"degenerate faces {degen} > {max_degenerate_faces}")
        if vol <= 0.0:
            violations.append(f"non-positive signed volume {vol:.6e}")
        if mean_dot <= min_outward_dot:
            violations.append(f"outward normal dot {mean_dot:.6e} <= {min_outward_dot}")
    report = MeshIntegrityReport(
        is_valid=not violations,
        vertex_count=0 if verts is None else int(verts.shape[0]),
        face_count=0 if tris is None else int(tris.shape[0]),
        degenerate_face_count=degen,
        signed_volume=vol,
        mean_outward_dot=mean_dot,
        violations=tuple(violations),
    )
    if raise_on_error and not report.is_valid:
        raise ValueError("; ".join(report.violations))
    return report


def drop_degenerate_faces(
    vertices: ArrayLike, faces: ArrayLike, *, min_face_area_m2: float = MIN_FACE_AREA_M2
) -> NDArray[np.int64]:
    """Return ``faces`` without the triangles ``validate_mesh_integrity`` rejects.

    For imported triangle soups (e.g. Menagerie STL assets) whose zero-area
    slivers carry no visible surface. Postcondition: every kept face has area
    above ``min_face_area_m2`` and the kept faces keep their original order.
    """
    verts = _coerce_vertex_array(vertices)
    tris = _coerce_face_array(faces, verts.shape[0])
    area = 0.5 * np.linalg.norm(_face_cross(verts, tris), axis=1)
    return tris[area > min_face_area_m2]


def assert_single_application_shaft_roll(
    verts_zero: ArrayLike,
    verts_rolled: ArrayLike,
    roll_deg: float,
    *,
    atol: float = SINGLE_APPLICATION_ATOL_M,
) -> None:
    """Verify ``verts_rolled`` matches a single rigid z-rotation by ``roll_deg``."""
    if not math.isfinite(roll_deg) or not math.isfinite(atol) or atol <= 0.0:
        raise ValueError("roll_deg must be finite and atol must be positive finite")
    v0, v1 = _coerce_vertex_array(verts_zero), _coerce_vertex_array(verts_rolled)
    if v0.shape != v1.shape:
        raise ValueError(f"vertex shape mismatch: {v0.shape} vs {v1.shape}")
    rot1 = apply_shaft_roll(np.eye(3), APPEARANCE_GRIP_SHAFT_AXIS, float(roll_deg))
    expected = v0 @ rot1[:3, :3].T
    if np.allclose(v1, expected, atol=atol, rtol=0.0):
        return
    err = float(np.max(np.abs(v1 - expected)))
    if abs(roll_deg) > 1e-9:
        rot2 = apply_shaft_roll(np.eye(3), APPEARANCE_GRIP_SHAFT_AXIS, 2.0 * roll_deg)
        if np.allclose(v1, v0 @ rot2[:3, :3].T, atol=atol, rtol=0.0):
            raise AssertionError(
                f"shaft roll double-applied (2 * {roll_deg} deg): err={err:.6e}"
            )
    raise AssertionError(f"shaft roll mismatch ({roll_deg} deg): err={err:.6e}")


def build_backend_frame_contract(
    backend_name: str, result: HandVisualResult, *, handedness: Handedness = "right"
) -> GripHandFrameSpec:
    """Validate ``result`` against the frame contract and return its spec."""
    if not isinstance(backend_name, str) or not backend_name.strip():
        raise ValueError("backend_name must be a non-empty string")
    if not isinstance(result, HandVisualResult):
        raise ValueError(
            f"result must be HandVisualResult, got {type(result).__name__}"
        )
    if result.backend != backend_name or result.side not in HAND_SIDES:
        raise ValueError(
            f"invalid backend/side on HandVisualResult: {result.backend!r}"
        )
    mesh = result.mesh
    if not isinstance(mesh, Mesh):
        raise ValueError("result.mesh must be Mesh")
    resolved = validate_handedness(handedness)
    report = validate_mesh_integrity(mesh.vertices, mesh.faces, raise_on_error=True)
    normals = result.vertex_normals
    if normals is not None:
        arr = np.asarray(normals, dtype=np.float64)
        if arr.shape != (report.vertex_count, 3) or not np.isfinite(arr).all():
            raise ValueError("result.vertex_normals must be finite with shape (V, 3)")
    return GripHandFrameSpec(handedness=resolved)


def verify_roll_ownership(
    spec: GripHandFrameSpec,
    grip_spec: GripSpec,
    side: HandSide,
    rest_vertices: ArrayLike,
    rolled_vertices: ArrayLike,
    *,
    atol: float = SINGLE_APPLICATION_ATOL_M,
) -> None:
    """Bind ``spec`` to the geometry that ``grip_spec`` actually produced.

    Precondition: ``grip_spec`` is the spec the backend posed this hand with and
    ``rest_vertices`` is that hand's mesh before the shaft roll was applied.

    The declared handedness selects the roll sign — ``shaft_roll`` mirrors it for
    left-handed golfers, and :func:`resolved_shaft_roll_deg` stays the single
    authority for that rule, which this function does not restate. A contract
    naming the other hand therefore changes the verdict instead of being echoed
    back, which is what ``grip-hand-frame-v1`` claims when it pins
    ``roll_ownership`` to one application per hand (#16033 review, finding 1).
    """
    if side not in HAND_SIDES:
        raise ValueError(f"side must be one of {HAND_SIDES}, got {side!r}")
    if spec.handedness != grip_spec.handedness:
        raise ValueError(
            f"frame contract declares {spec.handedness!r} handedness but the mesh "
            f"was posed as {grip_spec.handedness!r}"
        )
    assert_single_application_shaft_roll(
        rest_vertices,
        rolled_vertices,
        resolved_shaft_roll_deg(grip_spec, side),
        atol=atol,
    )


def gate_hand_visual(
    result: HandVisualResult, grip_spec: GripSpec, rest_vertices: ArrayLike
) -> GripHandFrameSpec:
    """Refuse to ship ``result`` unless it satisfies ``grip-hand-frame-v1``.

    The one shipping seam every registered backend calls on its own output, so
    the contract is enforced at build time rather than only by the conformance
    suite. Precondition: ``rest_vertices`` is ``result``'s mesh before the shaft
    roll, computed independently of the rolled mesh. Postcondition: the returned
    spec declares ``grip_spec.handedness``; a mesh failing integrity raises
    ``ValueError`` and a roll that is missing, wrong or doubled raises
    ``AssertionError``.
    """
    spec = build_backend_frame_contract(
        result.backend, result, handedness=grip_spec.handedness
    )
    verify_roll_ownership(
        spec, grip_spec, result.side, rest_vertices, result.mesh.vertices
    )
    return spec


__all__ = [
    "GripHandFrameSpec",
    "ImmutableRestBuffers",
    "MeshIntegrityReport",
    "SCHEMA_VERSION",
    "SINGLE_APPLICATION_ATOL_M",
    "assert_single_application_shaft_roll",
    "build_backend_frame_contract",
    "drop_degenerate_faces",
    "freeze_rest_buffers",
    "gate_hand_visual",
    "validate_mesh_integrity",
    "verify_roll_ownership",
]
