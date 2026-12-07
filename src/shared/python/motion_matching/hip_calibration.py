"""Functional hip-joint calibration of a full-body specification from the capture.

The Rajagopal lower limbs are attached to the native pelvis (the ``Hip``
frame on the LowerTorso body) by a rigid pelvis alignment. When that
alignment is wrong the legs hang from the wrong points and no marker fit can
recover. This module estimates each hip joint centre functionally: the knee
marker of a leg moves on a sphere about the hip centre when expressed in the
pelvis frame (the pelvis pose per frame comes from the qualified waist marker
offsets), so a linear sphere fit gives the centre and the radius. The
anatomical pelvis axes follow from the two centres (right axis) and the pelvis
frame's superior direction (up), and the hip joints of a specification are rewritten so
that they sit at the functional centres with those axes. Everything else in
the document is untouched; the result is a new document with its own hash.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.marker_calibration import (
    rigid_pose_from_markers,
)

Array: TypeAlias = NDArray[np.float64]

_ALIGNMENT_AGREEMENT_TOL = 1.0e-6


@dataclass(frozen=True)
class SphereFit:
    """Least-squares sphere through a point cloud."""

    centre: tuple[float, float, float]
    radius_m: float
    residual_sd_m: float
    points: int


def fit_sphere(points: Array) -> SphereFit:
    """Algebraic least-squares sphere fit. Precondition: >= 4 finite points."""
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or x.shape[0] < 4 or not np.isfinite(x).all():
        raise ValueError("Sphere fit needs at least four finite 3-D points")
    design = np.column_stack([2.0 * x, np.ones(x.shape[0])])
    solution = np.linalg.lstsq(design, np.sum(x * x, axis=1), rcond=None)[0]
    centre = solution[:3]
    radius = float(np.sqrt(max(solution[3] + centre @ centre, 0.0)))
    diff = x - centre
    distances = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    return SphereFit(
        (float(centre[0]), float(centre[1]), float(centre[2])),
        radius,
        float(np.std(distances)),
        int(x.shape[0]),
    )


@dataclass(frozen=True)
class HipCalibration:
    """Functional hip centres in the pelvis (``Hip``) frame and the pelvis axes."""

    centre_r: tuple[float, float, float]
    centre_l: tuple[float, float, float]
    radius_r_m: float
    radius_l_m: float
    residual_sd_r_m: float
    residual_sd_l_m: float
    frames: int
    pelvis_axes: tuple[tuple[float, float, float], ...]  # columns: forward, up, right
    waist_fit_max_residual_m: float


@dataclass(frozen=True)
class HipRotationZero:
    """Zero-twist rotation angle offsets in degrees for right and left hips."""

    offset_r_deg: float
    offset_l_deg: float

    @property
    def r(self) -> float:
        """Right-hip zero twist (deg)."""
        return self.offset_r_deg

    @property
    def l(self) -> float:  # noqa: E743
        """Left-hip zero twist (deg)."""
        return self.offset_l_deg

    def __getitem__(self, key: str) -> float:
        if key == "r":
            return self.offset_r_deg
        if key == "l":
            return self.offset_l_deg
        raise KeyError(f"Invalid side {key!r}; expected 'r' or 'l'")

    def __iter__(self):
        yield self.offset_r_deg
        yield self.offset_l_deg

    def to_dict(self) -> dict[str, float]:
        """The offsets keyed by side (``r``, ``l``)."""
        return {"r": self.offset_r_deg, "l": self.offset_l_deg}


# Where hip_rotation = 0 sits (#12042). ``capture``: the measured address thigh
# twist, the setting of the canonical receipts (ill-conditioned with lateral-only
# knee/ankle markers and a nearly straight lead knee). ``neutral``: 0/0, the
# femur frame aligned with the calibrated pelvis frame, so the +-40 deg
# hip_rotation bound is anatomical rather than shifted by the estimate.
HIP_ZERO_TWIST_MODES: tuple[str, ...] = ("capture", "neutral")
DEFAULT_HIP_ZERO_TWIST = "capture"


def select_hip_zero_twist(mode: str, measured: HipRotationZero) -> HipRotationZero:
    """Return the zero-twist offsets to apply for ``mode``.

    Preconditions: ``measured`` is a ``HipRotationZero``; ``mode`` is one of
    ``HIP_ZERO_TWIST_MODES``.
    Postconditions: ``capture`` returns ``measured`` unchanged; ``neutral``
    returns zero offsets for both hips.
    Raises ``TypeError`` for a bad ``measured`` and ``ValueError`` for an
    unknown mode.
    """
    if not isinstance(measured, HipRotationZero):
        raise TypeError(
            f"measured must be a HipRotationZero, got {type(measured).__name__}"
        )
    if mode == "capture":
        return measured
    if mode == "neutral":
        return HipRotationZero(offset_r_deg=0.0, offset_l_deg=0.0)
    raise ValueError(
        f"Unknown hip zero-twist mode {mode!r}; valid modes: "
        f"{', '.join(HIP_ZERO_TWIST_MODES)}"
    )


@dataclass(frozen=True)
class PelvisFrameTracks:
    """Marker tracks expressed in the pelvis frame, with the waist fit residuals.

    ``max_abs_m`` is the largest absolute Cartesian component of the waist
    rigid-fit residual (the statistic ``waist_fit_max_residual_m`` reports) and
    ``rms_m`` the root mean square over all residual components.
    """

    tracks: tuple[Array, ...]
    max_abs_m: float
    rms_m: float
    waist_frames: int


def pelvis_frame_tracks(
    points: Array,
    valid: NDArray[Any],
    labels: Sequence[str],
    waist_offsets: Mapping[str, Sequence[float]],
    track_labels: Sequence[str],
) -> PelvisFrameTracks:
    """Express ``track_labels`` markers in the pelvis frame of each frame.

    The pelvis pose per frame is the rigid fit of ``waist_offsets`` to the
    captured waist markers (frames with an incomplete waist are skipped).
    Preconditions: points (frames, markers, 3) with matching validity, at
    least three waist labels present, every track label a capture label, at
    least four frames with a complete pelvis and each track marker (``ValueError``
    otherwise). Postcondition: ``tracks[k]`` is (n_k, 3) in the pelvis frame.
    """
    pts = np.asarray(points, dtype=float)
    mask = np.asarray(valid, dtype=bool)
    labels = tuple(labels)
    if pts.ndim != 3 or pts.shape[2] != 3 or mask.shape != pts.shape[:2]:
        raise ValueError("Points must be (frames, markers, 3) with matching validity")
    waist = [label for label in waist_offsets if label in labels]
    if len(waist) < 3:
        raise ValueError("At least three waist markers with offsets are required")
    if any(label not in labels for label in track_labels):
        raise ValueError("Both knee labels must be capture labels")
    waist_cols = [labels.index(label) for label in waist]
    offsets = np.asarray([waist_offsets[label] for label in waist], dtype=float)
    cols = [labels.index(label) for label in track_labels]
    local: list[list[Array]] = [[] for _ in cols]
    residual = 0.0
    sum_sq, count, waist_frames = 0.0, 0, 0
    for f in range(pts.shape[0]):
        if not mask[f, waist_cols].all():
            continue
        rotation, translation = rigid_pose_from_markers(offsets, pts[f, waist_cols])
        err = offsets @ rotation.T + translation - pts[f, waist_cols]
        residual = max(residual, float(np.abs(err).max()))
        sum_sq += float(np.sum(err * err))
        count += err.size
        waist_frames += 1
        for side, col in enumerate(cols):
            if mask[f, col]:
                local[side].append(rotation.T @ (pts[f, col] - translation))
    if min(len(t) for t in local) < 4:
        raise ValueError("Too few frames with a complete pelvis and knee marker")
    return PelvisFrameTracks(
        tuple(np.array(t) for t in local),
        residual,
        float(np.sqrt(sum_sq / count)),
        waist_frames,
    )


def functional_hip_calibration(
    points: Array,
    valid: NDArray[Any],
    labels: Sequence[str],
    waist_offsets: Mapping[str, Sequence[float]],
    *,
    knee_labels: tuple[str, str] = ("RKneeOut", "LKneeOut"),
    superior_axis: Sequence[float] = (0.0, 0.0, 1.0),
) -> HipCalibration:
    """Estimate both hip centres and the anatomical pelvis axes in the pelvis frame.

    ``waist_offsets`` are the qualified offsets of the waist markers in the
    pelvis frame; the pelvis pose per frame is the rigid fit of those offsets
    to the captured waist markers. ``superior_axis`` is the pelvis frame's own
    up direction (the native Hip frame carries the spine along +z); the
    anatomical up axis is that direction made orthogonal to the hip-to-hip
    line, and forward completes the right-handed (forward, up, right) triad.
    Preconditions: points (frames, markers, 3) with validity, at least three
    waist labels present, both knee labels present, at least four frames with
    a complete pelvis and knee, a finite nonzero superior axis not parallel to
    the hip line. Postcondition: ``pelvis_axes`` is a proper rotation (columns
    forward, up, right in the pelvis frame) and the right axis points from
    the left to the right hip centre.
    """
    tracks = pelvis_frame_tracks(points, valid, labels, waist_offsets, knee_labels)
    local = [tracks.tracks[0], tracks.tracks[1]]
    residual = tracks.max_abs_m
    fit_r, fit_l = fit_sphere(local[0]), fit_sphere(local[1])
    c_r, c_l = np.array(fit_r.centre), np.array(fit_l.centre)
    right = c_r - c_l
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("Hip centres coincide")
    right /= np.linalg.norm(right)
    up_raw = np.asarray(superior_axis, dtype=float)
    if up_raw.shape != (3,) or not np.isfinite(up_raw).all():
        raise ValueError("Superior axis must be a finite 3-vector")
    up = up_raw - (up_raw @ right) * right
    if np.linalg.norm(up) < 1e-6:
        raise ValueError("Superior axis must not be parallel to the hip line")
    up /= np.linalg.norm(up)
    forward = np.cross(up, right)
    axes = np.column_stack([forward, up, right])
    return HipCalibration(
        centre_r=fit_r.centre,
        centre_l=fit_l.centre,
        radius_r_m=fit_r.radius_m,
        radius_l_m=fit_l.radius_m,
        residual_sd_r_m=fit_r.residual_sd_m,
        residual_sd_l_m=fit_l.residual_sd_m,
        frames=min(fit_r.points, fit_l.points),
        pelvis_axes=(
            (float(axes[0, 0]), float(axes[1, 0]), float(axes[2, 0])),
            (float(axes[0, 1]), float(axes[1, 1]), float(axes[2, 1])),
            (float(axes[0, 2]), float(axes[1, 2]), float(axes[2, 2])),
        ),
        waist_fit_max_residual_m=residual,
    )


#: Distance of the lateral knee (epicondyle) and ankle (malleolus) markers from
#: the femur and tibia long axes, from the ``LEG_SEEDS`` attachments in
#: ``pipeline/constants.py`` (a unit test keeps the two in step).
KNEE_OUT_LATERAL_M: float = 0.06
ANKLE_OUT_LATERAL_M: float = float(np.hypot(0.01, 0.055))
LATERAL_SEEDS_M: tuple[float, float] = (KNEE_OUT_LATERAL_M, ANKLE_OUT_LATERAL_M)
_AXIS_ITERATIONS = 50
_MIN_FLEXION_SIN = 1.0e-3


def knee_flexion_axis(
    hip: Sequence[float],
    knee_out: Sequence[float],
    ankle_out: Sequence[float],
    *,
    side: int,
    lateral: tuple[float, float] = LATERAL_SEEDS_M,
) -> Array:
    """Unit knee flexion axis, pointing to the leg's lateral side (#11737).

    The flexion plane holds the hip, knee and ankle *centres*. The lateral
    markers sit ``lateral`` metres outside the knee and ankle centres along
    this axis, so the plane through the hip centre and the two markers is
    tilted (about 25 degrees at 20 degrees of knee flexion). The axis is found
    by fixed-point iteration: move the markers medially along the current
    estimate and refit the plane. ``side`` 0 is the right leg, 1 the left.
    Raises ``ValueError`` for a leg too straight to define the plane.
    """
    if side not in (0, 1):
        raise ValueError("side must be 0 (right) or 1 (left)")
    w_knee, w_ankle = (float(v) for v in lateral)
    if not (np.isfinite(w_knee) and np.isfinite(w_ankle)) or min(w_knee, w_ankle) < 0:
        raise ValueError("lateral offsets must be finite and nonnegative")
    h, k0, a0 = (np.asarray(p, dtype=float) for p in (hip, knee_out, ankle_out))
    k, a = k0, a0
    axis = np.zeros(3)
    for _ in range(_AXIS_ITERATIONS):
        thigh, shank = k - h, a - k
        normal = np.cross(shank, thigh) if side == 0 else np.cross(thigh, shank)
        size = float(np.linalg.norm(normal))
        if size <= _MIN_FLEXION_SIN * np.linalg.norm(thigh) * np.linalg.norm(shank):
            raise ValueError("knee flexion too small to define the flexion plane")
        new_axis = normal / size
        if float(np.linalg.norm(new_axis - axis)) < 1.0e-12:
            break
        axis = new_axis
        k, a = k0 - w_knee * axis, a0 - w_ankle * axis
    return new_axis


@dataclass(frozen=True)
class HipRotationZeroOptions:
    """Marker labels and frame window for :func:`hip_rotation_zero`.

    Each label pair is (right, left). ``superior_axis`` is only used when no
    calibration is supplied (see :func:`functional_hip_calibration`);
    ``max_frames`` limits the estimate to the leading frames (nonpositive: all).
    Raises ``ValueError`` for a label pair that is not two strings.
    """

    knee_out_labels: tuple[str, str] = ("RKneeOut", "LKneeOut")
    knee_in_labels: tuple[str, str] = ("RKneeIn", "LKneeIn")
    ankle_out_labels: tuple[str, str] = ("RAnkleOut", "LAnkleOut")
    superior_axis: Sequence[float] = (0.0, 0.0, 1.0)
    max_frames: int = 24

    def __post_init__(self) -> None:
        for name in ("knee_out_labels", "knee_in_labels", "ankle_out_labels"):
            pair = getattr(self, name)
            if len(pair) != 2 or not all(isinstance(label, str) for label in pair):
                raise ValueError(f"{name} must be a (right, left) pair of labels")


@dataclass(frozen=True)
class _TwistColumns:
    """Capture columns of the waist and the per-side twist markers."""

    waist: list[int]
    knee_out: list[int]
    knee_in: list[int] | None
    ankle_out: list[int] | None


@dataclass(frozen=True)
class _TwistGeometry:
    """Pelvis-frame quantities shared by every frame of the twist estimate."""

    axes_t: Array
    centres: tuple[Array, Array]
    lateral: tuple[float, float]


def _twist_columns(
    pts: Array,
    mask: NDArray[Any],
    labels: tuple[str, ...],
    waist_offsets: Mapping[str, Sequence[float]],
    opts: HipRotationZeroOptions,
) -> _TwistColumns:
    """Validate the capture for :func:`hip_rotation_zero` and index its markers."""
    if pts.ndim != 3 or pts.shape[2] != 3 or mask.shape != pts.shape[:2]:
        raise ValueError("Points must be (frames, markers, 3) with matching validity")
    waist = [label for label in waist_offsets if label in labels]
    if len(waist) < 3:
        raise ValueError("At least three waist markers with offsets are required")
    if any(label not in labels for label in opts.knee_out_labels):
        raise ValueError("Both knee_out_labels must be capture labels")
    has_knee_in = all(label in labels for label in opts.knee_in_labels)
    has_ankle_out = all(label in labels for label in opts.ankle_out_labels)
    if not has_knee_in and not has_ankle_out:
        raise ValueError(
            "Either medial knee markers or lateral ankle markers must be present"
        )
    return _TwistColumns(
        waist=[labels.index(label) for label in waist],
        knee_out=[labels.index(label) for label in opts.knee_out_labels],
        knee_in=[labels.index(label) for label in opts.knee_in_labels]
        if has_knee_in
        else None,
        ankle_out=[labels.index(label) for label in opts.ankle_out_labels]
        if has_ankle_out
        else None,
    )


def _twist_deg(v_lat: Array, side: int) -> float:
    """Thigh twist (deg) of a lateral axis in the anatomical pelvis frame."""
    sign = 1.0 if side == 0 else -1.0
    return float(np.degrees(np.arctan2(sign * v_lat[0], sign * v_lat[2])))


def _side_twist_deg(
    side: int,
    frame_pts: Array,
    frame_mask: NDArray[Any],
    pose: tuple[Array, Array],
    cols: _TwistColumns,
    geometry: _TwistGeometry,
) -> float | None:
    """One leg's twist in one frame, or ``None`` when its markers are missing."""
    rotation, translation = pose
    k_out_idx = cols.knee_out[side]
    if not frame_mask[k_out_idx]:
        return None
    p_k_out = rotation.T @ (frame_pts[k_out_idx] - translation)
    if cols.knee_in is not None and frame_mask[cols.knee_in[side]]:
        p_k_in = rotation.T @ (frame_pts[cols.knee_in[side]] - translation)
        return _twist_deg(geometry.axes_t @ (p_k_out - p_k_in), side)
    if cols.ankle_out is not None and frame_mask[cols.ankle_out[side]]:
        p_a_out = rotation.T @ (frame_pts[cols.ankle_out[side]] - translation)
        c_hip = geometry.centres[side]
        v_lat = knee_flexion_axis(
            (0.0, 0.0, 0.0),
            geometry.axes_t @ (p_k_out - c_hip),
            geometry.axes_t @ (p_a_out - c_hip),
            side=side,
            lateral=geometry.lateral,
        )
        return _twist_deg(v_lat, side)
    return None


def hip_rotation_zero(
    points: Array,
    valid: NDArray[Any],
    labels: Sequence[str],
    waist_offsets: Mapping[str, Sequence[float]],
    *,
    calibration: HipCalibration | None = None,
    lateral_marker_offsets_m: tuple[float, float] = (0.0, 0.0),
    options: HipRotationZeroOptions | None = None,
) -> HipRotationZero:
    """Estimate the zero-twist rotation angle offsets (deg) for right and left hips.

    ``lateral_marker_offsets_m`` (knee, ankle) removes the tilt the lateral
    markers give the ankle-fallback flexion plane (:func:`knee_flexion_axis`).
    The default ``(0, 0)`` keeps the legacy plane that the canonical receipts
    were produced with; :data:`LATERAL_SEEDS_M` is the corrected estimate
    (#11737). ``options`` carries the marker labels, the superior axis and
    the frame window (:class:`HipRotationZeroOptions`).

    The angle measures the rotation of the thigh around its longitudinal axis in
    the anatomical pelvis frame (X forward, Y up, Z right). For each leg:
    - If a medial knee marker is available, the mediolateral axis is formed
      directly from the knee-in to knee-out vector.
    - If only the lateral knee marker is available, the mediolateral axis is
      estimated as the normal to the knee flexion plane formed by the functional
      hip centre, the lateral knee, and the lateral ankle marker.

    Preconditions:
    - points must be (frames, markers, 3) with matching boolean validity.
    - at least three waist markers with offsets are required.
    - both knee_out_labels must be present in labels.
    - either medial knee markers or lateral ankle markers must be present in labels.
    - at least one frame must have valid waist and knee markers.
    """
    opts = options or HipRotationZeroOptions()
    pts = np.asarray(points, dtype=float)
    mask = np.asarray(valid, dtype=bool)
    labels_tuple = tuple(labels)
    cols = _twist_columns(pts, mask, labels_tuple, waist_offsets, opts)
    if calibration is None:
        calibration = functional_hip_calibration(
            points,
            valid,
            labels_tuple,
            waist_offsets,
            knee_labels=opts.knee_out_labels,
            superior_axis=opts.superior_axis,
        )
    axes = np.array(calibration.pelvis_axes).T
    geometry = _TwistGeometry(
        axes_t=axes.T,
        centres=(np.array(calibration.centre_r), np.array(calibration.centre_l)),
        lateral=lateral_marker_offsets_m,
    )
    waist = [labels_tuple[col] for col in cols.waist]
    offsets = np.asarray([waist_offsets[label] for label in waist], dtype=float)
    angles: tuple[list[float], list[float]] = ([], [])
    max_frames = opts.max_frames
    n_frames = min(pts.shape[0], max_frames) if max_frames > 0 else pts.shape[0]
    for f in range(n_frames):
        if not mask[f, cols.waist].all():
            continue
        pose = rigid_pose_from_markers(offsets, pts[f, cols.waist])
        for side, angles_list in enumerate(angles):
            theta = _side_twist_deg(side, pts[f], mask[f], pose, cols, geometry)
            if theta is not None:
                angles_list.append(theta)
    if not angles[0] or not angles[1]:
        raise ValueError("Insufficient valid frames to determine hip zero twist")
    return HipRotationZero(
        offset_r_deg=float(np.mean(angles[0])),
        offset_l_deg=float(np.mean(angles[1])),
    )


def _matrix(value: Any) -> Array:
    m = np.asarray(value, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError("Expected a finite 4x4 transform")
    return m


def _twist_axis_sign(child_to_follower: Any) -> float:
    """-1 if the hip's ``Rz`` axis (follower z) runs down the femur (-y), else +1.

    ``hip_rotation_zero`` offsets are twists about the thigh's long axis pointing
    up. A hip mirrored to OpenSim's left-side convention
    (``spec_builder.HIP_MIRROR``) has its ``Rz`` axis pointing down the femur, so
    the same physical twist is ``Rz(-theta)``. Other layouts (the v1 spec's
    permutation) keep the unsigned ``Rz(theta)`` they always had.
    """
    return -1.0 if hip_is_mirrored({"child_to_follower": child_to_follower}) else 1.0


def hip_is_mirrored(joint: Mapping[str, Any]) -> bool:
    """True when a hip's ``Rz`` (rotation) axis runs down the femur (-y)."""
    return float(_matrix(joint["child_to_follower"])[1, 2]) < -0.5


def pelvis_alignment_from_spec(
    document: Mapping[str, Any], *, hip_frame: str = "Hip"
) -> Array:
    """The 4x4 OpenSim-pelvis -> ``hip_frame`` alignment ``document`` was built with.

    OpenSim's hip has unrotated parent and child frames, so at zero hip
    coordinates the femur frame has the pelvis orientation. A builder writes
    the hip as ``P = H A F S`` and ``C = G S`` (``parent_to_base`` and
    ``child_to_follower``; ``F``/``G`` the unrotated Rajagopal frames, ``S``
    the builder's axis layout: permutation, mirror or identity), so each hip
    gives ``A = (H^-1 P) C^T`` (rotation blocks). This is the
    ``hip_from_pelvis_old`` that :func:`apply_hip_calibration` needs; taking it
    from another spec's build receipt rotates the hips (#12109). The
    translation is the hip-centre midpoint; :func:`apply_hip_calibration` does
    not depend on it.

    Raises ``ValueError`` when ``hip_frame`` or a hip joint is missing, or when
    the two hips disagree on the rotation (a spec not built this way).
    Postcondition: the rotation block is proper orthonormal.
    """
    frames = {f["name"]: f for f in document["frames"]}
    if hip_frame not in frames:
        raise ValueError(f"Document has no frame named {hip_frame}")
    h_inv = np.linalg.inv(_matrix(frames[hip_frame]["placement"]))
    joints = {j["name"]: j for j in document["joints"]}
    rotations, origins = [], []
    for name in ("hip_r", "hip_l"):
        if name not in joints:
            raise ValueError(f"Document has no {name} joint")
        base = h_inv @ _matrix(joints[name]["parent_to_base"])
        layout = _matrix(joints[name]["child_to_follower"])[:3, :3]
        rotations.append(base[:3, :3] @ layout.T)
        origins.append(base[:3, 3])
    if float(np.max(np.abs(rotations[0] - rotations[1]))) > _ALIGNMENT_AGREEMENT_TOL:
        raise ValueError("hip_r and hip_l disagree on the pelvis alignment")
    rotation = rotations[0]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9) or (
        abs(np.linalg.det(rotation) - 1.0) > 1e-9
    ):
        raise ValueError("Recovered pelvis alignment is not a proper rotation")
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = np.mean(origins, axis=0)
    return out


def _zero_twist_pair(
    zero_twist_deg: HipRotationZero | Mapping[str, float] | tuple[float, float],
) -> tuple[float, float]:
    """(right, left) zero twist in degrees from any accepted ``zero_twist_deg`` form."""
    if isinstance(zero_twist_deg, HipRotationZero):
        return zero_twist_deg.offset_r_deg, zero_twist_deg.offset_l_deg
    if isinstance(zero_twist_deg, Mapping):
        return float(zero_twist_deg["r"]), float(zero_twist_deg["l"])
    if isinstance(zero_twist_deg, (tuple, list)) and len(zero_twist_deg) == 2:
        return float(zero_twist_deg[0]), float(zero_twist_deg[1])
    raise ValueError(f"Unsupported zero_twist_deg type: {type(zero_twist_deg)}")


def apply_hip_calibration(
    document: Mapping[str, Any],
    calibration: HipCalibration,
    hip_from_pelvis_old: Any,
    *,
    hip_frame: str = "Hip",
    zero_twist_deg: (
        HipRotationZero | Mapping[str, float] | tuple[float, float] | None
    ) = None,
) -> dict[str, Any]:
    """Return a copy of ``document`` with both hip joints at the functional centres.

    ``hip_from_pelvis_old`` is the 4x4 pelvis alignment the document was built
    with (OpenSim pelvis frame -> pelvis ``Hip`` frame). Each hip joint's
    parent transform ``P = H A_old X`` (``H`` the Hip frame placement on the
    pelvis body, ``X`` the OpenSim-side joint frame) is rewritten as
    ``H A_new X`` where ``A_new`` carries the calibrated pelvis axes and places
    the joint centre at the functional centre. When ``zero_twist_deg`` is
    provided, each joint's ``parent_to_base`` is post-multiplied by a rotation
    about the joint's longitudinal twist axis ($R_z(\\theta)$) to zero the
    measured anatomical thigh rotation. Postcondition: the new parent
    transforms have their translations at ``H @ centre`` and the rest of the
    document is unchanged.
    """
    frames = {f["name"]: f for f in document["frames"]}
    if hip_frame not in frames:
        raise ValueError(f"Document has no frame named {hip_frame}")
    h = _matrix(frames[hip_frame]["placement"])
    a_old = _matrix(hip_from_pelvis_old)
    axes = np.array(calibration.pelvis_axes).T
    if abs(np.linalg.det(axes) - 1.0) > 1e-9:
        raise ValueError("Pelvis axes must form a proper rotation")

    twist_r = 0.0
    twist_l = 0.0
    if zero_twist_deg is not None:
        twist_r, twist_l = _zero_twist_pair(zero_twist_deg)

    joints = []
    replaced = 0
    for joint in document["joints"]:
        entry = dict(joint)
        if joint["name"] in ("hip_r", "hip_l"):
            is_r = joint["name"] == "hip_r"
            centre = np.array(calibration.centre_r if is_r else calibration.centre_l)
            old = _matrix(joint["parent_to_base"])
            x = np.linalg.inv(a_old) @ np.linalg.inv(h) @ old
            a_new = np.eye(4)
            a_new[:3, :3] = axes
            a_new[:3, 3] = centre - axes @ x[:3, 3]
            new = h @ a_new @ x
            twist = twist_r if is_r else twist_l
            if twist != 0.0:
                rad = np.radians(twist) * _twist_axis_sign(joint["child_to_follower"])
                c, s = np.cos(rad), np.sin(rad)
                rz = np.array(
                    [
                        [c, -s, 0.0, 0.0],
                        [s, c, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                new = new @ rz
            entry["parent_to_base"] = new.tolist()
            replaced += 1
        joints.append(entry)
    if replaced != 2:
        raise ValueError("Document must contain hip_r and hip_l joints")
    out = dict(document)
    out["joints"] = joints
    if zero_twist_deg is not None:
        subject = dict(out.get("subject", {}))
        subject["hip_zero_twist_deg"] = {
            "r": round(twist_r, 2),
            "l": round(twist_l, 2),
        }
        out["subject"] = subject
    provenance = (
        str(document.get("provenance", ""))
        + " | hip joints relocated to functional centres from the capture "
        f"(radii {calibration.radius_r_m:.4f}/{calibration.radius_l_m:.4f} m, "
        f"sphere sd {calibration.residual_sd_r_m * 1e3:.1f}/"
        f"{calibration.residual_sd_l_m * 1e3:.1f} mm over {calibration.frames} frames)"
    )
    if zero_twist_deg is not None:
        provenance += (
            f" with zero twist calibrated (R: {twist_r:.2f} deg, L: {twist_l:.2f} deg)"
        )
    out["provenance"] = provenance
    return out
