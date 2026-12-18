"""WP-3 multi-view triangulation confidence gate and fallback contract (#16390).

Decides, before DLT triangulation or IK runs, which per-view 2-D detections are
admitted for each landmark, whether a landmark is well-conditioned enough to
triangulate, and what the frame's tier and ADR 0041 badge are:

* a view is admitted for landmark ``k`` when it is observed, its confidence
  meets the tier threshold (core 0.50, distal 0.30, club 0.25) and its pixel
  uncertainty is strictly positive;
* a landmark is triangulable with at least two admitted views whose maximum
  pairwise ray angle is at least 15 degrees;
* a core landmark that is not triangulable fails closed
  (:class:`TriangulationCoreCollapseError`); a distal or club landmark is
  quarantined to NaN, never fabricated;
* body coverage ``>= 0.75`` is ``wp3_authoritative`` and badged ``derived``
  (triangulated joints are never rebadged ``observed``); coverage in
  ``[0.50, 0.75)`` with ``allow_monocular_fallback`` downgrades to
  ``model_scenario`` and blocks ADR-0001 publication; anything else fails
  closed (:class:`TriangulationCoverageCollapseError`).

All guards are explicit ``raise`` statements and remain active under
``python -O``. Caller arrays are never mutated.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from src.motion_capture.markerless_output_contract import MODEL_SCENARIO

from .multiview_capture import DERIVED, MAX_CAMERAS, MIN_CAMERAS

Array: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]

COORDINATE_FRAME = "z_up_rh"
CORE_MIN_CONF = 0.50
DISTAL_MIN_CONF = 0.30
CLUB_MIN_CONF = 0.25
MIN_ADMITTED_VIEWS = 2
MIN_RAY_ANGLE_RAD = math.radians(15.0)
AUTHORITATIVE_COVERAGE = 0.75
FALLBACK_COVERAGE = 0.50
TIER_AUTHORITATIVE = "wp3_authoritative"
TIER_DEGRADED = "degraded_fallback"
ACTION_TRIANGULATE = "triangulate"
ACTION_QUARANTINE = "quarantine_nan"
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
RESTRICTED_TOKENS = (
    "smpl",
    "smplx",
    "smplh",
    "gvhmr",
    "wham",
    "h36m",
    "human36m",
    "amass",
)


class TriangulationConfidenceGateError(ValueError):
    """Base class for every confidence-gate contract violation."""


class NonFiniteOrBoolInputError(TriangulationConfidenceGateError):
    """Raw input is boolean, infinite, mis-shaped, or in the wrong frame."""


class MissingnessContractError(TriangulationConfidenceGateError):
    """Observed/missing parity is broken (e.g. origin or zero injection)."""


class RestrictedProvenanceError(TriangulationConfidenceGateError):
    """Detector tag names a restricted model family or dataset."""


class TriangulationCoreCollapseError(TriangulationConfidenceGateError):
    """A required core landmark is not triangulable."""


class TriangulationCoverageCollapseError(TriangulationConfidenceGateError):
    """Body coverage is too low for the authoritative or fallback tier."""


@dataclass(frozen=True)
class TriangulationConfidenceInput:
    """One frame of per-view detections; ``C`` cameras by ``K`` landmarks.

    Attributes:
        keypoints_uv: ``(C, K, 2)`` pixel coordinates; NaN where unobserved.
        confidences: ``(C, K)`` detector confidences in ``[0, 1]`` where
            observed; may be NaN where unobserved.
        uncertainty_px: ``(C, K)`` pixel sigma, ``> 0``; NaN where unobserved.
        observed_mask: ``(C, K)`` boolean observation mask.
        camera_ray_dirs: ``(C, K, 3)`` world-frame back-projected rays, finite
            and non-zero where observed; may be NaN where unobserved.
        joint_names: ``K`` landmark names.
        core_joints: Required landmarks that fail closed.
        club_joints: Club landmarks using the club threshold.
        coordinate_frame: Must be ``"z_up_rh"``.
        detector_tag: Detector identifier screened for restricted tokens.
        allow_monocular_fallback: Permit the degraded ``model_scenario`` tier.
    """

    keypoints_uv: npt.ArrayLike
    confidences: npt.ArrayLike
    uncertainty_px: npt.ArrayLike
    observed_mask: npt.ArrayLike
    camera_ray_dirs: npt.ArrayLike
    joint_names: tuple[str, ...]
    core_joints: tuple[str, ...]
    club_joints: tuple[str, ...]
    coordinate_frame: str
    detector_tag: str
    allow_monocular_fallback: bool = False


@dataclass(frozen=True)
class TriangulationConfidenceReport:
    """Gate outcome for one frame.

    Postconditions: ``triangulable_mask[k]`` iff ``fallback_actions[k] ==
    "triangulate"``; ``publication_eligible`` iff ``tier_outcome ==
    "wp3_authoritative"``; the badge is never ``"observed"``.
    """

    tier_outcome: str
    provenance_badge: str
    publication_eligible: bool
    body_coverage: float
    admitted_view_mask: BoolArray
    triangulable_mask: BoolArray
    max_ray_angle_rad: Array
    fallback_actions: tuple[str, ...]


def _as_strict_float64(
    value: npt.ArrayLike, name: str, shape: tuple[int, ...]
) -> Array:
    """Reject bool, non-numeric, +/-Inf and mis-shaped data, then copy to float64."""
    raw = np.asarray(value)
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iuf":
        raise NonFiniteOrBoolInputError(f"{name} must be numeric, got {raw.dtype}")
    if raw.shape != shape:
        raise NonFiniteOrBoolInputError(f"{name} shape {raw.shape} != {shape}")
    out = np.array(raw, dtype=np.float64, copy=True)
    if np.any(np.isinf(out)):
        raise NonFiniteOrBoolInputError(f"{name} contains +/-Inf")
    return out


def _as_mask(value: npt.ArrayLike, shape: tuple[int, ...]) -> BoolArray:
    raw = np.asarray(value)
    if raw.dtype != np.bool_ or raw.shape != shape:
        raise MissingnessContractError(
            f"observed_mask must be bool {shape}, got {raw.dtype} {raw.shape}"
        )
    return np.array(raw, dtype=np.bool_, copy=True)


def _validate_missingness(
    uv: Array, conf: Array, unc: Array, mask: BoolArray, rays: Array
) -> None:
    """Enforce observed/missing parity (DBC-16390-CG-02).

    Unobserved views (``~mask``) must carry ``NaN`` in ``uv`` and ``unc`` and
    may carry ``NaN`` in ``conf`` and ``rays``. Observed views (``mask``) must
    be finite across all four arrays with ``unc > 0``, ``conf in [0, 1]`` and
    non-zero ``rays``. Any finite ``conf`` on an unobserved view must still lie
    in ``[0, 1]``.
    """
    missing = ~mask
    if not np.all(np.isnan(uv[missing])) or not np.all(np.isnan(unc[missing])):
        raise MissingnessContractError(
            "unobserved views must carry NaN uv and NaN uncertainty_px"
        )
    if not np.all(np.isfinite(uv[mask])) or not np.all(np.isfinite(unc[mask])):
        raise MissingnessContractError("observed views must be finite")
    if np.any(unc[mask] <= 0.0):
        raise MissingnessContractError("observed uncertainty_px must be > 0")
    if not np.all(np.isfinite(conf[mask])):
        raise MissingnessContractError("observed confidences must be finite")
    finite_conf = conf[np.isfinite(conf)]
    if np.any((finite_conf < 0.0) | (finite_conf > 1.0)):
        raise MissingnessContractError("confidences must lie in [0, 1]")
    if not np.all(np.isfinite(rays[mask])):
        raise NonFiniteOrBoolInputError("observed camera_ray_dirs must be finite")
    if np.any(np.linalg.norm(rays[mask], axis=-1) <= 0.0):
        raise NonFiniteOrBoolInputError("observed camera rays must be non-zero")


def _check_provenance(detector_tag: str) -> None:
    if not isinstance(detector_tag, str):
        raise NonFiniteOrBoolInputError(
            f"detector_tag must be a str, got {type(detector_tag).__name__}"
        )
    normalized = _NON_ALNUM_RE.sub("", detector_tag.lower())
    hits = [tok for tok in RESTRICTED_TOKENS if tok in normalized]
    if hits:
        raise RestrictedProvenanceError(
            f"detector_tag {detector_tag!r} names restricted source(s) {hits}"
        )


def _validate_joint_lists(inp: TriangulationConfidenceInput) -> None:
    for label, seq in (
        ("joint_names", inp.joint_names),
        ("core_joints", inp.core_joints),
        ("club_joints", inp.club_joints),
    ):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, (tuple, list)):
            raise NonFiniteOrBoolInputError(
                f"{label} must be a sequence of joint names, got {type(seq).__name__}"
            )
        if not all(isinstance(name, str) and name for name in seq):
            raise NonFiniteOrBoolInputError(f"{label} must contain non-empty str names")
        if len(set(seq)) != len(seq):
            raise NonFiniteOrBoolInputError(
                f"{label} must not contain duplicate joint names"
            )


def _thresholds(inp: TriangulationConfidenceInput) -> Array:
    _validate_joint_lists(inp)
    unknown = set(inp.core_joints + inp.club_joints) - set(inp.joint_names)
    if unknown:
        raise NonFiniteOrBoolInputError(f"unknown core/club joints {sorted(unknown)}")
    if set(inp.core_joints) & set(inp.club_joints):
        raise NonFiniteOrBoolInputError("core_joints and club_joints overlap")
    tiers = dict.fromkeys(inp.core_joints, CORE_MIN_CONF)
    tiers.update(dict.fromkeys(inp.club_joints, CLUB_MIN_CONF))
    return np.array([tiers.get(name, DISTAL_MIN_CONF) for name in inp.joint_names])


def _compute_max_ray_angle_rad(rays_k: Array, admitted_k: BoolArray) -> float:
    """Largest pairwise ``arccos(|d_i . d_j|)`` over admitted unit rays."""
    units = rays_k[admitted_k]
    units = units / np.linalg.norm(units, axis=-1, keepdims=True)
    best = 0.0
    for i, j in itertools.combinations(range(units.shape[0]), 2):
        cosine = float(np.clip(abs(np.dot(units[i], units[j])), 0.0, 1.0))
        best = max(best, math.acos(cosine))
    return best


def _coerce(
    inp: TriangulationConfidenceInput,
) -> tuple[Array, Array, BoolArray, Array]:
    """Validate shapes, frame, fallback flag and camera count; return copies."""
    if type(inp.allow_monocular_fallback) is not bool:
        raise NonFiniteOrBoolInputError(
            "allow_monocular_fallback must be a strict bool, "
            f"got {type(inp.allow_monocular_fallback).__name__}"
        )
    _validate_joint_lists(inp)
    if inp.coordinate_frame != COORDINATE_FRAME:
        raise NonFiniteOrBoolInputError(
            f"coordinate_frame must be {COORDINATE_FRAME!r}"
        )
    n_cams = int(np.shape(inp.observed_mask)[0]) if np.ndim(inp.observed_mask) else 0
    if not MIN_CAMERAS <= n_cams <= MAX_CAMERAS:
        raise NonFiniteOrBoolInputError(
            f"need {MIN_CAMERAS}-{MAX_CAMERAS} cameras, got {n_cams}"
        )
    ck = (n_cams, len(inp.joint_names))
    uv = _as_strict_float64(inp.keypoints_uv, "keypoints_uv", (*ck, 2))
    conf = _as_strict_float64(inp.confidences, "confidences", ck)
    unc = _as_strict_float64(inp.uncertainty_px, "uncertainty_px", ck)
    rays = _as_strict_float64(inp.camera_ray_dirs, "camera_ray_dirs", (*ck, 3))
    mask = _as_mask(inp.observed_mask, ck)
    _validate_missingness(uv, conf, unc, mask, rays)
    return conf, unc, mask, rays


def _tier(coverage: float, allow_fallback: bool) -> tuple[str, str, bool]:
    if coverage >= AUTHORITATIVE_COVERAGE:
        return TIER_AUTHORITATIVE, DERIVED, True
    if allow_fallback and coverage >= FALLBACK_COVERAGE:
        return TIER_DEGRADED, MODEL_SCENARIO, False
    raise TriangulationCoverageCollapseError(
        f"body coverage {coverage:.3f} below the permitted tier floor"
    )


def evaluate_triangulation_confidence_gate(
    inp: TriangulationConfidenceInput,
) -> TriangulationConfidenceReport:
    """Gate one frame of multi-view detections ahead of triangulation.

    Raises:
        NonFiniteOrBoolInputError, MissingnessContractError,
        RestrictedProvenanceError: on precondition violations.
        TriangulationCoreCollapseError: a core landmark is not triangulable.
        TriangulationCoverageCollapseError: body coverage below the tier floor.
    """
    _check_provenance(inp.detector_tag)
    conf, unc, mask, rays = _coerce(inp)
    admitted = mask & (conf >= _thresholds(inp)[np.newaxis, :]) & (unc > 0.0)
    angles = np.array(
        [
            _compute_max_ray_angle_rad(rays[:, k], admitted[:, k])
            for k in range(len(inp.joint_names))
        ]
    )
    triangulable = (admitted.sum(axis=0) >= MIN_ADMITTED_VIEWS) & (
        angles >= MIN_RAY_ANGLE_RAD
    )
    by_name = dict(zip(inp.joint_names, triangulable, strict=True))
    collapsed = [name for name in inp.core_joints if not by_name[name]]
    if collapsed:
        raise TriangulationCoreCollapseError(f"core landmarks collapsed: {collapsed}")
    body = [k for k, n in enumerate(inp.joint_names) if n not in inp.club_joints]
    coverage = float(np.mean(triangulable[body])) if body else 0.0
    tier, badge, eligible = _tier(coverage, inp.allow_monocular_fallback)
    return TriangulationConfidenceReport(
        tier_outcome=tier,
        provenance_badge=badge,
        publication_eligible=eligible,
        body_coverage=coverage,
        admitted_view_mask=admitted,
        triangulable_mask=triangulable,
        max_ray_angle_rad=angles,
        fallback_actions=tuple(
            ACTION_TRIANGULATE if ok else ACTION_QUARANTINE for ok in triangulable
        ),
    )
