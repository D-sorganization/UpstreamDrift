"""WP-3 triangulated markers into golfer IK, gated by ADR 0041 and 0059 (#16390).

Only calibrated WP-3 batches badged ``observed``/``derived`` pass; missing
markers stay NaN. An injected solver's trunk must follow the ADR 0059 Bruno
2015 lumbar/thoracic split (:class:`RegionalPrior`); results are ``derived``
with a SHA-256 receipt. Checks raise directly, so ``python -O`` keeps them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import ContractViolationError
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_schema import ISB_SPINE_AXES
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK

from .multiview_capture import AUTHORITIES, DERIVED, MAX_CAMERAS, MIN_CAMERAS, MIN_FPS

Array = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

WP3_TIER = "wp3_multiview_calibrated"
Z_UP_RH, SI = "z_up_rh", "SI"
REQUIRED_ANCHOR_MARKERS = frozenset({"pelvis", "left_hip", "right_hip", "thorax"})
BANNED_MODEL_TOKENS = ("smpl", "gvhmr", "wham", "h36m", "human3.6m", "amass")
COUPLING_LAW_ID = "bruno2015_regional"
MAX_TRUNK_COUPLING_ERR_RAD = MAX_QUAT_NORM_ERR = 1e-12
MAX_MARKER_RMSE_M, MAX_PEAK_MARKER_ERR_M = 0.020, 0.045


class Wp3AdapterContractError(ContractViolationError):
    """A WP-3 adapter precondition or postcondition failed."""

    def __init__(self, message: str) -> None:
        super().__init__("WP-3 golfer IK adapter", message)


class Wp3ProvenanceEscalationError(Wp3AdapterContractError):
    """The batch lacks WP-3 calibrated authority (ADR 0041)."""


class CoupledTrunkDofViolationError(Wp3AdapterContractError):
    """The solved trunk leaves the ADR 0059 lumbar/thoracic coupling."""


class Wp3IkResidualError(Wp3AdapterContractError):
    """The solved marker residual exceeds the WP-3 ceiling."""


_E, _ESC = Wp3AdapterContractError, Wp3ProvenanceEscalationError


def _fail_if(condition: Any, msg: str, error: type[ValueError] = _E) -> None:
    if condition:
        raise error(msg)


@dataclass(frozen=True)
class Wp3TriangulatedMarkerBatch:
    """One WP-3 take of triangulated markers in SI, right-handed Z-up."""

    timestamps_s: Array
    marker_names: tuple[str, ...]
    markers_3d_m: Array
    observed_mask: BoolArray
    tier: str
    provenance_badge: str
    calibration_verified: bool
    camera_count: int
    fps_hz: float
    source_model_id: str
    coordinate_frame: str = Z_UP_RH
    units: str = SI


@dataclass(frozen=True)
class Wp3GolferIkPayload:
    """Read-only solver input; arrays are copies of the batch."""

    timestamps_s: Array
    marker_names: tuple[str, ...]
    markers_3d_m: Array
    observed_mask: BoolArray
    source_marker_provenance: str
    fps_hz: float


@dataclass(frozen=True)
class GolferIkRawSolution:
    """``(T, 4)`` wxyz pelvis quaternions; ``(T, 6)`` ``V2_TRUNK`` coordinates."""

    pelvis_quat_wxyz: Array
    trunk_coordinates_rad: Array
    marker_rmse_m: float
    peak_marker_err_m: float


@dataclass(frozen=True)
class Wp3GolferIkResult:
    """Accepted IK solution, always badged ``derived``."""

    pelvis_quat_wxyz: Array
    trunk_coordinates_rad: Array
    max_trunk_coupling_err_rad: float
    marker_rmse_m: float
    peak_marker_err_m: float
    source_marker_provenance: str
    receipt_sha256: str
    provenance_badge: str = DERIVED
    coordinate_frame: str = Z_UP_RH
    units: str = SI


GolferIkSolverFn = Callable[[Wp3GolferIkPayload], GolferIkRawSolution]


def _real_scalar(raw: object, name: str, *, integer: bool = False) -> float:
    """Reject bool before any coercion; return a finite float."""
    kinds: tuple[type, ...] = (int, np.integer) if integer else (int, float, np.number)
    bad = isinstance(raw, (bool, np.bool_)) or not isinstance(raw, kinds)
    _fail_if(bad, f"{name} must be a real number, not bool")
    value = float(raw)  # type: ignore[arg-type]
    _fail_if(not np.isfinite(value), f"{name} must be finite")
    return value


def _float_array(raw: object, name: str, ndim: int) -> Array:
    """A float64 copy after rejecting bool and object dtypes."""
    arr = np.asarray(raw)
    _fail_if(arr.dtype.kind not in "fiu", f"{name} dtype {arr.dtype} not real")
    _fail_if(arr.ndim != ndim, f"{name} must be {ndim}-D")
    return np.array(arr, dtype=np.float64)


def _read_only(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.flags.writeable = False
    return out


def _check_authority(batch: Wp3TriangulatedMarkerBatch) -> None:
    """ADR 0041 / WP-3 gate; escalates on anything short of calibrated WP-3."""
    calibrated = batch.calibration_verified
    _fail_if(not isinstance(calibrated, bool), "calibration_verified must be a bool")
    badge = batch.provenance_badge
    _fail_if(badge not in AUTHORITIES, f"badge {badge!r} is not WP-3", _ESC)
    _fail_if(batch.tier != WP3_TIER, f"tier {batch.tier!r} is not {WP3_TIER}", _ESC)
    _fail_if(not calibrated, "calibration is not verified", _ESC)
    frame = (batch.coordinate_frame, batch.units)
    _fail_if(frame != (Z_UP_RH, SI), f"{frame} must be z_up_rh SI", _ESC)
    cams = _real_scalar(batch.camera_count, "camera_count", integer=True)
    _fail_if(not MIN_CAMERAS <= cams <= MAX_CAMERAS, f"camera_count {cams:g}", _ESC)
    fps = _real_scalar(batch.fps_hz, "fps_hz")
    _fail_if(fps < MIN_FPS, f"fps_hz {fps:g} below {MIN_FPS:g}", _ESC)
    model = str(batch.source_model_id).lower()
    hits = [t for t in BANNED_MODEL_TOKENS if t in model]
    _fail_if(hits, f"banned body-model weights {hits} in source_model_id", _ESC)


def _check_layout(batch: Wp3TriangulatedMarkerBatch) -> tuple[Array, Array, Any]:
    """Shapes, anchors, monotonic time and NaN-only missingness."""
    names = tuple(batch.marker_names)
    _fail_if(len(set(names)) != len(names), "marker_names must be unique")
    missing = sorted(REQUIRED_ANCHOR_MARKERS - set(names))
    _fail_if(missing, f"missing anchor markers {missing}")
    times = _float_array(batch.timestamps_s, "timestamps_s", 1)
    _fail_if(times.size < 2 or not np.all(np.isfinite(times)), "need 2+ finite times")
    _fail_if(np.any(np.diff(times) <= 0.0), "timestamps must be increasing")
    markers = _float_array(batch.markers_3d_m, "markers_3d_m", 3)
    _fail_if(markers.shape != (times.size, len(names), 3), "markers not (T, K, 3)")
    mask = np.asarray(batch.observed_mask)
    bad_mask = mask.dtype != np.bool_ or mask.shape != markers.shape[:2]
    _fail_if(bad_mask, "observed_mask must be bool (T, K)")
    _fail_if(not np.all(np.isfinite(markers[mask])), "observed markers not finite")
    _fail_if(not np.all(np.isnan(markers[~mask])), "unobserved markers must be NaN")
    return times, markers, mask


def adapt_wp3_markers_to_golfer_ik(
    batch: Wp3TriangulatedMarkerBatch,
) -> Wp3GolferIkPayload:
    """Validate a WP-3 batch and return a read-only IK payload.

    Postcondition: names and mask equal the batch's; caller arrays untouched.
    """
    _check_authority(batch)
    times, markers, mask = _check_layout(batch)
    return Wp3GolferIkPayload(
        timestamps_s=_read_only(times),
        marker_names=tuple(batch.marker_names),
        markers_3d_m=_read_only(markers),
        observed_mask=_read_only(mask),
        source_marker_provenance=batch.provenance_badge,
        fps_hz=float(batch.fps_hz),
    )


def _prior() -> RegionalPrior:
    return RegionalPrior.from_coupling_law(COUPLING_LAW_ID)


def coupled_trunk_coordinates(total_isb_rad: Array) -> Array:
    """ADR 0059 ``(T, 6)`` trunk coordinates from ``(T, 3)`` ISB totals.

    Each ISB axis (flexion_extension, lateral_bending, axial_rotation) splits
    lumbar/thoracic by the regional prior; columns follow ``V2_TRUNK``.
    """
    totals = _float_array(total_isb_rad, "total_isb_rad", 2)
    _fail_if(totals.shape[1] != 3, "total_isb_rad must be (T, 3)")
    share = _prior().lumbar_share
    out = np.empty((totals.shape[0], len(V2_TRUNK.coordinates)))
    for k, name in enumerate(V2_TRUNK.coordinates):
        axis, sign = V2_TRUNK.isb_axis(name)
        part = share[axis] if name.startswith("lumbar_") else 1.0 - share[axis]
        out[:, k] = sign * part * totals[:, ISB_SPINE_AXES.index(axis)]
    return out


def trunk_coupling_residual_rad(trunk_coordinates_rad: Array) -> Array:
    """``(T, 3)`` per-axis departure from the ADR 0059 split (0 when coupled)."""
    coords = _float_array(trunk_coordinates_rad, "trunk_coordinates_rad", 2)
    _fail_if(coords.shape[1] != len(V2_TRUNK.coordinates), "trunk must be (T, 6)")
    return coords @ _prior().split_matrix(V2_TRUNK).T


def _check_pelvis(quat_raw: object, frames: int) -> Array:
    quat = _float_array(quat_raw, "pelvis_quat_wxyz", 2)
    _fail_if(quat.shape != (frames, 4), f"pelvis quaternion frames != {frames}")
    _fail_if(not np.all(np.isfinite(quat)), "pelvis quaternion must be finite")
    norm_err = np.max(np.abs(np.linalg.norm(quat, axis=1) - 1.0))
    _fail_if(norm_err > MAX_QUAT_NORM_ERR, f"pelvis quaternion not unit {norm_err}")
    dots = np.einsum("ij,ij->i", quat[1:], quat[:-1])
    _fail_if(np.any(dots < 0.0), "pelvis quaternion hemisphere flip")
    return quat


def _check_residuals(solution: GolferIkRawSolution) -> tuple[float, float]:
    rmse = _real_scalar(solution.marker_rmse_m, "marker_rmse_m")
    peak = _real_scalar(solution.peak_marker_err_m, "peak_marker_err_m")
    _fail_if(rmse < 0.0 or peak < rmse, "need 0 <= RMSE <= peak")
    err = Wp3IkResidualError
    _fail_if(rmse > MAX_MARKER_RMSE_M, f"marker RMSE {rmse:.4f} m too high", err)
    _fail_if(peak > MAX_PEAK_MARKER_ERR_M, f"peak marker error {peak:.4f} m", err)
    return rmse, peak


def _receipt_sha256(document: dict[str, Any]) -> str:
    """SHA-256 of sorted, NaN-free, compact JSON (callers fold -0.0 to +0.0)."""
    text = json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_golfer_ik_solution(
    payload: Wp3GolferIkPayload, solution: GolferIkRawSolution
) -> Wp3GolferIkResult:
    """Accept a solver's output only if every WP-3 postcondition holds."""
    frames = payload.timestamps_s.shape[0]
    quat = _check_pelvis(solution.pelvis_quat_wxyz, frames)
    trunk = _float_array(solution.trunk_coordinates_rad, "trunk_coordinates_rad", 2)
    _fail_if(trunk.shape[0] != frames, f"trunk frames != {frames}")
    _fail_if(not np.all(np.isfinite(trunk)), "trunk coordinates must be finite")
    coupling = float(np.max(np.abs(trunk_coupling_residual_rad(trunk))))
    msg = f"ADR 0059 trunk coupling error {coupling:.3g} rad"
    _fail_if(coupling > MAX_TRUNK_COUPLING_ERR_RAD, msg, CoupledTrunkDofViolationError)
    rmse, peak = _check_residuals(solution)
    receipt = _receipt_sha256(
        {
            "coupling_law": COUPLING_LAW_ID,
            "marker_names": list(payload.marker_names),
            "marker_rmse_m": rmse + 0.0,
            "peak_marker_err_m": peak + 0.0,
            "pelvis_quat_wxyz": (quat + 0.0).ravel().tolist(),
            "provenance_badge": DERIVED,
            "source_marker_provenance": payload.source_marker_provenance,
            "timestamps_s": payload.timestamps_s.tolist(),
            "trunk_coordinates_rad": (trunk + 0.0).ravel().tolist(),
        }
    )
    return Wp3GolferIkResult(
        pelvis_quat_wxyz=_read_only(quat),
        trunk_coordinates_rad=_read_only(trunk),
        max_trunk_coupling_err_rad=coupling,
        marker_rmse_m=rmse,
        peak_marker_err_m=peak,
        source_marker_provenance=payload.source_marker_provenance,
        receipt_sha256=receipt,
    )


def run_wp3_triangulated_golfer_ik(
    batch: Wp3TriangulatedMarkerBatch, *, ik_solver: GolferIkSolverFn
) -> Wp3GolferIkResult:
    """Adapt ``batch``, run ``ik_solver`` and validate its solution."""
    _fail_if(not callable(ik_solver), "ik_solver must be callable")
    payload = adapt_wp3_markers_to_golfer_ik(batch)
    return validate_golfer_ik_solution(payload, ik_solver(payload))
