"""Bridge WP-3 gated triangulation into the WP-3 golfer IK adapter (#16390).

Connects :func:`~.gated_triangulation.triangulate_gated_multiview` to
:func:`~.wp3_golfer_ik_adapter.run_wp3_triangulated_golfer_ik` fail-closed:
degraded ``model_scenario`` takes escalate before ``ik_solver`` runs,
``AcquisitionReceipt.verify`` re-checks the capture and ``RigRegistry``,
quarantined joints stay ``NaN``, and accepted solutions stay badged ``derived``
with a canonical SHA-256 receipt. Every guard raises directly (``python -O``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .acquisition_receipt import (
    AcquisitionBindingError,
    AcquisitionReceipt,
    RigRegistry,
    restricted_token_hits,
)
from .gated_triangulation import GatedTriangulation
from .multiview_capture import DERIVED, OBSERVED
from .multiview_triangulation import DerivedJoints
from .triangulation_confidence_gate import (
    TIER_AUTHORITATIVE,
    TriangulationConfidenceReport,
)
from .wp3_golfer_ik_adapter import (
    SI,
    WP3_TIER,
    Z_UP_RH,
    GolferIkSolverFn,
    Wp3AdapterContractError,
    Wp3GolferIkResult,
    Wp3ProvenanceEscalationError,
    Wp3TriangulatedMarkerBatch,
    adapt_wp3_markers_to_golfer_ik,
    run_wp3_triangulated_golfer_ik,
)

_E, _ESC = Wp3AdapterContractError, Wp3ProvenanceEscalationError


def _fail_if(cond: Any, msg: str, err: type[ValueError] = _E) -> None:
    if cond:
        raise err(msg)


def _ro(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class Wp3GatedGolferIkResult:
    """Validated WP-3 golfer IK solution bound to its gated triangulation take."""

    ik_result: Wp3GolferIkResult
    acquisition: AcquisitionReceipt
    detections_sha256: str
    detector_tag: str
    receipt_sha256: str
    provenance_badge: str = DERIVED

    def __post_init__(self) -> None:
        """Keep the bound WP-3 IK result strictly badged ``derived``."""
        _fail_if(self.provenance_badge != DERIVED, "badge must be derived", _ESC)
        _fail_if(self.ik_result.provenance_badge != DERIVED, "inner badge", _ESC)


def _check_types(gated: GatedTriangulation, reg: RigRegistry, cal_ok: bool) -> None:
    _fail_if(type(gated) is not GatedTriangulation, "expected GatedTriangulation")
    _fail_if(type(gated.joints) is not DerivedJoints, "expected DerivedJoints")
    _fail_if(type(reg) is not RigRegistry, "expected RigRegistry")
    _fail_if(
        type(gated.acquisition) is not AcquisitionReceipt, "AcquisitionReceipt", _ESC
    )
    _fail_if(type(cal_ok) is not bool, "calibration_verified must be bool")
    _fail_if(not cal_ok, "calibration is not verified", _ESC)


def _check_authority_and_reports(gated: GatedTriangulation) -> None:
    j = gated.joints
    bad_take = j.publication_eligible is not True or gated.provenance_badge != DERIVED
    _fail_if(bad_take, "confidence gate degraded take to model_scenario", _ESC)
    _fail_if(j.authority != DERIVED, "joints authority is not derived", _ESC)
    _fail_if(j.capture.authority != OBSERVED, "capture is not observed", _ESC)
    frames, nj = j.times_s.shape[0], len(j.joint_names)
    bad_len = not isinstance(gated.reports, tuple) or len(gated.reports) != frames
    _fail_if(bad_len, f"reports must have one entry per frame ({frames})")
    ok = j.ok_mask
    for f, rep in enumerate(gated.reports):
        _fail_if(type(rep) is not TriangulationConfidenceReport, f"frame {f}: report")
        non_auth = (
            rep.publication_eligible is not True
            or rep.provenance_badge != DERIVED
            or rep.tier_outcome != TIER_AUTHORITATIVE
        )
        _fail_if(non_auth, f"frame {f}: report is not authoritative", _ESC)
        tri = np.asarray(rep.triangulable_mask)
        bad_m = tri.dtype != np.bool_ or tri.shape != (nj,)
        _fail_if(bad_m, f"frame {f}: triangulable_mask must be bool ({nj},)")
        _fail_if(
            bool(np.any(ok[f] & ~tri)), f"frame {f}: quarantined landmark observed"
        )


def _check_metadata_and_acquisition(
    gated: GatedTriangulation, reg: RigRegistry
) -> None:
    try:
        gated.acquisition.verify(
            gated.joints.capture, reg, gated.joints.detections_sha256
        )
    except AcquisitionBindingError as exc:
        raise _ESC(str(exc)) from exc
    tag = gated.detector_tag
    _fail_if(not isinstance(tag, str) or not tag.strip(), "blank detector_tag", _ESC)
    if hits := restricted_token_hits(tag):
        raise _ESC(f"detector_tag {tag!r} names restricted source(s) {list(hits)}")
    _fail_if(gated.coordinate_frame != Z_UP_RH, f"frame must be {Z_UP_RH!r}", _ESC)


def _bound_receipt(gated: GatedTriangulation, ik_result: Wp3GolferIkResult) -> str:
    doc = {
        "acquisition_digest": gated.acquisition.digest,
        "detections_sha256": gated.joints.detections_sha256,
        "detector_tag": gated.detector_tag,
        "ik_receipt_sha256": ik_result.receipt_sha256,
        "provenance_badge": DERIVED,
        "rig_id": gated.acquisition.rig_id,
        "session_id": gated.acquisition.session_id,
    }
    blob = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def gated_triangulation_to_ik_batch(
    gated: GatedTriangulation,
    *,
    registry: RigRegistry,
    calibration_verified: bool,
) -> Wp3TriangulatedMarkerBatch:
    """Convert a verified :class:`GatedTriangulation` into a WP-3 IK marker batch."""
    _check_types(gated, registry, calibration_verified)
    _check_authority_and_reports(gated)
    _check_metadata_and_acquisition(gated, registry)
    j = gated.joints
    batch = Wp3TriangulatedMarkerBatch(
        timestamps_s=_ro(j.times_s),
        marker_names=tuple(j.joint_names),
        markers_3d_m=_ro(j.positions_m),
        observed_mask=_ro(j.ok_mask),
        tier=WP3_TIER,
        provenance_badge=DERIVED,
        calibration_verified=True,
        camera_count=len(j.capture.streams),
        fps_hz=float(j.capture.fps),
        source_model_id=gated.detector_tag,
        coordinate_frame=Z_UP_RH,
        units=SI,
    )
    adapt_wp3_markers_to_golfer_ik(batch)
    return batch


def run_wp3_gated_golfer_ik(
    gated: GatedTriangulation,
    *,
    registry: RigRegistry,
    calibration_verified: bool,
    ik_solver: GolferIkSolverFn,
) -> Wp3GatedGolferIkResult:
    """Validate a gated WP-3 take, run ``ik_solver`` and seal the bound result."""
    _fail_if(not callable(ik_solver), "ik_solver must be callable")
    batch = gated_triangulation_to_ik_batch(
        gated, registry=registry, calibration_verified=calibration_verified
    )
    ik_result = run_wp3_triangulated_golfer_ik(batch, ik_solver=ik_solver)
    return Wp3GatedGolferIkResult(
        ik_result=ik_result,
        acquisition=gated.acquisition,
        detections_sha256=gated.joints.detections_sha256,
        detector_tag=gated.detector_tag,
        receipt_sha256=_bound_receipt(gated, ik_result),
        provenance_badge=DERIVED,
    )
