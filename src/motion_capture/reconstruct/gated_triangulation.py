"""WP-3 triangulation behind the confidence gate (#16390).

Runs :func:`~.triangulation_confidence_gate.evaluate_triangulation_confidence_gate`
on every frame before :func:`~.multiview_triangulation.triangulate_multiview`:

* only views the gate admits reach the solver, and a landmark the gate
  quarantines stays NaN;
* a core landmark or body-coverage collapse in any frame raises, naming it;
* the solver can still reject admitted views, so core landmarks and body
  coverage are checked again on the solved joints;
* one degraded frame makes the whole take a ``model_scenario`` that the
  publication projection refuses.

Checks raise explicitly, so ``python -O`` keeps them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from src.motion_capture.markerless_output_contract import MODEL_SCENARIO

from .acquisition_receipt import (
    AcquisitionReceipt,
    AcquisitionReceiptError,
    RigRegistry,
    detections_digest,
)
from .cameras import PinholeCamera
from .multiview_capture import DERIVED, MultiViewCapture
from .multiview_triangulation import (
    DEFAULT_GATE_PX,
    DEFAULT_SIGMA_PX,
    Array,
    DerivedJoints,
    ordered_cameras,
    triangulate_multiview,
)
from .triangulation_confidence_gate import (
    AUTHORITATIVE_COVERAGE,
    NonFiniteOrBoolInputError,
    TriangulationConfidenceGateError,
    TriangulationConfidenceInput,
    TriangulationConfidenceReport,
    TriangulationCoreCollapseError,
    evaluate_triangulation_confidence_gate,
)


@dataclass(frozen=True)
class LandmarkGate:
    """Take-level gate declaration; the frame fields are those of
    :class:`TriangulationConfidenceInput`, which validates them.

    ``coordinate_frame`` states the calibrated cameras' world frame.
    ``acquisition`` is the receipt that binds this take to its rig, re-verified
    against the capture before any frame is gated; ``registry`` is the declared
    set of rigs it is verified against (#17058). Neither is a
    ``TriangulationConfidenceInput`` field: they belong to the take, not a frame.
    """

    joint_names: tuple[str, ...]
    core_joints: tuple[str, ...]
    club_joints: tuple[str, ...]
    detector_tag: str
    coordinate_frame: str
    acquisition: AcquisitionReceipt
    registry: RigRegistry
    allow_monocular_fallback: bool = False


@dataclass(frozen=True)
class GatedTriangulation:
    """Gated joints of one take with the per-frame gate reports.

    Attributes:
        joints: Triangulated joints of the take.
        reports: One confidence-gate report per frame.
        acquisition: The verified receipt that binds the capture to its rig.
        detector_tag: Screened detector identifier declared on the take gate.
        coordinate_frame: World coordinate frame declared on the take gate.
    """

    joints: DerivedJoints
    reports: tuple[TriangulationConfidenceReport, ...]
    acquisition: AcquisitionReceipt
    detector_tag: str = ""
    coordinate_frame: str = ""

    @property
    def provenance_badge(self) -> str:
        """``derived``, or ``model_scenario`` when any frame is degraded."""
        return DERIVED if self.joints.publication_eligible else MODEL_SCENARIO


def _ray_directions(cameras: Sequence[PinholeCamera], pixels: Array) -> Array:
    """World ray through each ``(frames, cameras, joints, 2)`` pixel; NaN stays NaN."""
    homogeneous = np.concatenate([pixels, np.ones((*pixels.shape[:-1], 1))], axis=-1)
    back_projection = np.stack(
        [c.rotation_world_from_camera @ np.linalg.inv(c.matrix) for c in cameras]
    )
    rays: Array = np.einsum("cij,fckj->fcki", back_projection, homogeneous)
    return rays


def _checked_inputs(
    pixels: Array, confidence: Array, n_cameras: int, n_joints: int
) -> tuple[Array, Array]:
    """Refuse misshaped or non-real arrays before any coercion."""
    px, conf = np.asarray(pixels), np.asarray(confidence)
    if px.dtype.kind not in "iuf" or conf.dtype.kind not in "iuf":
        raise NonFiniteOrBoolInputError("pixels and confidence must be real arrays")
    if px.ndim != 4 or not px.shape[0] or px.shape[1:] != (n_cameras, n_joints, 2):
        raise NonFiniteOrBoolInputError(
            f"pixels must be (frames, {n_cameras}, {n_joints}, 2), got {px.shape}"
        )
    if conf.shape != px.shape[:3]:
        raise NonFiniteOrBoolInputError(
            f"confidence must be {px.shape[:3]}, got {conf.shape}"
        )
    return px.astype(np.float64), conf.astype(np.float64)


def _gate_frames(
    pixels: Array, confidence: Array, rays: Array, sigma_px: float, gate: LandmarkGate
) -> tuple[TriangulationConfidenceReport, ...]:
    observed: npt.NDArray[np.bool_] = np.logical_not(np.isnan(pixels).all(axis=-1))
    reports = []
    for frame, seen in enumerate(observed):
        try:
            report = evaluate_triangulation_confidence_gate(
                TriangulationConfidenceInput(
                    keypoints_uv=pixels[frame],
                    confidences=confidence[frame],
                    uncertainty_px=np.where(seen, sigma_px, np.nan),
                    observed_mask=seen,
                    camera_ray_dirs=rays[frame],
                    joint_names=gate.joint_names,
                    core_joints=gate.core_joints,
                    club_joints=gate.club_joints,
                    coordinate_frame=gate.coordinate_frame,
                    detector_tag=gate.detector_tag,
                    allow_monocular_fallback=gate.allow_monocular_fallback,
                )
            )
        except TriangulationConfidenceGateError as exc:
            raise type(exc)(f"frame {frame}: {exc}") from exc
        reports.append(report)
    return tuple(reports)


def _solved_take_is_authoritative(joints: DerivedJoints, gate: LandmarkGate) -> bool:
    """Whether every frame keeps authoritative body coverage after the solve.

    Raises:
        TriangulationCoreCollapseError: the solver rejected a core landmark.
    """
    solved = joints.ok_mask
    for k, name in enumerate(gate.joint_names):
        if name in gate.core_joints and not solved[:, k].all():
            frame = int(np.argmin(solved[:, k]))
            raise TriangulationCoreCollapseError(
                f"frame {frame}: solver rejected core landmark {name!r}"
            )
    body = [k for k, n in enumerate(gate.joint_names) if n not in gate.club_joints]
    return bool((solved[:, body].mean(axis=1) >= AUTHORITATIVE_COVERAGE).all())


def triangulate_gated_multiview(
    capture: MultiViewCapture,
    cameras: Sequence[PinholeCamera],
    pixels: Array,
    confidence: Array,
    gate: LandmarkGate,
    *,
    gate_px: float = DEFAULT_GATE_PX,
    sigma_px: float = DEFAULT_SIGMA_PX,
    max_rms_px: float | None = None,
) -> GatedTriangulation:
    """Gate every frame of a WP-3 take, then triangulate the admitted views.

    Preconditions: ``pixels`` is ``(frames, cameras, joints, 2)`` in capture
    stream order with NaN pairs for missing detections; ``confidence`` is
    ``(frames, cameras, joints)``; ``gate`` carries an acquisition receipt that
    verifies against ``capture`` and its declared rig registry. Postcondition:
    ``joints``
    is publication eligible only when the acquisition binding holds and every
    frame is authoritative before and after the solve. Caller arrays are never
    mutated.

    Raises:
        AcquisitionBindingError: the receipt is absent, unregistered, expired,
            mismatched or forged, or an identifier names a restricted source.
        TriangulationConfidenceGateError: a frame breaks the gate contract, or
            its core landmarks or body coverage collapse.
    """
    if not isinstance(gate.acquisition, AcquisitionReceipt):
        raise AcquisitionReceiptError(
            "receipt_missing",
            "a publication-eligible take carries an acquisition receipt bound "
            "to its capture and declared rig",
        )
    ordered = ordered_cameras(capture, cameras)
    px, conf = _checked_inputs(pixels, confidence, len(ordered), len(gate.joint_names))
    take_sha256 = detections_digest(px, conf)
    gate.acquisition.verify(capture, gate.registry, take_sha256)
    reports = _gate_frames(px, conf, _ray_directions(ordered, px), sigma_px, gate)
    used = np.stack([r.admitted_view_mask & r.triangulable_mask for r in reports])
    joints = triangulate_multiview(
        capture,
        ordered,
        np.where(used[..., None], px, np.nan),
        joint_names=gate.joint_names,
        confidence=np.where(used, conf, 0.0),
        gate_px=gate_px,
        sigma_px=sigma_px,
        max_rms_px=max_rms_px,
    )
    eligible = _solved_take_is_authoritative(joints, gate) and all(
        r.publication_eligible for r in reports
    )
    return GatedTriangulation(
        replace(joints, publication_eligible=eligible, detections_sha256=take_sha256),
        reports,
        gate.acquisition,
        detector_tag=gate.detector_tag,
        coordinate_frame=gate.coordinate_frame,
    )
