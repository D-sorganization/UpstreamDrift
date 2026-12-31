"""WP-3 acquisition receipt: the capture-to-rig binding behind publication (#17058).

A declared ``origin`` string and a screened ``detector_tag`` are assertions a
caller can write; neither is bound to the take that produced the data. This
module supplies the missing evidence: an :class:`AcquisitionReceipt` that names
the rig, the session, the per-stream camera assignment and the capture
timestamps, the sha256 of the take's detections, and a sha256 digest sealing
those fields with the capture's own stream metadata. :meth:`AcquisitionReceipt.verify` recomputes that digest from the
:class:`~.multiview_capture.MultiViewCapture` being published and refuses a
missing, expired, unregistered, mismatched or forged receipt.

Binding is not authentication: ``frozen=True`` stops attribute assignment, not
construction, so any caller can build a receipt of the right shape. The digest
only proves that the record is unaltered and names this capture and detections,
and that the rig is declared in :class:`RigRegistry`; where the rig itself came
from stays a separate claim, which the declared ``ReleaseGates.origin`` still
carries as a secondary assertion.

Restricted benchmark tokens are screened on every identifier that crosses this
boundary -- capture camera ids, receipt stream names, registered rig camera
ids, and the receipt's and rig's ``rig_id`` and ``session_id`` -- with case and
punctuation normalised, so ``H36M``, ``h-36-m`` and ``Human3.6M`` are refused
alongside ``h36m``.

Every guard is an explicit ``raise`` so ``python -O`` keeps it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from .multiview_capture import (
    DEFAULT_SYNC_TOLERANCE_FRAMES,
    CameraStream,
    MultiViewCapture,
)

RESTRICTED_BENCHMARK_TOKENS = (
    "smpl",
    "smplx",
    "smplh",
    "gvhmr",
    "wham",
    "h36m",
    "human36m",
    "amass",
)
DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")


class AcquisitionBindingError(ValueError):
    """Publication evidence is not bound to the capture it claims.

    Attributes:
        reason: Machine-readable refusal code, e.g. ``receipt_digest_mismatch``.
        detail: Human-readable explanation of what failed.
    """

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"acquisition receipt refused ({reason}): {detail}")


class AcquisitionReceiptError(AcquisitionBindingError):
    """The receipt is malformed, expired, unregistered or mismatched."""


class RestrictedCaptureIdentifierError(AcquisitionBindingError):
    """An identifier names a restricted benchmark source."""


def restricted_token_hits(text: str) -> tuple[str, ...]:
    """Restricted benchmark tokens named by ``text`` after case/punctuation folding."""
    normalized = _NON_ALNUM_RE.sub("", text.lower())
    return tuple(tok for tok in RESTRICTED_BENCHMARK_TOKENS if tok in normalized)


def screen_identifiers(label: str, values: Sequence[str]) -> None:
    """Refuse any identifier that names a restricted benchmark source.

    Precondition: ``values`` are strings. Postcondition: returns only when no
    value folds onto a token in :data:`RESTRICTED_BENCHMARK_TOKENS`.

    Raises:
        RestrictedCaptureIdentifierError: an identifier is contaminated.
    """
    contaminated = {
        str(value): restricted_token_hits(str(value))
        for value in values
        if restricted_token_hits(str(value))
    }
    if contaminated:
        raise RestrictedCaptureIdentifierError(
            "restricted_identifier",
            f"restricted benchmark token(s) in {label}: {contaminated}",
        )


def streams_digest(streams: Sequence[CameraStream]) -> str:
    """sha256 over the canonical stream metadata of one capture.

    Postcondition: order-sensitive over ``streams``; covers camera id, rate,
    shutter and every frame timestamp, so a re-timed or re-assigned take has a
    different digest.
    """
    payload = [
        [
            stream.camera_id,
            float(stream.fps),
            stream.shutter,
            [float(t) for t in stream.frame_times_s],
        ]
        for stream in streams
    ]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def detections_digest(
    pixels: npt.ArrayLike, confidence: npt.ArrayLike | None = None
) -> str:
    """sha256 over one take's detections, so a receipt names its data.

    Preconditions: ``pixels`` is ``(frames, cameras, joints, 2)``;
    ``confidence`` is ``(frames, cameras, joints)``, all ones when omitted.
    Postcondition: covers both shapes and every value; NaN payloads are folded.

    Raises:
        AcquisitionReceiptError: ``pixels`` is not a detection array.
    """
    px = np.asarray(pixels, dtype="<f8")
    if px.ndim != 4 or px.shape[-1] != 2:
        raise AcquisitionReceiptError(
            "detections_malformed",
            f"pixels must be (frames, cameras, joints, 2), got {px.shape}",
        )
    conf = (
        np.ones(px.shape[:3], dtype="<f8")
        if confidence is None
        else np.asarray(confidence, dtype="<f8")
    )
    hasher = hashlib.sha256()
    for array in (px, conf):
        hasher.update(repr(array.shape).encode("ascii"))
        hasher.update(np.where(np.isnan(array), np.nan, array).astype("<f8").tobytes())
    return hasher.hexdigest()


@dataclass(frozen=True)
class RigRegistration:
    """One declared rig: its identity and the cameras it is allowed to own.

    Attributes:
        rig_id: Stable rig identity, e.g. ``rig-lab-upright``.
        camera_ids: The rig's camera identifiers; a capture must match the set.
    """

    rig_id: str
    camera_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse a blank rig id, duplicate cameras or contaminated ids."""
        if not isinstance(self.rig_id, str) or not self.rig_id.strip():
            raise AcquisitionReceiptError(
                "rig_registration_malformed", "rig_id must be a non-empty string"
            )
        screen_identifiers("rig_id", (self.rig_id,))
        cameras = tuple(self.camera_ids)
        if not cameras or len(set(cameras)) != len(cameras):
            raise AcquisitionReceiptError(
                "rig_registration_malformed",
                f"rig {self.rig_id!r} must declare distinct camera ids",
            )
        if not all(isinstance(cam, str) and cam.strip() for cam in cameras):
            raise AcquisitionReceiptError(
                "rig_registration_malformed",
                f"rig {self.rig_id!r} camera ids must be non-empty strings",
            )
        screen_identifiers(f"rig {self.rig_id!r} camera_ids", cameras)
        object.__setattr__(self, "camera_ids", cameras)


@dataclass(frozen=True)
class RigRegistry:
    """The caller's declared rigs; a receipt for an undeclared rig is forged.

    Attributes:
        rigs: One :class:`RigRegistration` per known rig.
    """

    rigs: tuple[RigRegistration, ...]

    def __post_init__(self) -> None:
        """Refuse duplicate rig ids and non-registration entries."""
        rigs = tuple(self.rigs)
        if not rigs:
            raise AcquisitionReceiptError(
                "rig_registry_empty", "a declared rig registry needs at least one rig"
            )
        if not all(isinstance(rig, RigRegistration) for rig in rigs):
            raise AcquisitionReceiptError(
                "rig_registry_malformed", "registry entries must be RigRegistration"
            )
        ids = [rig.rig_id for rig in rigs]
        if len(set(ids)) != len(ids):
            raise AcquisitionReceiptError(
                "rig_registry_malformed", f"duplicate rig ids in registry: {ids}"
            )
        object.__setattr__(self, "rigs", rigs)

    def for_rig(self, rig_id: str) -> RigRegistration:
        """The declared registration for ``rig_id``.

        Raises:
            AcquisitionReceiptError: the registry never declared that rig.
        """
        for rig in self.rigs:
            if rig.rig_id == rig_id:
                return rig
        raise AcquisitionReceiptError(
            "rig_unregistered",
            f"rig {rig_id!r} is not declared in the acquisition rig registry",
        )


@dataclass(frozen=True)
class AcquisitionReceipt:
    """Evidence that one declared rig acquired exactly this capture.

    Attributes:
        rig_id: Identity of the rig that acquired the take.
        session_id: Acquisition session identity inside that rig.
        assignments: ``(camera_id, stream_name)`` per stream, one per camera.
        captured_at_s: First-frame instant of each assigned stream, seconds.
        expires_at_s: Capture-clock instant the receipt stops covering.
        detections_sha256: :func:`detections_digest` of the take.
        digest: sha256 over every field above and the capture's stream metadata.
    """

    rig_id: str
    session_id: str
    assignments: tuple[tuple[str, str], ...]
    captured_at_s: tuple[float, ...]
    expires_at_s: float
    detections_sha256: str
    digest: str

    def __post_init__(self) -> None:
        """Validate shape and canonical order; screening happens on verification."""
        if not isinstance(self.rig_id, str) or not self.rig_id.strip():
            raise AcquisitionReceiptError(
                "receipt_malformed", "rig_id must be a non-empty string"
            )
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise AcquisitionReceiptError(
                "receipt_malformed", "session_id must be a non-empty string"
            )
        assignments = tuple(tuple(pair) for pair in self.assignments)
        if not assignments:
            raise AcquisitionReceiptError(
                "receipt_malformed", "assignments must name at least one stream"
            )
        for pair in assignments:
            if len(pair) != 2:
                raise AcquisitionReceiptError(
                    "receipt_malformed",
                    f"assignments entries must be (camera_id, stream_name), got {pair!r}",
                )
            camera_id, stream_name = pair
            if not isinstance(camera_id, str) or not isinstance(stream_name, str):
                raise AcquisitionReceiptError(
                    "receipt_malformed",
                    f"assignments entries must be strings, got {pair!r}",
                )
            if not camera_id.strip() or not stream_name.strip():
                raise AcquisitionReceiptError(
                    "receipt_malformed",
                    f"blank identifier in assignments entry {pair!r}",
                )
        cameras = [camera_id for camera_id, _ in assignments]
        if len(set(cameras)) != len(cameras):
            raise AcquisitionReceiptError(
                "receipt_malformed",
                f"assignments must assign each camera exactly once: {cameras}",
            )
        stamps = tuple(self.captured_at_s)
        if len(stamps) != len(assignments):
            raise AcquisitionReceiptError(
                "receipt_malformed",
                "captured_at_s must carry one timestamp per assigned stream",
            )
        if not all(
            isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t)
            for t in stamps
        ):
            raise AcquisitionReceiptError(
                "receipt_malformed", "captured_at_s must be finite real seconds"
            )
        if (
            not isinstance(self.expires_at_s, (int, float))
            or isinstance(self.expires_at_s, bool)
            or not math.isfinite(self.expires_at_s)
        ):
            raise AcquisitionReceiptError(
                "receipt_malformed", "expires_at_s must be finite real seconds"
            )
        for label, value in (
            ("detections_sha256", self.detections_sha256),
            ("digest", self.digest),
        ):
            if not isinstance(value, str) or DIGEST_PATTERN.fullmatch(value) is None:
                raise AcquisitionReceiptError(
                    "receipt_malformed", f"{label} must be a full lowercase sha256"
                )
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "captured_at_s", tuple(float(t) for t in stamps))

    @classmethod
    def for_capture(
        cls,
        *,
        rig_id: str,
        session_id: str,
        capture: MultiViewCapture,
        assignments: tuple[tuple[str, str], ...],
        expires_at_s: float,
        pixels: npt.ArrayLike,
        confidence: npt.ArrayLike | None = None,
    ) -> AcquisitionReceipt:
        """Issue the receipt for one capture; the digest is computed here.

        Preconditions: ``capture`` is a validated
        :class:`~.multiview_capture.MultiViewCapture` and ``assignments`` names
        its cameras in capture stream order; ``pixels`` and ``confidence`` are the
        take's detections. Postcondition: the receipt carries each stream's first
        frame, :func:`detections_digest` of the take and a digest sealing both
        with the receipt's own fields.
        """
        if not isinstance(capture, MultiViewCapture):
            raise AcquisitionReceiptError(
                "capture_unvalidated",
                "an acquisition receipt binds a validated multi-view capture",
            )
        ordered = tuple(capture.streams)
        pairs: list[tuple[str, str]] = []
        for pair in assignments:
            if len(pair) != 2:
                raise AcquisitionReceiptError(
                    "capture_assignment_mismatch",
                    f"assignments entries must be (camera_id, stream_name), got {pair!r}",
                )
            pairs.append((pair[0], pair[1]))
        if len(pairs) != len(ordered) or [camera_id for camera_id, _ in pairs] != [
            stream.camera_id for stream in ordered
        ]:
            raise AcquisitionReceiptError(
                "capture_assignment_mismatch",
                "assignments must name every capture stream, in capture order",
            )
        receipt = cls(
            rig_id=rig_id,
            session_id=session_id,
            assignments=tuple(pairs),
            captured_at_s=tuple(stream.start_s for stream in ordered),
            expires_at_s=float(expires_at_s),
            detections_sha256=detections_digest(pixels, confidence),
            digest="0" * 64,
        )
        return replace(receipt, digest=receipt._seal(ordered))

    def _seal(self, streams: Sequence[CameraStream]) -> str:
        """sha256 over the receipt's own fields and the capture stream metadata."""
        payload = [
            self.rig_id,
            self.session_id,
            self.assignments,
            self.captured_at_s,
            float(self.expires_at_s),
            self.detections_sha256,
            streams_digest(streams),
        ]
        blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def verify(
        self,
        capture: MultiViewCapture,
        registry: RigRegistry,
        detections_sha256: str,
    ) -> None:
        """Refuse unless this receipt binds ``capture`` and its detections.

        Checks, in order: the identifiers name no restricted source; the rig is
        declared and owns exactly these cameras; the receipt assigns exactly the
        capture's streams; the recorded first frames are the capture's; the
        receipt still covers the capture window; ``detections_sha256`` is the
        recorded one; the digest recomputes.

        Raises:
            AcquisitionReceiptError: the receipt is unregistered, mismatched,
                expired or forged.
            RestrictedCaptureIdentifierError: an identifier is contaminated.
        """
        if not isinstance(capture, MultiViewCapture):
            raise AcquisitionReceiptError(
                "capture_unvalidated",
                "an acquisition receipt binds a validated multi-view capture",
            )
        if not isinstance(registry, RigRegistry):
            raise AcquisitionReceiptError(
                "rig_registry_malformed",
                "a declared rig registry is required to verify a receipt",
            )
        streams = tuple(capture.streams)
        capture_ids = tuple(stream.camera_id for stream in streams)
        screen_identifiers("capture camera_id", capture_ids)
        screen_identifiers(
            "acquisition receipt stream name",
            tuple(name for _, name in self.assignments),
        )
        screen_identifiers("acquisition receipt rig_id", (self.rig_id,))
        screen_identifiers("acquisition receipt session_id", (self.session_id,))
        registered = registry.for_rig(self.rig_id)
        if set(registered.camera_ids) != set(capture_ids):
            raise AcquisitionReceiptError(
                "capture_rig_mismatch",
                f"rig {self.rig_id!r} declares cameras "
                f"{sorted(registered.camera_ids)}, the capture has {sorted(capture_ids)}",
            )
        receipt_ids = tuple(camera_id for camera_id, _ in self.assignments)
        absent = sorted(set(receipt_ids) - set(capture_ids))
        if absent:
            raise AcquisitionReceiptError(
                "receipt_stream_absent",
                f"acquisition receipt stream(s) absent from the capture: {absent}",
            )
        missing = sorted(set(capture_ids) - set(receipt_ids))
        if missing:
            raise AcquisitionReceiptError(
                "receipt_stream_missing",
                f"capture stream(s) missing from the acquisition receipt: {missing}",
            )
        by_id = {stream.camera_id: stream for stream in streams}
        tolerance = DEFAULT_SYNC_TOLERANCE_FRAMES / capture.fps
        for (camera_id, _), recorded in zip(
            self.assignments, self.captured_at_s, strict=True
        ):
            if abs(by_id[camera_id].start_s - recorded) > tolerance:
                raise AcquisitionReceiptError(
                    "receipt_timestamp_mismatch",
                    f"receipt timestamp {recorded} does not match the capture "
                    f"stream {camera_id!r} first frame {by_id[camera_id].start_s}",
                )
        end_s = capture.start_s + (capture.frames - 1) / capture.fps
        if end_s > self.expires_at_s + tolerance:
            raise AcquisitionReceiptError(
                "receipt_expired",
                f"acquisition receipt covers up to {self.expires_at_s} s, the "
                f"capture ends at {end_s} s",
            )
        if detections_sha256 != self.detections_sha256:
            raise AcquisitionReceiptError(
                "receipt_detections_mismatch",
                "the detections are not the ones this receipt was issued for",
            )
        if self._seal(streams) != self.digest:
            raise AcquisitionReceiptError(
                "receipt_digest_mismatch",
                "receipt digest does not match the recomputed receipt fields and "
                "stream metadata; the record is forged or was altered",
            )
