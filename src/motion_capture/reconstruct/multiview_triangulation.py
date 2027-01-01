"""WP-3 multi-view triangulation into derived 3-D joints (#16390).

A validated :class:`~.multiview_capture.MultiViewCapture` (4-8 synchronized
global-shutter streams) plus one calibrated pinhole camera per stream and
per-view 2-D detections triangulate, frame by frame and joint by joint,
through :func:`~.geometry.triangulate`. A joint seen by fewer than two usable
views, or inconsistent beyond ``max_rms_px``, fails closed to NaN instead of
publishing a confident-looking point.

Authority under ADR 0041: the capture streams are ``observed``; every joint
triangulated from them is ``derived`` and can never be rebadged ``observed``.
:meth:`DerivedJoints.derived_kinematics_payload` is the sanitized UpstreamDrift
side of that boundary: derived badge, no camera ids. It is an intermediate
payload, not an AffineDrift publication manifest; a later WP-3 publication
slice wraps it into ``affinedrift/mocap-publication-projection/v1`` once the
ADR-0001 release gates (privacy/security approval, source and artifact locks)
hold for the take.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

from .acquisition_receipt import detections_digest
from .cameras import PinholeCamera
from .geometry import triangulate
from .multiview_capture import DERIVED, MultiViewCapture

Array: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.intp]
DERIVED_KINEMATICS_SCHEMA = "upstreamdrift/mocap-derived-kinematics/v1"
DEFAULT_GATE_PX = 8.0
DEFAULT_SIGMA_PX = 1.0


@dataclass(frozen=True)
class DerivedJoints:
    """Triangulated joints of one WP-3 take, badged ``derived``.

    Attributes:
        capture: The validated multi-view capture these joints come from.
        joint_names: One name per joint dimension.
        times_s: ``(frames,)`` common-timeline timestamps in seconds.
        positions_m: ``(frames, joints, 3)`` world positions; NaN where a
            joint could not be triangulated from at least two views.
        rms_px: ``(frames, joints)`` reprojection RMS of contributing views;
            NaN where the joint is not ok.
        contributing_views: ``(frames, joints)`` contributing view counts.
        authority: Always :data:`DERIVED`.
        publication_eligible: False once the confidence gate degrades the
            take; such joints have no derived payload and cannot be published.
        detections_sha256: Digest of the take's input detections, matched
            against the acquisition receipt at publication; never published.
    """

    capture: MultiViewCapture
    joint_names: tuple[str, ...]
    times_s: Array
    positions_m: Array
    rms_px: Array
    contributing_views: IntArray
    authority: str = DERIVED
    publication_eligible: bool = True
    detections_sha256: str = ""

    def __post_init__(self) -> None:
        """Enforce shapes, finite times and the derived authority badge."""
        require(
            self.authority == DERIVED,
            "triangulated joints are derived, never observed",
            self.authority,
        )
        if type(self.publication_eligible) is not bool:
            raise ValueError("publication_eligible must be a bool")
        require(len(self.joint_names) >= 1, "at least one joint is required")
        require(
            len(set(self.joint_names)) == len(self.joint_names),
            "joint names must be unique",
            self.joint_names,
        )
        times = np.asarray(self.times_s, dtype=float)
        positions = np.asarray(self.positions_m, dtype=float)
        rms = np.asarray(self.rms_px, dtype=float)
        counts = np.asarray(self.contributing_views, dtype=np.intp)
        frames, joints = (
            times.shape[0] if times.ndim == 1 else -1,
            len(self.joint_names),
        )
        require(
            times.ndim == 1 and times.size >= 1 and bool(np.isfinite(times).all()),
            "times_s must be a finite 1-D series",
            times.shape,
        )
        require(
            positions.shape == (frames, joints, 3),
            "positions_m must be (frames, joints, 3)",
            positions.shape,
        )
        require(
            rms.shape == (frames, joints), "rms_px must be (frames, joints)", rms.shape
        )
        require(
            counts.shape == (frames, joints),
            "contributing_views must be (frames, joints)",
            counts.shape,
        )
        require(
            bool(((counts >= 0) & (counts <= len(self.capture.streams))).all()),
            "contributing_views must fit the capture",
            counts,
        )
        ok = self._ok(positions, counts)
        require(
            bool(np.isfinite(positions[ok]).all()) if ok.any() else True,
            "ok joints must have finite positions",
        )
        require(
            bool(np.isnan(positions[~ok]).all()) if (~ok).any() else True,
            "non-ok joints must be NaN, never a guessed point",
        )
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "rms_px", rms)
        object.__setattr__(self, "contributing_views", counts)

    @staticmethod
    def _ok(positions: Array, counts: IntArray) -> npt.NDArray[np.bool_]:
        return (counts >= 2) & np.isfinite(positions).all(axis=-1)

    @property
    def ok_mask(self) -> npt.NDArray[np.bool_]:
        """``(frames, joints)`` True where the joint was triangulated."""
        return self._ok(self.positions_m, self.contributing_views)

    @property
    def coverage(self) -> float:
        """Fraction of frame-joints that were triangulated."""
        return float(self.ok_mask.mean())

    def derived_kinematics_payload(self) -> dict[str, object]:
        """Sanitized UpstreamDrift-side joint payload: derived badge, no camera ids.

        Missing joints publish as ``None``; camera identities and per-view
        residuals stay on the UpstreamDrift side of the ADR-0001 boundary.
        This is an intermediate payload, not an AffineDrift publication
        manifest; the later WP-3 publication slice wraps it into
        ``affinedrift/mocap-publication-projection/v1`` with the artifact and
        source locks that schema requires. Raises ``ValueError`` for a take
        the confidence gate degraded, which is a ``model_scenario``.
        """
        if not self.publication_eligible:
            raise ValueError("the confidence gate degraded this take; not derived")
        positions: list[list[list[float] | None]] = []
        for frame in range(self.positions_m.shape[0]):
            row: list[list[float] | None] = []
            for joint in range(self.positions_m.shape[1]):
                if self.ok_mask[frame, joint]:
                    row.append([float(v) for v in self.positions_m[frame, joint]])
                else:
                    row.append(None)
            positions.append(row)
        return {
            "schema": DERIVED_KINEMATICS_SCHEMA,
            "authority": DERIVED,
            "fps": float(self.capture.fps),
            "frames": int(self.positions_m.shape[0]),
            "joint_names": list(self.joint_names),
            "times_s": [float(t) for t in self.times_s],
            "positions_m": positions,
            "contributing_views": [
                [int(c) for c in row] for row in self.contributing_views
            ],
        }


def ordered_cameras(
    capture: MultiViewCapture, cameras: Sequence[PinholeCamera]
) -> list[PinholeCamera]:
    """Cameras reordered to capture stream order; ids must match exactly."""
    stream_ids = [s.camera_id for s in capture.streams]
    by_id = {c.camera_id: c for c in cameras}
    require(
        len(by_id) == len(cameras) and set(by_id) == set(stream_ids),
        "one calibrated camera per capture stream is required",
        (stream_ids, [c.camera_id for c in cameras]),
    )
    return [by_id[cid] for cid in stream_ids]


def triangulate_multiview(
    capture: MultiViewCapture,
    cameras: Sequence[PinholeCamera],
    pixels: Array,
    *,
    joint_names: Sequence[str] | None = None,
    confidence: Array | None = None,
    gate_px: float = DEFAULT_GATE_PX,
    sigma_px: float = DEFAULT_SIGMA_PX,
    max_rms_px: float | None = None,
) -> DerivedJoints:
    """Triangulate every joint of a WP-3 take into derived 3-D positions.

    Preconditions: ``pixels`` is ``(frames, cameras, joints, 2)`` aligned to
    the capture streams, with ``frames <= capture.frames``; NaN pixels mark a
    missing detection. ``confidence``, when given, is ``(frames, cameras,
    joints)`` within [0, 1]. Postcondition: joints with fewer than two
    contributing views, or RMS above ``max_rms_px`` when given, are NaN.
    """
    require(gate_px > 0, "gate_px must be positive", gate_px)
    require(sigma_px > 0, "sigma_px must be positive", sigma_px)
    require(
        max_rms_px is None or max_rms_px > 0,
        "max_rms_px must be positive when given",
        max_rms_px,
    )
    ordered = ordered_cameras(capture, cameras)
    px = np.asarray(pixels, dtype=float)
    require(
        px.ndim == 4 and px.shape[-1] == 2,
        "pixels must be (frames, cameras, joints, 2)",
        px.shape,
    )
    frames, n_cameras, joints_n, _ = px.shape
    require(
        n_cameras == len(ordered),
        "one pixel set per camera",
        (px.shape, len(ordered)),
    )
    require(
        1 <= frames <= capture.frames,
        "frames must fit the capture",
        (frames, capture.frames),
    )
    require(joints_n >= 1, "at least one joint is required", px.shape)
    conf = (
        np.ones((frames, n_cameras, joints_n))
        if confidence is None
        else np.asarray(confidence, dtype=float)
    )
    require(
        conf.shape == (frames, n_cameras, joints_n),
        "confidence must be (frames, cameras, joints)",
        conf.shape,
    )
    require(
        bool(np.isfinite(conf).all()) and bool(((conf >= 0) & (conf <= 1)).all()),
        "confidence must be finite within [0, 1]",
        conf,
    )
    names = (
        tuple(f"joint_{j}" for j in range(joints_n))
        if joint_names is None
        else tuple(joint_names)
    )
    require(len(names) == joints_n, "one joint name per joint", (names, joints_n))

    positions = np.full((frames, joints_n, 3), np.nan)
    rms = np.full((frames, joints_n), np.nan)
    counts = np.zeros((frames, joints_n), dtype=np.intp)
    for f in range(frames):
        for j in range(joints_n):
            result = triangulate(
                ordered, px[f, :, j], conf[f, :, j], gate_px=gate_px, sigma_px=sigma_px
            )
            counts[f, j] = len(result.contributing)
            if not result.ok or result.rms_px is None:
                continue
            if max_rms_px is not None and result.rms_px > max_rms_px:
                counts[f, j] = len(result.contributing)
                continue
            positions[f, j] = result.point_m
            rms[f, j] = result.rms_px
    times = capture.start_s + np.arange(frames) / capture.fps
    return DerivedJoints(
        capture=capture,
        joint_names=names,
        times_s=times,
        positions_m=positions,
        rms_px=rms,
        contributing_views=counts,
        authority=DERIVED,
        detections_sha256=detections_digest(px, conf),
    )
