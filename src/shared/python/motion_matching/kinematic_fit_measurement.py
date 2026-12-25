"""Build the kinematic-fit receipt from two inverse-kinematics runs (Refs #15296).

#15296 asks for the marker RMS residual over the swing before and after fitting
the subject's dimensions, and for the residual per segment. The pipeline writes
each run's per-marker errors to ``ik_trajectory.npz``; this module turns the
run before and the run after into the sealed receipt that
:mod:`kinematic_fit_receipt` gates, so no number is copied by hand.

Phases, in frames of the capture:

* ``address``: the address frame alone;
* ``to_impact``: address frame to impact frame, both included;
* ``whole_swing``: every frame of the capture.

RMS is ``sqrt(mean(e**2))`` over the valid samples of the phase, ``e`` being the
marker position error in metres. Both runs must have the same times and the
same valid samples: an RMS over fewer markers is not a smaller residual. The
result is kinematic only and qualifies nothing about forward dynamics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching import kinematic_fit_receipt as gate
from src.shared.python.motion_matching.marker_elbow_flexion import (
    MarkerElbowFlexion,
    elbow_flexion_receipt_rows,
)
from src.shared.python.motion_matching.tour_capture_contract import MARKER_SEGMENTS

Array = NDArray[np.float64]
_RUN_KEYS = ("time_s", "errors_m", "valid")


def validate_marker_mask(raw_valid: Any) -> NDArray[np.bool_]:
    """Validate and normalize a marker validity mask to a Boolean ndarray.

    Preconditions: ``raw_valid`` is a Boolean array or a real numeric
    (signed/unsigned integer or floating) array whose entries are all finite
    and binary (``0`` or ``1``); masked, object, complex, string, non-finite,
    and nonbinary inputs raise ``ValueError`` before any indexing or
    comparison. Postcondition: returns an independent ``np.bool_`` ndarray
    selecting only the indicated samples.
    """
    if np.ma.isMaskedArray(raw_valid):
        raise ValueError("valid mask must not be a masked array")
    try:
        mask = np.asarray(raw_valid)
    except ValueError as exc:
        raise ValueError(
            "valid mask must be a regular boolean or binary numeric array"
        ) from exc
    if mask.dtype == np.bool_:
        return np.array(mask, dtype=np.bool_, copy=True)
    if mask.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"valid mask must be boolean or binary numeric, got dtype {mask.dtype}"
        )
    if not (np.isfinite(mask).all() and np.all((mask == 0) | (mask == 1))):
        raise ValueError("valid mask must contain only finite binary values (0 or 1)")
    return np.asarray(mask == 1, dtype=np.bool_)


@dataclass(frozen=True, init=False)
class IkRun:
    """Marker error magnitudes of one inverse-kinematics run.

    ``errors_m`` and ``valid`` are ``(frames, markers)`` and ``time_s`` is
    ``(frames,)``. ``valid`` must satisfy :func:`validate_marker_mask` and is
    stored as ``np.bool_`` before any indexing or comparison. Every valid
    error is finite and non-negative (``ValueError`` otherwise); invalid
    samples may hold ``nan``.
    """

    time_s: Array
    errors_m: Array
    valid: NDArray[np.bool_]

    def __init__(self, time_s: Array, errors_m: Array, valid: Any) -> None:
        normalized_valid = validate_marker_mask(valid)
        if errors_m.ndim != 2 or normalized_valid.shape != errors_m.shape:
            raise ValueError("errors_m and valid must share shape (frames, markers)")
        if time_s.shape != errors_m.shape[:1]:
            raise ValueError("time_s must have shape (frames,)")
        sample = errors_m[normalized_valid]
        if not np.isfinite(sample).all() or (sample < 0.0).any():
            raise ValueError("every valid marker error must be finite and non-negative")
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "errors_m", errors_m)
        object.__setattr__(self, "valid", normalized_valid)

    def covers_same_samples(self, other: IkRun) -> bool:
        """Whether both runs have equal times and equal valid samples."""
        return np.array_equal(self.time_s, other.time_s) and np.array_equal(
            self.valid, other.valid
        )

    def for_markers(self, columns: Sequence[int]) -> IkRun:
        """The same run restricted to the marker ``columns``."""
        cols = list(columns)
        return IkRun(self.time_s, self.errors_m[:, cols], self.valid[:, cols])

    def rms_m(self, frames: slice = slice(None)) -> float:
        """RMS error over the valid samples of ``frames`` (at least one)."""
        sample = self.errors_m[frames][self.valid[frames]]
        if not sample.size:
            raise ValueError("no valid marker sample to average")
        return float(np.sqrt(np.mean(sample**2)))


def load_ik_run(path: Path) -> IkRun:
    """Read a pipeline ``ik_trajectory.npz`` under the shared mask contract.

    Raises ``ValueError`` if a required key is absent, the validity mask fails
    :func:`validate_marker_mask`, or any valid error is non-finite or negative.
    """
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _RUN_KEYS if key not in data]
        if missing:
            raise ValueError(f"trajectory file lacks {missing}")
        return IkRun(
            time_s=np.asarray(data["time_s"], dtype=float),
            errors_m=np.asarray(data["errors_m"], dtype=float),
            valid=data["valid"],
        )


def _check_comparable(before: IkRun, after: IkRun) -> None:
    if not before.covers_same_samples(after):
        raise ValueError("both runs must cover the same frames and markers")


def marker_rms_phase_rows(
    before: IkRun, after: IkRun, *, address_frame: int, impact_frame: int
) -> dict[str, dict[str, Any]]:
    """``marker_rms_phases`` rows of the receipt.

    Preconditions: the runs cover the same samples, ``0 <= address_frame <
    impact_frame < frames`` and each phase has a valid marker (``ValueError``
    otherwise). Postcondition: one row per ``RMS_PHASES`` entry; ``n_frames``
    counts the frames of the phase with at least one valid marker.
    """
    _check_comparable(before, after)
    if not 0 <= address_frame < impact_frame < len(before.time_s):
        raise ValueError("need 0 <= address_frame < impact_frame < frames")
    spans = {
        "whole_swing": slice(None),
        "address": slice(address_frame, address_frame + 1),
        "to_impact": slice(address_frame, impact_frame + 1),
    }
    rows: dict[str, dict[str, Any]] = {}
    for phase in gate.RMS_PHASES:
        span = spans[phase]
        n_frames = int(before.valid[span].any(axis=1).sum())
        if not n_frames:
            raise ValueError(f"{phase} has no valid marker")
        rows[phase] = {
            "n_frames": n_frames,
            "rms_before_m": before.rms_m(span),
            "rms_after_m": after.rms_m(span),
        }
    return rows


def marker_rms_segment_rows(
    before: IkRun, after: IkRun, labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Whole-swing marker RMS per body segment before and after the fit.

    ``labels`` names the marker columns in order. Preconditions: the runs cover
    the same samples and there is one label per column (``ValueError``
    otherwise). A segment with no valid marker is left out, not reported as 0.
    """
    _check_comparable(before, after)
    if len(labels) != before.valid.shape[1]:
        raise ValueError("labels must name every marker column")
    rows: dict[str, dict[str, float]] = {}
    for segment, members in MARKER_SEGMENTS.items():
        columns = [i for i, label in enumerate(labels) if label in members]
        if before.valid[:, columns].any():
            rows[segment] = {
                "rms_before_m": before.for_markers(columns).rms_m(),
                "rms_after_m": after.for_markers(columns).rms_m(),
            }
    return rows


def build_kinematic_fit_receipt(
    before: IkRun,
    after: IkRun,
    *,
    preset_id: str,
    labels: Sequence[str],
    marker_elbow: Mapping[str, MarkerElbowFlexion],
    model_elbow_rad: Mapping[str, float],
    tolerances: gate.KinematicFitTolerances | None = None,
) -> dict[str, Any]:
    """Sealed receipt of the fit, or an error when the fit is not acceptable.

    The address and impact frames are those of ``marker_elbow``, so the angles
    and the RMS phases refer to the same events. ``tolerances`` defaults to the
    shared config. Raises ``ValueError`` for runs that cannot be compared and
    ``KinematicFitReceiptError`` for a fit outside a named tolerance.
    Postcondition: the returned receipt passed
    :func:`kinematic_fit_receipt.evaluate_kinematic_fit_receipt`.
    """
    elbow_rows = elbow_flexion_receipt_rows(marker_elbow, model_elbow_rad)
    receipt: dict[str, Any] = {
        "schema_version": gate.SCHEMA_VERSION,
        "issue_ref": "#15296",
        "preset_id": preset_id,
        "coordinate_frame": "z_up_rh",
        "units": "SI",
        "contains_raw_capture": False,
        "qualification_scope": {
            "kinematic_fit_accepted": True,
            "forward_dynamics_qualified": False,
        },
        "lead_elbow_flexion": elbow_rows,
        "marker_rms_phases": marker_rms_phase_rows(
            before,
            after,
            address_frame=marker_elbow["address"].event_frame,
            impact_frame=marker_elbow["impact"].event_frame,
        ),
        "marker_rms_segments": marker_rms_segment_rows(before, after, labels),
    }
    receipt[gate.SEAL_KEY] = gate.canonical_receipt_sha256(receipt)
    gate.evaluate_kinematic_fit_receipt(
        receipt, tolerances or gate.load_kinematic_fit_tolerances()
    )
    return receipt
