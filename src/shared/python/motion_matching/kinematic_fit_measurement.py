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


def _validate_errors_array(errors_m: Any) -> Array:
    """Validate ``errors_m`` is a 2-D real numeric array and convert to float64."""
    raw = np.asarray(errors_m)
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"errors_m must be a real numeric array, got dtype {raw.dtype!r}"
        )
    if raw.ndim != 2:
        raise ValueError("errors_m and valid must share shape (frames, markers)")
    return np.asarray(raw, dtype=np.float64)


def _validate_time_array(time_s: Any, frames: int) -> Array:
    """Validate ``time_s`` is a 1-D finite real numeric array of length ``frames``."""
    raw = np.asarray(time_s)
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"time_s must be a real numeric array, got dtype {raw.dtype!r}"
        )
    if raw.shape != (frames,):
        raise ValueError("time_s must have shape (frames,)")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("time_s must be finite")
    return arr


def validate_marker_mask(
    valid: Any, expected_shape: tuple[int, ...] | None = None
) -> NDArray[np.bool_]:
    """Validate and normalize a 2-D marker validity mask to ``bool``.

    Single mask contract shared by direct :class:`IkRun` construction and
    :func:`load_ik_run`. Preserves Boolean masks and converts finite binary
    numeric masks (``0``/``1`` integers or ``0.0``/``1.0`` real floats) to
    ``NDArray[np.bool_]``. Refuses nonnumeric, object, complex, non-finite,
    nonbinary, wrong-shape, empty, or all-False masks with ``ValueError``
    before any indexing or comparison.
    """
    raw = np.asarray(valid)
    if raw.ndim != 2 or (expected_shape is not None and raw.shape != expected_shape):
        raise ValueError("errors_m and valid must share shape (frames, markers)")
    kind = raw.dtype.kind
    mask: NDArray[np.bool_]
    if kind == "b":
        mask = np.array(raw, dtype=np.bool_, copy=True)
    elif kind in ("i", "u", "f"):
        if kind == "f" and not np.isfinite(raw).all():
            raise ValueError(
                "valid mask must contain only finite binary values (0 or 1)"
            )
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("valid mask must contain only binary values (0 or 1)")
        mask = np.asarray(raw == 1, dtype=np.bool_)
    else:
        raise ValueError(
            f"valid mask must be boolean or binary numeric, got dtype {raw.dtype!r}"
        )
    if mask.size == 0:
        raise ValueError("valid mask must be non-empty")
    if not mask.any():
        raise ValueError("valid mask must select at least one marker sample")
    return mask


def select_valid_errors(errors_m: Array, valid: Any) -> Array:
    """Validate ``valid`` and return the 1-D array of selected marker errors."""
    errors = _validate_errors_array(errors_m)
    mask = validate_marker_mask(valid, expected_shape=errors.shape)
    selected = np.asarray(errors[mask], dtype=np.float64)
    if selected.ndim != 1 or selected.size != int(mask.sum()):
        raise ValueError("selected error count must match true entries in valid mask")
    return selected


@dataclass(frozen=True)
class IkRun:
    """Marker error magnitudes of one inverse-kinematics run.

    ``errors_m`` and ``valid`` are ``(frames, markers)`` and ``time_s`` is
    ``(frames,)``. ``valid`` is normalized via :func:`validate_marker_mask` to
    a Boolean mask (accepting Boolean and binary ``0``/``1`` numeric masks and
    rejecting nonbinary, non-finite, nonnumeric, empty, wrong-shape, or
    all-False masks). Every valid error is finite and non-negative
    (``ValueError`` otherwise); invalid samples may hold ``nan``.
    """

    time_s: Array
    errors_m: Array
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        errors = _validate_errors_array(self.errors_m)
        mask = validate_marker_mask(self.valid, expected_shape=errors.shape)
        time = _validate_time_array(self.time_s, errors.shape[0])
        object.__setattr__(self, "time_s", time)
        object.__setattr__(self, "errors_m", errors)
        object.__setattr__(self, "valid", mask)
        sample = select_valid_errors(self.errors_m, self.valid)
        if not np.isfinite(sample).all() or (sample < 0.0).any():
            raise ValueError("every valid marker error must be finite and non-negative")

    def covers_same_samples(self, other: IkRun) -> bool:
        """Whether both runs have equal times and equal valid samples."""
        return np.array_equal(self.time_s, other.time_s) and np.array_equal(
            self.valid, other.valid
        )

    def for_markers(self, columns: Sequence[int]) -> IkRun:
        """The same run restricted to the marker ``columns``."""
        cols = list(columns)
        return IkRun(self.time_s, self.errors_m[:, cols], self.valid[:, cols])

    def valid_errors(self, frames: slice = slice(None)) -> Array:
        """1-D array of valid marker error magnitudes in ``frames`` (at least one)."""
        window_errors = self.errors_m[frames]
        window_valid = self.valid[frames]
        if window_errors.ndim != 2 or window_valid.shape != window_errors.shape:
            raise ValueError("frames must select a 2-D (frames, markers) window")
        if not window_valid.any():
            raise ValueError("no valid marker sample to average")
        return select_valid_errors(window_errors, window_valid)

    def rms_m(self, frames: slice = slice(None)) -> float:
        """RMS error over the valid samples of ``frames`` (at least one)."""
        sample = self.valid_errors(frames)
        return float(np.sqrt(np.mean(sample**2)))


def load_ik_run(path: Path) -> IkRun:
    """Read a pipeline ``ik_trajectory.npz``; ``ValueError`` if a key is absent."""
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _RUN_KEYS if key not in data]
        if missing:
            raise ValueError(f"trajectory file lacks {missing}")
        errors_m = _validate_errors_array(data["errors_m"])
        return IkRun(
            time_s=_validate_time_array(data["time_s"], errors_m.shape[0]),
            errors_m=errors_m,
            valid=validate_marker_mask(data["valid"], expected_shape=errors_m.shape),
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
    if (
        isinstance(address_frame, bool)
        or isinstance(impact_frame, bool)
        or not isinstance(address_frame, (int, np.integer))
        or not isinstance(impact_frame, (int, np.integer))
    ):
        raise ValueError("address_frame and impact_frame must be integers")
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
