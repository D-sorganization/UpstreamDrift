"""Canonical ``ClubTarget`` dataclass and validation.

Mirrors the MATLAB target struct defined in CLUB_IK_SPEC.md. Frozen so that
loaders are forced to produce a fully-formed, validated artifact rather than
mutating one in place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from src.shared.python.core.vector_math import row_euclidean_norm

# Validation tolerances (per CLUB_IK_SPEC § "Validation rules").
QUAT_NORM_TOL = 1.0e-6
MAX_POSITION_NORM_M = 5.0
TIME_EPS = 1.0e-9

ValidAlignment = Literal["impact", "address", "none"]


@dataclass(frozen=True)
class SourceProvenance:
    """File-level metadata for traceability.

    Attributes:
        filename: Bare filename (no directory) of the source artifact.
        format:   ``"excel"``, ``"c3d"``, or ``"synthetic"``.
        subject_id: Free-form subject identifier (e.g. ``"TW"``, ``"GW"``).
        trial_id:  Free-form trial identifier (sheet name or trial label).
        sha256:    Hex sha256 digest of the source file's bytes.
    """

    filename: str
    format: str
    subject_id: str
    trial_id: str
    sha256: str


@dataclass(frozen=True)
class AlignOptions:
    """Time-alignment and resampling options for the loaders.

    Attributes:
        sample_rate_hz:    Output timegrid rate. Default 1 kHz.
        simulation_time_s: Total simulation duration. Default 0.3 s.
        time_alignment:    ``"impact"`` (default), ``"address"``, or ``"none"``.
        impact_target_t_s: Where the measured impact lands on the sim grid.
    """

    sample_rate_hz: float = 1000.0
    simulation_time_s: float = 0.3
    time_alignment: ValidAlignment = "impact"
    impact_target_t_s: float = 0.25


@dataclass(frozen=True)
class ClubTarget:
    """Canonical 6-DOF club trajectory.

    Validated at construction; any violation of the CLUB_IK_SPEC validation
    rules raises ``ValueError``.
    """

    time: np.ndarray
    butt: np.ndarray
    clubhead: np.ndarray
    club_quat: np.ndarray
    impact_idx: int
    source: SourceProvenance
    _validated: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Run all postcondition checks at construction."""
        _validate_clubtarget(self)


def _check_real_track(values: np.ndarray, name: str) -> None:
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain real numbers without NaN or Inf")


def _validate_tracks(
    time: np.ndarray,
    butt: np.ndarray,
    clubhead: np.ndarray,
    quat: np.ndarray,
    *,
    raw: bool,
) -> int:
    """Check the shared raw and aligned trajectory layout before indexing."""
    clock = "raw_time" if raw else "time"
    if time.ndim != 1:
        raise ValueError(f"{clock} must be 1-D, got shape {time.shape}")
    n = len(time)
    if n < 2:
        raise ValueError(f"{clock} must have at least 2 samples (got {n})")
    _check_real_track(time, clock)
    if not raw and abs(float(time[0])) > TIME_EPS:
        raise ValueError(f"time[0] must be 0, got {time[0]!r}")
    if not np.all(time[1:] > time[:-1]):
        raise ValueError(f"{clock} must be strictly increasing")

    quat_name = "raw_quat" if raw else "club_quat"
    for name, arr, cols in (
        ("raw_butt" if raw else "butt", butt, 3),
        ("raw_clubhead" if raw else "clubhead", clubhead, 3),
        (quat_name, quat, 4),
    ):
        if arr.shape != (n, cols):
            raise ValueError(f"{name} must have shape ({n}, {cols}), got {arr.shape}")
        _check_real_track(arr, name)

    deviations = np.abs(row_euclidean_norm(quat) - 1.0)
    if np.any(deviations > QUAT_NORM_TOL):
        raise ValueError(
            f"{quat_name} rows must be unit-norm to within "
            f"{QUAT_NORM_TOL} (max deviation {float(deviations.max()):.2e})"
        )
    return n


def _check_impact_index(index: int, n: int, *, raw: bool) -> None:
    first = 0 if raw else 1
    if (
        isinstance(index, bool)
        or not isinstance(index, (int, np.integer))
        or not first <= index < first + n
    ):
        name = "impact_idx_raw" if raw else "impact_idx"
        raise ValueError(f"{name} must be an integer in [{first}, {first + n - 1}]")


def _validate_positions(t: ClubTarget) -> None:
    """Reject implausibly large position vectors on the simulation grid."""
    for name, arr in (("butt", t.butt), ("clubhead", t.clubhead)):
        norms = row_euclidean_norm(arr)
        if np.any(norms >= MAX_POSITION_NORM_M):
            raise ValueError(
                f"{name} has |r| >= {MAX_POSITION_NORM_M} m "
                f"(max {float(norms.max()):.3f})"
            )


def _validate_clubtarget(t: ClubTarget) -> None:
    """Enforce the CLUB_IK_SPEC validation rules."""
    n = _validate_tracks(t.time, t.butt, t.clubhead, t.club_quat, raw=False)
    _validate_positions(t)
    _check_impact_index(t.impact_idx, n, raw=False)
    if not isinstance(t.source, SourceProvenance):
        raise TypeError("source must be a SourceProvenance instance")
