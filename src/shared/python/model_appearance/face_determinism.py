"""Cross-host determinism benchmark for the likeness QC gate (#16719).

NecroMatcher Phase 1 runs its likeness gate (:mod:`face_qc`) on several fleet
hosts. A verdict is only reproducible when every host ran the same thing, so
each host's run carries a :class:`DeterminismPin`: the SHA-256 of the SFace
ONNX checkpoint (taken from :mod:`face_provenance`, never typed in), the
OpenCV build string, the SHA-256 of the 5-point alignment template the SFace
crop is warped to, and the inference thread count. :func:`compare_host_runs`
then fails closed when any pin field differs, when the hosts disagree on the
pass verdict, or when the SFace cosine or any held-out view's landmark RMS
spreads past a stated tolerance.

The default spreads are stated Phase 1 bounds, not measurements: a real
two-host measurement on the fleet is deferred until the SFace adapter runs.
Nothing here imports OpenCV or MediaPipe, reads a photograph or a checkpoint,
or touches GPL/AGPL MakeHuman/MPFB2 code.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np

from src.shared.python.model_appearance.face_provenance import load_provenance
from src.shared.python.model_appearance.face_qc import LikenessScore

# The 112 x 112 five-point template OpenCV's FaceRecognizerSF.alignCrop warps
# to (eye centres, nose tip, mouth corners), in crop pixels.
SFACE_ALIGNMENT_TEMPLATE: tuple[tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)
# Stated Phase 1 bounds (deferred measurement): cosine on [-1, 1], landmark RMS
# in face-box lengths, the same unit as face_qc.DEFAULT_MAX_LANDMARK_RMS.
DEFAULT_COSINE_SPREAD = 1e-5
DEFAULT_LANDMARK_RMS_SPREAD = 1e-6
SFACE_ARTIFACT_ID = "opencv_zoo_sface"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def template_digest(template: object) -> str:
    """SHA-256 of a finite alignment template, sensitive to shape and values.

    Precondition: a non-empty finite numeric array. Postcondition: 64 lowercase
    hex; the shape is hashed with the float64 C-order bytes, so a flattened or
    perturbed template gets a different digest.
    """
    array = np.ascontiguousarray(np.asarray(template, dtype=np.float64))
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("alignment template must be a non-empty finite array")
    digest = hashlib.sha256(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sha(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.match(value):
        raise ValueError(f"{name} must be 64 lowercase hex")
    return value


@dataclass(frozen=True)
class DeterminismPin:
    """What a host must hold fixed for its likeness verdict to be comparable.

    Preconditions: both digests are 64 lowercase hex, the OpenCV build is a
    non-empty string, the thread count is a positive int (bools rejected).
    """

    sface_onnx_sha256: str
    opencv_build: str
    alignment_template_sha256: str
    thread_count: int

    def __post_init__(self) -> None:
        _sha(self.sface_onnx_sha256, "sface_onnx_sha256")
        _sha(self.alignment_template_sha256, "alignment_template_sha256")
        if not isinstance(self.opencv_build, str) or not self.opencv_build.strip():
            raise ValueError("opencv_build must be a non-empty string")
        count = self.thread_count
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("thread_count must be an int")
        if count < 1:
            raise ValueError("thread_count must be positive")

    def mismatches(self, other: DeterminismPin) -> tuple[str, ...]:
        """Names of the pin fields that differ from ``other``, in field order."""
        return tuple(
            f.name
            for f in fields(self)
            if getattr(self, f.name) != getattr(other, f.name)
        )


def pin_from_manifest(
    *,
    opencv_build: str,
    thread_count: int,
    template: object = SFACE_ALIGNMENT_TEMPLATE,
) -> DeterminismPin:
    """A pin whose SFace hash comes from the validated provenance manifest."""
    artifacts = {a.artifact_id: a for a in load_provenance().artifacts}
    sha = artifacts[SFACE_ARTIFACT_ID].sha256
    if sha is None:
        raise ValueError("provenance manifest has no SFace sha256 pin")
    return DeterminismPin(sha, opencv_build, template_digest(template), thread_count)


@dataclass(frozen=True)
class HostRun:
    """One host's pinned likeness-gate result."""

    host: str
    pin: DeterminismPin
    score: LikenessScore

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(self.pin, DeterminismPin):
            raise TypeError("pin must be a DeterminismPin")
        if not isinstance(self.score, LikenessScore):
            raise TypeError("score must be a LikenessScore")


@dataclass(frozen=True)
class DeterminismReport:
    """Cross-host comparison; ``passed`` is the fail-closed verdict."""

    hosts: tuple[str, ...]
    pin_mismatches: tuple[str, ...]
    verdicts_agree: bool
    cosine_spread: float
    landmark_rms_spread: float
    passed: bool


def _tolerance(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def compare_host_runs(
    runs: Sequence[HostRun],
    *,
    cosine_spread: float = DEFAULT_COSINE_SPREAD,
    landmark_rms_spread: float = DEFAULT_LANDMARK_RMS_SPREAD,
) -> DeterminismReport:
    """Compare pinned likeness runs from two or more distinct hosts.

    Preconditions: at least two runs, distinct host names, the same number of
    held-out views in every score, finite non-negative tolerances.
    Postconditions: spreads are max - min over hosts (per view for RMS);
    ``pin_mismatches`` names every field differing from the first run's pin;
    ``passed`` holds only with no pin mismatch, agreeing verdicts and both
    spreads within tolerance.
    """
    cosine_tol = _tolerance(cosine_spread, "cosine_spread")
    rms_tol = _tolerance(landmark_rms_spread, "landmark_rms_spread")
    if len(runs) < 2:
        raise ValueError("determinism needs runs from at least two hosts")
    hosts = tuple(run.host for run in runs)
    if len(set(hosts)) != len(hosts):
        raise ValueError("each run must come from a distinct host")
    views = {len(run.score.view_landmark_rms) for run in runs}
    if len(views) != 1:
        raise ValueError("every run must score the same held-out views")
    reference = runs[0].pin
    mismatched = {name for run in runs[1:] for name in reference.mismatches(run.pin)}
    order = tuple(f.name for f in fields(DeterminismPin) if f.name in mismatched)
    cosines = np.array([run.score.sface_cosine for run in runs])
    rms = np.array([run.score.view_landmark_rms for run in runs])
    cosine_gap = float(cosines.max() - cosines.min())
    rms_gap = float((rms.max(axis=0) - rms.min(axis=0)).max())
    agree = len({run.score.passed for run in runs}) == 1
    passed = not order and agree and cosine_gap <= cosine_tol and rms_gap <= rms_tol
    return DeterminismReport(hosts, order, agree, cosine_gap, rms_gap, passed)
