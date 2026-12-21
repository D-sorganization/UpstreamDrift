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
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, fields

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
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


# Format (Cf: ZWSP/ZWJ/BOM/soft hyphen), control (Cc: C0/DEL/C1), surrogate,
# private-use and line/paragraph-separator characters are all invisible or
# layout-only, so two spellings of one host would compare as two hosts.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


def _clean_token(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty without surrounding whitespace")
    if any(unicodedata.category(ch) in _INVISIBLE_CATEGORIES for ch in value):
        raise ValueError(f"{name} must not contain control or invisible characters")
    return value


def _real_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def template_digest(template: object) -> str:
    """SHA-256 of a finite alignment template, sensitive to shape and values.

    Precondition: a non-empty (N, 2) non-bool real coordinate matrix.
    Postcondition: 64 lowercase hex; shape is hashed with canonical
    little-endian float64 C-order bytes and -0.0 is normalised to +0.0.
    """
    if isinstance(template, (str, bytes, bool)) or template is None:
        raise TypeError("alignment template must be a 2-D numeric array")
    try:
        raw = np.asarray(template)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "alignment template must be a rectangular numeric array"
        ) from exc
    if raw.dtype == object or raw.dtype.kind not in "iuf":
        raise TypeError("alignment template must be a non-bool real numeric array")
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] != 2:
        raise ValueError("alignment template must have shape (N, 2) with N >= 1")
    array = np.ascontiguousarray(raw.astype(np.float64) + 0.0).astype("<f8")
    if not np.isfinite(array).all():
        raise ValueError("alignment template must be a non-empty finite array")
    digest = hashlib.sha256(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sha(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be 64 lowercase hex")
    if value == _EMPTY_SHA256:
        raise ValueError(f"{name} must not be the empty-content SHA-256")
    return value


def _validate_pin(pin: object) -> DeterminismPin:
    if not isinstance(pin, DeterminismPin):
        raise TypeError("pin must be a DeterminismPin")
    _sha(pin.sface_onnx_sha256, "sface_onnx_sha256")
    _sha(pin.alignment_template_sha256, "alignment_template_sha256")
    _clean_token(pin.opencv_build, "opencv_build")
    count = pin.thread_count
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("thread_count must be an int")
    if count < 1:
        raise ValueError("thread_count must be positive")
    return pin


def _validate_score(score: object) -> LikenessScore:
    if not isinstance(score, LikenessScore):
        raise TypeError("score must be a LikenessScore")
    cosine = _real_number(score.sface_cosine, "sface_cosine")
    if not -1.0 <= cosine <= 1.0:
        raise ValueError("sface_cosine must be in [-1, 1]")
    rms = score.view_landmark_rms
    if not isinstance(rms, tuple):
        raise TypeError("view_landmark_rms must be a tuple")
    if not rms:
        raise ValueError("view_landmark_rms must be non-empty")
    for item in rms:
        value = _real_number(item, "view_landmark_rms entry")
        if value < 0.0:
            raise ValueError("view_landmark_rms entries must be >= 0")
    if not isinstance(score.passed, bool) or type(score.passed) is not bool:
        raise TypeError("score.passed must be a bool")
    return score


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
        _validate_pin(self)

    def mismatches(self, other: DeterminismPin) -> tuple[str, ...]:
        """Names of the pin fields that differ from ``other``, in field order."""
        _validate_pin(other)
        _validate_pin(self)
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
    try:
        artifacts: dict[str, str | None] = {
            entry.artifact_id: entry.sha256 for entry in load_provenance().artifacts
        }
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError(
            f"provenance manifest is missing artifact {SFACE_ARTIFACT_ID!r}"
        ) from exc
    if SFACE_ARTIFACT_ID not in artifacts:
        raise ValueError(
            f"provenance manifest is missing artifact {SFACE_ARTIFACT_ID!r}"
        )
    sha = artifacts[SFACE_ARTIFACT_ID]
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
        _clean_token(self.host, "host")
        _validate_pin(self.pin)
        _validate_score(self.score)


@dataclass(frozen=True)
class DeterminismReport:
    """Cross-host comparison; ``passed`` is the fail-closed verdict."""

    hosts: tuple[str, ...]
    pin_mismatches: tuple[str, ...]
    verdicts_agree: bool
    cosine_spread: float
    landmark_rms_spread: float
    passed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.hosts, tuple) or len(self.hosts) < 2:
            raise ValueError("hosts must be a tuple of at least two hosts")
        for host in self.hosts:
            _clean_token(host, "host")
        if len(set(self.hosts)) != len(self.hosts):
            raise ValueError("hosts must be distinct")
        if not isinstance(self.pin_mismatches, tuple):
            raise TypeError("pin_mismatches must be a tuple")
        known = {f.name for f in fields(DeterminismPin)}
        if any(not isinstance(m, str) or m not in known for m in self.pin_mismatches):
            raise ValueError("pin_mismatches must name DeterminismPin fields")
        if len(set(self.pin_mismatches)) != len(self.pin_mismatches):
            raise ValueError("pin_mismatches must not repeat a field")
        if type(self.verdicts_agree) is not bool or type(self.passed) is not bool:
            raise TypeError("verdicts_agree and passed must be bool")
        for name, spread in (
            ("cosine_spread", self.cosine_spread),
            ("landmark_rms_spread", self.landmark_rms_spread),
        ):
            value = _real_number(spread, name)
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0")
        if self.passed and (self.pin_mismatches or not self.verdicts_agree):
            raise ValueError(
                "passed report requires matching pins and agreeing verdicts"
            )


def _tolerance(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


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
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of HostRun")
    items = tuple(runs)
    if len(items) < 2:
        raise ValueError("determinism needs runs from at least two hosts")
    for run in items:
        if not isinstance(run, HostRun):
            raise TypeError("runs must be a sequence of HostRun")
        _clean_token(run.host, "host")
        _validate_pin(run.pin)
        _validate_score(run.score)
    hosts = tuple(run.host for run in items)
    if len(set(hosts)) != len(hosts):
        raise ValueError("each run must come from a distinct host")
    views = {len(run.score.view_landmark_rms) for run in items}
    if len(views) != 1:
        raise ValueError("every run must score the same held-out views")
    reference = items[0].pin
    mismatched = {name for run in items[1:] for name in reference.mismatches(run.pin)}
    order = tuple(f.name for f in fields(DeterminismPin) if f.name in mismatched)
    cosines = [float(run.score.sface_cosine) for run in items]
    cosine_gap = max(cosines) - min(cosines)
    view_count = views.pop()
    rms_gap = 0.0
    for index in range(view_count):
        column = [float(run.score.view_landmark_rms[index]) for run in items]
        rms_gap = max(rms_gap, max(column) - min(column))
    agree = len({run.score.passed for run in items}) == 1
    passed = not order and agree and cosine_gap <= cosine_tol and rms_gap <= rms_tol
    return DeterminismReport(hosts, order, agree, cosine_gap, rms_gap, passed)
