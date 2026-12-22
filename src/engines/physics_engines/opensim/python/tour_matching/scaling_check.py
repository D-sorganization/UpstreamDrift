"""OpenSim segment scaling check with metrics JSON and RUN manifest (MATCH #14444).

Runs ``estimate_segment_scales`` on a tour capture and gates each segment on the
#13991 length-plausibility acceptance metric: the scale factor must sit inside an
anthropometric range and the segment must stay rigid over the address frames.
Writes ``scaling_check_metrics.json`` and a ``run_manifest.json`` that validates
against ``src.sim_run.manifest`` (run-manifest-v1). The command-line entry point
is ``scripts/opensim_scaling_check.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Final, Literal, TypeVar

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticSerializationError

from src.engines.physics_engines.opensim.python.tour_matching.scale import (
    SEGMENT_DEFINITIONS,
    estimate_segment_scales,
)
from src.shared.python.evidence_integrity.validators import validate_sha256_digest
from src.shared.python.motion_matching.tour_capture_contract import TourCapture
from src.sim_run.manifest import (
    RUN_MANIFEST_SCHEMA_VERSION,
    SHA256_PATTERN,
    validate_run_manifest,
)


_ModelT = TypeVar("_ModelT", bound=BaseModel)

SCALING_CHECK_VERSION: Final = "1.0.0"
ACCEPTANCE_REFERENCE: Final = "#13991"
METRICS_NAME = "scaling_check_metrics.json"
MANIFEST_NAME = "run_manifest.json"
MODEL_ID = "opensim/rajagopal_nominal_segment_lengths"

# Adult stature spans roughly 0.88-1.14 of the 1.70 m Rajagopal subject; the
# extra margin allows for segment proportions. OS-9's humerus 1.46 falls outside.
SCALE_FACTOR_MIN = 0.85
SCALE_FACTOR_MAX = 1.15
# A rigid segment's marker distance should vary by under 1 cm during the address
# hold; more means the markers slide on skin or are mislabelled.
RIGID_RESIDUAL_MAX_M = 0.010


def _require_plain_str(value: object, label: str) -> str:
    """Reject non-``str`` and ``str`` subclasses, which can hook comparisons while
    still satisfying an ``isinstance`` check (#16957 P0-2)."""
    if type(value) is not str:
        raise ValueError(f"{label} must be a plain str; got {type(value).__name__}")
    return value


def _require_exact_type(value: object, expected: type, label: str) -> None:
    """Demand ``type(value) is expected``, never a subclass that can hook dumping."""
    if type(value) is not expected:
        raise ValueError(
            f"{label} must be an exact {expected.__name__}; got {type(value).__name__}"
        )


def _require_flat_str_list(value: object, label: str) -> list[str]:
    """Require a plain list of plain, non-blank, UTF-8-safe strings.

    Checking only the immediate entries rejects a self-referencing container here
    instead of recursing inside serialisation, and a lone surrogate here instead
    of raising ``UnicodeEncodeError`` during file I/O (#16957 P1-1, P1-2).
    """
    if type(value) is not list:
        raise ValueError(
            f"{label} must be a plain list of str; got {type(value).__name__}"
        )
    for item in value:
        _require_plain_str(item, f"{label} entry")
        if not item.strip():
            raise ValueError(f"{label} entries must be non-blank text; got {item!r}")
        try:
            item.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ValueError(
                f"{label} entries must be UTF-8 encodable; lone surrogates are "
                "not publishable"
            ) from None
    return list(value)


def _normalize_capture_sha256(value: object, label: str = "capture_sha256") -> str:
    """Require a canonical lowercase 64-hex digest, rejecting the empty-file hash.

    Delegates the grammar to the shared evidence-integrity validator so this gate
    cannot drift from the capture-evidence rules (#16957 P0-2).
    """
    _require_plain_str(value, label)
    return validate_sha256_digest(value, field=label)


def _require_real_number(value: object, field: str) -> object:
    """Admit only plain int/float/np.integer/np.floating scalars, and only finite ones.

    ``fractions.Fraction`` satisfies ``numbers.Real`` yet is not a measurement, and
    an oversized Python int overflows ``float()`` -- both surface as ``ValueError``
    so the DbC contract stays single-lettered (#16957 B1, P1-2).
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{field} must be a finite real number; got {value!r}")
    try:
        finite = math.isfinite(float(value))
    except OverflowError:
        # ints beyond the float range overflow float(); keep the ValueError contract.
        raise ValueError(
            f"{field} must be a finite real number; got {value!r}"
        ) from None
    if not finite:
        raise ValueError(f"{field} must be a finite real number; got {value!r}")
    return value


# Relative tolerance for recomputed scale factors in the verifier.
SCALE_FACTOR_REL_TOL: Final = 1e-6


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScalingBounds(_Strict):
    """Plausibility bounds applied to every segment."""

    scale_factor_min: float
    scale_factor_max: float
    rigid_residual_max_m: float

    @field_validator(
        "scale_factor_min", "scale_factor_max", "rigid_residual_max_m", mode="before"
    )
    @classmethod
    def _finite(cls, value: object, info: ValidationInfo) -> object:
        return _require_real_number(value, getattr(info, "field_name", "bounds"))

    @model_validator(mode="after")
    def _ordered(self) -> ScalingBounds:
        if not 0 < self.scale_factor_min <= self.scale_factor_max:
            raise ValueError(
                "scale_factor bounds must satisfy 0 < scale_factor_min <= scale_factor_max; "
                f"got [{self.scale_factor_min}, {self.scale_factor_max}]"
            )
        if self.rigid_residual_max_m < 0:
            raise ValueError(
                f"rigid_residual_max_m must be >= 0; got {self.rigid_residual_max_m}"
            )
        return self


class SegmentCheck(_Strict):
    """Measured scale of one segment and whether it passes the gate."""

    scale_factor: float
    measured_length_m: float = Field(..., gt=0)
    nominal_length_m: float = Field(..., gt=0)
    rigid_residual_m: float = Field(..., ge=0)
    provenance: str
    plausible: bool
    reasons: list[str]

    @field_validator(
        "scale_factor",
        "measured_length_m",
        "nominal_length_m",
        "rigid_residual_m",
        mode="before",
    )
    @classmethod
    def _finite(cls, value: object, info: ValidationInfo) -> object:
        return _require_real_number(value, getattr(info, "field_name", "segment"))

    @field_validator("scale_factor", mode="after")
    @classmethod
    def _scale_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError(f"scale_factor must be > 0; got {value}")
        return value

    @field_validator("provenance", mode="before")
    @classmethod
    def _provenance_nonempty(cls, value: object) -> str:
        text = _require_plain_str(value, "provenance")
        if not text.strip():
            raise ValueError(f"provenance must be a non-empty string; got {value!r}")
        return text

    @field_validator("reasons", mode="before")
    @classmethod
    def _reasons_serialisable(cls, value: object) -> list[str]:
        return _require_flat_str_list(value, "reasons")

    @field_validator("plausible", mode="before")
    @classmethod
    def _plausible_bool(cls, value: object) -> object:
        if not isinstance(value, bool):
            raise ValueError(f"plausible must be a bool; got {value!r}")
        return value


class ScalingCheckMetrics(_Strict):
    """Versioned output of one scaling check."""

    schema_version: Literal["1.0.0"]
    acceptance_reference: Literal["#13991"]
    capture_sha256: str = Field(..., pattern=SHA256_PATTERN)
    bounds: ScalingBounds
    segments: dict[str, SegmentCheck]
    verdict: Literal["pass", "fail"]
    failed_segments: list[str]

    @field_validator("capture_sha256", mode="before")
    @classmethod
    def _digest(cls, value: object) -> str:
        return _normalize_capture_sha256(value)

    @field_validator("failed_segments", mode="before")
    @classmethod
    def _segment_names(cls, value: object) -> list[str]:
        return _require_flat_str_list(value, "failed_segments")

    @model_validator(mode="after")
    def _segment_keys_plain(self) -> ScalingCheckMetrics:
        for name in self.segments:
            _require_plain_str(name, "segment name")
        return self


DEFAULT_BOUNDS = ScalingBounds(
    scale_factor_min=SCALE_FACTOR_MIN,
    scale_factor_max=SCALE_FACTOR_MAX,
    rigid_residual_max_m=RIGID_RESIDUAL_MAX_M,
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reasons(scale: float, residual: float, bounds: ScalingBounds) -> list[str]:
    reasons = []
    if not bounds.scale_factor_min <= scale <= bounds.scale_factor_max:
        reasons.append(
            f"scale_factor {scale:.3f} outside "
            f"[{bounds.scale_factor_min}, {bounds.scale_factor_max}]"
        )
    if residual > bounds.rigid_residual_max_m:
        reasons.append(
            f"rigid_residual {residual:.4f} m exceeds {bounds.rigid_residual_max_m} m"
        )
    return reasons


def run_scaling_check(
    capture: TourCapture,
    *,
    capture_sha256: str,
    nominal_lengths_m: Mapping[str, float] | None = None,
    bounds: ScalingBounds = DEFAULT_BOUNDS,
) -> ScalingCheckMetrics:
    """Estimate segment scales and gate them on the #13991 plausibility bounds.

    Raises:
        ValueError: if ``capture_sha256`` is not a 64-char hex digest, or the
            capture is unusable for scale estimation.

    Postcondition: ``verdict == "pass"`` exactly when ``failed_segments`` is empty.
    """
    _normalize_capture_sha256(capture_sha256)
    _require_exact_type(bounds, ScalingBounds, "bounds")
    bounds = _revalidate(bounds, label="bounds")
    result = estimate_segment_scales(capture, nominal_lengths_m=nominal_lengths_m)
    segments = {}
    for name, scale in result.scale_factors.items():
        residual = result.rigid_residuals_m[name]
        reasons = _reasons(scale, residual, bounds)
        segments[name] = SegmentCheck(
            scale_factor=scale,
            measured_length_m=result.measured_lengths_m[name],
            nominal_length_m=result.nominal_lengths_m[name],
            rigid_residual_m=residual,
            provenance=result.provenance[name],
            plausible=not reasons,
            reasons=reasons,
        )
    failed = sorted(name for name, check in segments.items() if not check.plausible)
    return ScalingCheckMetrics(
        schema_version=SCALING_CHECK_VERSION,
        acceptance_reference=ACCEPTANCE_REFERENCE,
        capture_sha256=capture_sha256,
        bounds=bounds,
        segments=segments,
        verdict="fail" if failed else "pass",
        failed_segments=failed,
    )


def _revalidate(record: _ModelT, *, label: str = "metrics record") -> _ModelT:
    """Re-run pydantic validation over a frozen record; forge/corruption fails closed.

    ``RecursionError`` is caught because serialisation walks a forger's cyclic
    container before any validator runs; the contract raised here is ValueError.
    """
    try:
        return type(record).model_validate(record.model_dump(warnings=False))
    except (
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        PydanticSerializationError,
    ) as exc:
        raise ValueError(
            f"{label} fails re-validation as a {type(record).__name__}: {exc}"
        ) from exc


def _require_pinned_bounds(bounds: ScalingBounds, pinned: ScalingBounds) -> None:
    """Refuse bounds that widen any axis of the pinned acceptance ceiling.

    Re-validating a record against its *own* embedded bounds is not enough: a
    forger who widens ``bounds`` mints a self-consistent PASS. A lower bound may
    only rise and an upper bound may only fall (#16957 P0-1).
    """
    widened: list[str] = []
    if bounds.scale_factor_min < pinned.scale_factor_min:
        widened.append(
            f"scale_factor_min {bounds.scale_factor_min!r} < pinned "
            f"{pinned.scale_factor_min!r}"
        )
    if bounds.scale_factor_max > pinned.scale_factor_max:
        widened.append(
            f"scale_factor_max {bounds.scale_factor_max!r} > pinned "
            f"{pinned.scale_factor_max!r}"
        )
    if bounds.rigid_residual_max_m > pinned.rigid_residual_max_m:
        widened.append(
            f"rigid_residual_max_m {bounds.rigid_residual_max_m!r} > pinned "
            f"{pinned.rigid_residual_max_m!r}"
        )
    if widened:
        raise ValueError(
            "bounds widen the pinned acceptance ceiling, so the record is not a "
            "#13991 PASS: " + "; ".join(widened)
        )


def _require_canonical_segments(metrics: ScalingCheckMetrics) -> None:
    """Require exactly the canonical segment set, with no gaps or phantoms."""
    recorded = set(metrics.segments)
    canonical = set(SEGMENT_DEFINITIONS)
    if recorded != canonical:
        raise ValueError(
            "segments must cover exactly the canonical segment set; "
            f"missing={sorted(canonical - recorded)} "
            f"unexpected={sorted(recorded - canonical)}"
        )


def verify_scaling_check_metrics(
    metrics: ScalingCheckMetrics, *, expected_bounds: ScalingBounds = DEFAULT_BOUNDS
) -> ScalingCheckMetrics:
    """Recompute every derived field of a scaling-check record; reject forgeries.

    Rejects subclass spoofs and demands the exact record types, re-validates the
    record *and* the pinning ceiling (so ``object.__setattr__`` forgeries with
    NaN/inf, zero/negative lengths, wrong types or a mutated ``DEFAULT_BOUNDS``
    fail closed), pins the recorded bounds against ``expected_bounds`` so a
    self-consistent widening cannot mint its own ceiling, requires the canonical
    segment set, then recomputes (relative tolerance ``SCALE_FACTOR_REL_TOL``)
    scale factors from measured/nominal lengths, per-segment reasons and
    plausibility from the recorded bounds, and ``failed_segments``/``verdict``
    from those. Raises ``ValueError`` naming the mismatched field on any
    disagreement, so a hand-edited ``verdict: pass`` cannot launder a failed gate.

    Postcondition: returns the re-validated copy of ``metrics`` only if it is
    self-consistent *and* no wider than the re-validated ``expected_bounds``.
    """
    _require_exact_type(metrics, ScalingCheckMetrics, "metrics")
    _require_exact_type(expected_bounds, ScalingBounds, "expected_bounds")
    _require_exact_type(metrics.bounds, ScalingBounds, "bounds")
    _require_plain_str(metrics.capture_sha256, "capture_sha256")
    metrics = _revalidate(metrics)
    expected_bounds = _revalidate(expected_bounds, label="expected_bounds")
    _require_pinned_bounds(metrics.bounds, expected_bounds)
    _require_canonical_segments(metrics)
    for name, seg in metrics.segments.items():
        expected_scale = seg.measured_length_m / seg.nominal_length_m
        if not math.isclose(
            seg.scale_factor, expected_scale, rel_tol=SCALE_FACTOR_REL_TOL, abs_tol=0.0
        ):
            raise ValueError(
                f"{name}: scale_factor {seg.scale_factor!r} does not match "
                f"measured/nominal {expected_scale!r}"
            )
        expected_reasons = _reasons(
            seg.scale_factor, seg.rigid_residual_m, metrics.bounds
        )
        if list(seg.reasons) != expected_reasons:
            raise ValueError(
                f"{name}: reasons {list(seg.reasons)!r} do not match recomputed "
                f"{expected_reasons!r}"
            )
        if seg.plausible != (not expected_reasons):
            raise ValueError(
                f"{name}: plausible {seg.plausible!r} contradicts recomputed "
                f"reasons {expected_reasons!r}"
            )
    expected_failed = sorted(
        name for name, seg in metrics.segments.items() if not seg.plausible
    )
    if list(metrics.failed_segments) != expected_failed:
        raise ValueError(
            f"failed_segments {list(metrics.failed_segments)!r} do not match "
            f"recomputed {expected_failed!r}"
        )
    expected_verdict = "fail" if expected_failed else "pass"
    if metrics.verdict != expected_verdict:
        raise ValueError(
            f"verdict {metrics.verdict!r} does not match recomputed {expected_verdict!r}"
        )
    return metrics


def _nominal_revision(metrics: ScalingCheckMetrics) -> str:
    nominal = {name: s.nominal_length_m for name, s in metrics.segments.items()}
    payload = json.dumps(nominal, sort_keys=True).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _stage_text(target_dir: Path, name: str, text: str) -> Path:
    """Write *text* to a flushed, fsynced temp file in *target_dir*; return its path.

    Staging next to the destination keeps the final swap on one filesystem, so
    ``os.replace`` is atomic, and the fixed ``newline="\\n"`` gives byte-identical
    artifacts (and therefore digests) across operating systems (#16957 P1-3).
    """
    fd, staged = tempfile.mkstemp(
        dir=str(target_dir), prefix=f".{name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise
    return Path(staged)


def write_scaling_check(
    metrics: ScalingCheckMetrics,
    out_dir: Path,
    *,
    ud_commit: str,
    created_at: str | None = None,
    expected_bounds: ScalingBounds = DEFAULT_BOUNDS,
) -> tuple[Path, Path]:
    """Write the metrics JSON and a validated RUN manifest; return both paths.

    Raises:
        RunManifestError: if ``ud_commit`` or ``created_at`` is invalid.
        ValueError: if the record is not verified against ``expected_bounds``.

    Postcondition: either both artifacts are published or neither is, because
    both payloads are serialised and staged before any destination is swapped,
    and a failed swap removes the artifact this call created.
    """
    verify_scaling_check_metrics(metrics, expected_bounds=expected_bounds)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_text = (
        json.dumps(metrics.model_dump(mode="json"), indent=2, allow_nan=False) + "\n"
    )
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "model": {"model_id": MODEL_ID, "revision": _nominal_revision(metrics)},
        "parameters": {
            "check": "opensim_segment_scaling",
            "acceptance_reference": ACCEPTANCE_REFERENCE,
            "bounds": metrics.bounds.model_dump(),
            "verdict": metrics.verdict,
            "metrics_file": METRICS_NAME,
            "metrics_sha256": hashlib.sha256(metrics_text.encode("utf-8")).hexdigest(),
        },
        "input_data": {"sha256": metrics.capture_sha256, "label": "tour capture"},
        "seed": 0,
        "engine": {
            "name": "ud-segment-scale-estimator",
            "version": SCALING_CHECK_VERSION,
        },
        "ud_commit": ud_commit,
        "created_at": created_at
        or datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    validate_run_manifest(manifest)
    metrics_path = out_dir / METRICS_NAME
    manifest_path = out_dir / MANIFEST_NAME
    existed = metrics_path.exists() and manifest_path.exists()
    staged_metrics = _stage_text(out_dir, METRICS_NAME, metrics_text)
    staged_manifest: Path | None = None
    try:
        staged_manifest = _stage_text(out_dir, MANIFEST_NAME, manifest_text)
        os.replace(staged_metrics, metrics_path)
        os.replace(staged_manifest, manifest_path)
    except BaseException:
        staged_metrics.unlink(missing_ok=True)
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
        if not existed:
            metrics_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        raise
    return metrics_path, manifest_path
