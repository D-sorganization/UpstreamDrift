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
import numbers
from pathlib import Path
import re
from typing import Final, Literal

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
    estimate_segment_scales,
)
from src.shared.python.motion_matching.tour_capture_contract import TourCapture
from src.sim_run.manifest import (
    RUN_MANIFEST_SCHEMA_VERSION,
    SHA256_PATTERN,
    validate_run_manifest,
)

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


def _require_real_number(value: object, field: str) -> object:
    """Reject bool/str/complex/non-numeric and non-finite values (DbC)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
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
    def _provenance_nonempty(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"provenance must be a non-empty string; got {value!r}")
        return value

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
    if not isinstance(capture_sha256, str) or not re.fullmatch(
        SHA256_PATTERN, capture_sha256
    ):
        raise ValueError("capture_sha256 must be a 64-char lowercase hex digest")
    if not isinstance(bounds, ScalingBounds):
        raise ValueError(f"bounds must be a ScalingBounds; got {type(bounds).__name__}")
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
        bounds=bounds.model_copy(),
        segments=segments,
        verdict="fail" if failed else "pass",
        failed_segments=failed,
    )


def _revalidate(metrics: ScalingCheckMetrics) -> ScalingCheckMetrics:
    """Re-run pydantic validation over a record; forge/corruption fails closed."""
    try:
        return ScalingCheckMetrics.model_validate(metrics.model_dump(warnings=False))
    except (
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        PydanticSerializationError,
    ) as exc:
        raise ValueError(
            f"metrics record fails re-validation as a ScalingCheckMetrics: {exc}"
        ) from exc


def verify_scaling_check_metrics(metrics: ScalingCheckMetrics) -> ScalingCheckMetrics:
    """Recompute every derived field of a scaling-check record; reject forgeries.

    Re-validates the record (so ``object.__setattr__`` forgeries with NaN/inf,
    zero/negative lengths, wrong types or a mutated ``DEFAULT_BOUNDS`` fail
    closed), then recomputes (relative tolerance ``SCALE_FACTOR_REL_TOL``) scale
    factors from measured/nominal lengths, per-segment reasons and plausibility
    from the recorded bounds, and ``failed_segments``/``verdict`` from those.
    Raises ``ValueError`` naming the mismatched field on any disagreement, so a
    hand-edited ``verdict: pass`` cannot launder a failed gate.

    Postcondition: returns ``metrics`` unchanged only if it is self-consistent.
    """
    if not isinstance(metrics, ScalingCheckMetrics):
        raise ValueError(
            f"metrics must be a ScalingCheckMetrics; got {type(metrics).__name__}"
        )
    metrics = _revalidate(metrics)
    if not metrics.segments:
        raise ValueError("segments must be non-empty")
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


def write_scaling_check(
    metrics: ScalingCheckMetrics,
    out_dir: Path,
    *,
    ud_commit: str,
    created_at: str | None = None,
) -> tuple[Path, Path]:
    """Write the metrics JSON and a validated RUN manifest; return both paths.

    Raises:
        RunManifestError: if ``ud_commit`` or ``created_at`` is invalid; nothing
            is left half-written because the manifest is validated first.
    """
    verify_scaling_check_metrics(metrics)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_text = json.dumps(metrics.model_dump(mode="json"), indent=2) + "\n"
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
    validate_run_manifest(manifest)
    metrics_path = out_dir / METRICS_NAME
    manifest_path = out_dir / MANIFEST_NAME
    metrics_path.write_text(metrics_text, encoding="utf-8", newline="\n")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return metrics_path, manifest_path
