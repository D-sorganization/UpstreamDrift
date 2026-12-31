"""OpenSim 4.6 deterministic batch-stepping and output-stream provenance gate.

Pure Python stdlib + NumPy float64 validation module for OpenSim 4.6 fixed-step
integration schedules, SI analysis output tables, POD ABI v1 step receipts, and
RFC-8259 canonical SHA-256 provenance receipts (Refs #16346).

Invariants:
    - Zero ``opensim`` imports (offline, pure-Python safe).
    - Zero ``assert`` statements (safe under ``python -O``).
    - Zero ``print()`` calls.
    - Caller NumPy buffers are never mutated in place.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

UD_OSIM_ABI_MAJOR: int = 1
OPENSIM_EXPECTED_MAJOR: int = 4
OPENSIM_EXPECTED_MINOR: int = 6
OPENSIM_EXPECTED_SIZEOF_REAL: int = 8
MAX_STEP_JITTER_ATOL_S: float = 1.0e-12
SCHEMA_VERSION: str = "opensim_batch_stepping_provenance.v1"
EXPECTED_FRAME_ID: str = "z_up_rh"
EXPECTED_UNITS_SYSTEM: str = "SI"
EXPECTED_INTEGRATOR_MODE: str = "fixed_step"
ALLOWED_SI_COLUMN_UNITS: frozenset[str] = frozenset(
    {
        "s",
        "m",
        "rad",
        "m/s",
        "rad/s",
        "m/s^2",
        "rad/s^2",
        "N",
        "N*m",
        "W",
        "J",
        "1",
    }
)


class BatchSteppingGateError(ValueError):
    """Base error raised by the OpenSim batch-stepping provenance gate."""


class BatchSteppingNumericError(BatchSteppingGateError):
    """Raised when a scalar or array violates pre-coercion numeric hygiene."""


class FixedStepDriftError(BatchSteppingGateError):
    """Raised when a timestamp schedule violates deterministic fixed-step bounds."""


class AnalysisSchemaError(BatchSteppingGateError):
    """Raised when an analysis output table violates schema or SI unit pins."""


class PodStepReceiptError(BatchSteppingGateError):
    """Raised when a POD step receipt violates ABI, version, or status pins."""


@dataclass(frozen=True, slots=True)
class AnalysisOutputTableV1:
    """Immutable container describing an OpenSim analysis output table."""

    analysis_name: str
    frame_id: str
    units_system: str
    time_s: np.ndarray
    column_units: Mapping[str, str]
    columns: Mapping[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class PodStepReceiptV1:
    """Immutable POD receipt emitted across the UD_OSIM_ABI_MAJOR=1 boundary."""

    abi_major: int
    opensim_major: int
    opensim_minor: int
    sizeof_real: int
    integrator_mode: str
    step_count: int
    dt_s: float
    status_code: int


@dataclass(frozen=True, slots=True)
class BatchSteppingProvenanceReceiptV1:
    """Canonical frozen provenance receipt sealed with RFC-8259 SHA-256."""

    schema_version: str
    analysis_name: str
    frame_id: str
    units_system: str
    abi_major: int
    step_count: int
    dt_s: float
    t_start_s: float
    t_end_s: float
    max_step_jitter_s: float
    column_units: tuple[tuple[str, str], ...]
    column_sha256s: tuple[tuple[str, str], ...]
    receipt_sha256: str


def _canonical_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_finite_f64(raw: object, name: str) -> float:
    if isinstance(raw, (bool, np.bool_, complex, np.complexfloating)):
        raise BatchSteppingNumericError(
            f"{name} must be a real finite number, got {type(raw).__name__}"
        )
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise BatchSteppingNumericError(
            f"{name} must be a real finite number, got {type(raw).__name__}"
        )
    try:
        value = float(raw)
    except OverflowError as exc:
        raise BatchSteppingNumericError(f"{name} overflows float64 conversion") from exc
    if not math.isfinite(value):
        raise BatchSteppingNumericError(f"{name} must be finite, got {value!r}")
    return _canonical_zero(value)


def _require_f64_1d(raw: object, name: str) -> np.ndarray:
    if not isinstance(raw, np.ndarray):
        raise BatchSteppingNumericError(
            f"{name} must be a numpy.ndarray, got {type(raw).__name__}"
        )
    if raw.dtype == np.bool_ or raw.dtype == object:
        raise BatchSteppingNumericError(f"{name} has forbidden dtype {raw.dtype}")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise BatchSteppingNumericError(f"{name} must not be complex")
    if not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise BatchSteppingNumericError(f"{name} has non-numeric dtype {raw.dtype}")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if arr.ndim != 1:
        raise BatchSteppingNumericError(f"{name} must be 1D, got ndim={arr.ndim}")
    if not bool(np.all(np.isfinite(arr))):
        raise BatchSteppingNumericError(f"{name} contains non-finite values")
    arr[arr == 0.0] = 0.0
    arr.setflags(write=False)
    return arr


def _require_strict_int(
    raw: object, name: str, err_cls: type[BatchSteppingGateError]
) -> int:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise err_cls(f"{name} must be a strict int, got {type(raw).__name__}")
    return int(raw)


def _require_non_empty_ascii(
    raw: object, name: str, err_cls: type[BatchSteppingGateError]
) -> str:
    if not isinstance(raw, str) or not raw.strip() or not raw.isascii():
        raise err_cls(f"{name} must be a non-empty ASCII string")
    return raw


def _sha256_f64_array(arr: np.ndarray) -> str:
    canonical = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _receipt_payload(
    receipt: BatchSteppingProvenanceReceiptV1,
) -> dict[str, object]:
    return {
        "schema_version": receipt.schema_version,
        "analysis_name": receipt.analysis_name,
        "frame_id": receipt.frame_id,
        "units_system": receipt.units_system,
        "abi_major": receipt.abi_major,
        "step_count": receipt.step_count,
        "dt_s": _canonical_zero(receipt.dt_s),
        "t_start_s": _canonical_zero(receipt.t_start_s),
        "t_end_s": _canonical_zero(receipt.t_end_s),
        "max_step_jitter_s": _canonical_zero(receipt.max_step_jitter_s),
        "column_units": [[k, v] for k, v in receipt.column_units],
        "column_sha256s": [[k, v] for k, v in receipt.column_sha256s],
    }


def _seal_rfc8259_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_fixed_step_schedule(
    time_s: np.ndarray,
    dt_s: float,
    *,
    jitter_atol_s: float = MAX_STEP_JITTER_ATOL_S,
) -> tuple[np.ndarray, float, float]:
    """Validate a strictly increasing, uniform fixed-step timestamp vector.

    Args:
        time_s: 1D timestamp array in seconds.
        dt_s: Nominal fixed step size in seconds (must be positive and finite).
        jitter_atol_s: Maximum allowed step-spacing deviation in seconds.

    Returns:
        Tuple of ``(read_only_time_s, canonical_dt_s, max_step_jitter_s)``.

    Raises:
        BatchSteppingNumericError: If inputs fail pre-coercion numeric hygiene.
        FixedStepDriftError: If step size, monotonicity, or jitter bounds fail.
    """
    dt_val = _require_finite_f64(dt_s, "dt_s")
    jitter_val = _require_finite_f64(jitter_atol_s, "jitter_atol_s")
    if dt_val <= 0.0:
        raise FixedStepDriftError(f"dt_s must be > 0.0, got {dt_val!r}")
    if jitter_val < 0.0 or jitter_val > MAX_STEP_JITTER_ATOL_S:
        raise FixedStepDriftError(
            f"jitter_atol_s must be in [0.0, {MAX_STEP_JITTER_ATOL_S}], got {jitter_val!r}"
        )

    ts = _require_f64_1d(time_s, "time_s")
    if ts.shape[0] < 2:
        raise FixedStepDriftError(f"time_s requires length >= 2, got {ts.shape[0]}")

    diffs = np.diff(ts)
    if not bool(np.all(diffs > 0.0)):
        raise FixedStepDriftError("time_s must be strictly increasing")

    max_jitter = _canonical_zero(float(np.max(np.abs(diffs - dt_val))))
    if max_jitter > jitter_val:
        raise FixedStepDriftError(
            f"fixed-step jitter {max_jitter:.3e} s exceeds tolerance {jitter_val:.3e} s"
        )
    return ts, dt_val, max_jitter


def validate_analysis_output_table(
    table: AnalysisOutputTableV1,
) -> tuple[np.ndarray, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Validate an analysis output table's frame, SI unit pin, and row parity.

    Args:
        table: Analysis output table descriptor.

    Returns:
        Tuple of ``(read_only_time_s, sorted_column_units, sorted_column_sha256s)``.

    Raises:
        BatchSteppingNumericError: If numeric arrays fail pre-coercion checks.
        AnalysisSchemaError: If frame, units, names, or row lengths mismatch.
    """
    _require_non_empty_ascii(table.analysis_name, "analysis_name", AnalysisSchemaError)
    if table.frame_id != EXPECTED_FRAME_ID:
        raise AnalysisSchemaError(
            f"frame_id must be {EXPECTED_FRAME_ID!r}, got {table.frame_id!r}"
        )
    if table.units_system != EXPECTED_UNITS_SYSTEM:
        raise AnalysisSchemaError(
            f"units_system must be {EXPECTED_UNITS_SYSTEM!r}, got {table.units_system!r}"
        )

    ts = _require_f64_1d(table.time_s, "time_s")
    n_rows = int(ts.shape[0])

    if not table.columns or not table.column_units:
        raise AnalysisSchemaError("columns and column_units must be non-empty")
    if set(table.columns.keys()) != set(table.column_units.keys()):
        raise AnalysisSchemaError("columns and column_units keys must match exactly")

    unit_pairs: list[tuple[str, str]] = []
    sha_pairs: list[tuple[str, str]] = []
    for col_name in sorted(table.columns.keys()):
        _require_non_empty_ascii(col_name, "column name", AnalysisSchemaError)
        unit = table.column_units[col_name]
        if unit not in ALLOWED_SI_COLUMN_UNITS:
            raise AnalysisSchemaError(
                f"column {col_name!r} unit {unit!r} is not an allowed SI unit"
            )
        col = _require_f64_1d(table.columns[col_name], f"columns[{col_name!r}]")
        if col.shape[0] != n_rows:
            raise AnalysisSchemaError(
                f"column {col_name!r} length {col.shape[0]} != time_s length {n_rows}"
            )
        unit_pairs.append((col_name, unit))
        sha_pairs.append((col_name, _sha256_f64_array(col)))

    return ts, tuple(unit_pairs), tuple(sha_pairs)


def validate_pod_step_receipt(
    receipt: PodStepReceiptV1,
    *,
    expected_step_count: int,
    expected_dt_s: float,
) -> PodStepReceiptV1:
    """Validate a POD step receipt against ABI, version, mode, and status pins.

    Args:
        receipt: POD step receipt from the OpenSim ABI boundary.
        expected_step_count: Required step count (``len(time_s) - 1``).
        expected_dt_s: Required fixed step size in seconds.

    Returns:
        Canonicalized ``PodStepReceiptV1`` instance.

    Raises:
        BatchSteppingNumericError: If ``dt_s`` fails pre-coercion checks.
        PodStepReceiptError: If ABI, version, mode, count, dt, or status fails.
    """
    abi = _require_strict_int(receipt.abi_major, "abi_major", PodStepReceiptError)
    major = _require_strict_int(
        receipt.opensim_major, "opensim_major", PodStepReceiptError
    )
    minor = _require_strict_int(
        receipt.opensim_minor, "opensim_minor", PodStepReceiptError
    )
    sizeof_real = _require_strict_int(
        receipt.sizeof_real, "sizeof_real", PodStepReceiptError
    )
    step_count = _require_strict_int(
        receipt.step_count, "step_count", PodStepReceiptError
    )
    status_code = _require_strict_int(
        receipt.status_code, "status_code", PodStepReceiptError
    )
    pod_dt = _require_finite_f64(receipt.dt_s, "pod_receipt.dt_s")

    if abi != UD_OSIM_ABI_MAJOR:
        raise PodStepReceiptError(f"abi_major must be {UD_OSIM_ABI_MAJOR}, got {abi}")
    if major != OPENSIM_EXPECTED_MAJOR or minor != OPENSIM_EXPECTED_MINOR:
        raise PodStepReceiptError(
            f"OpenSim version must be {OPENSIM_EXPECTED_MAJOR}.{OPENSIM_EXPECTED_MINOR}, "
            f"got {major}.{minor}"
        )
    if sizeof_real != OPENSIM_EXPECTED_SIZEOF_REAL:
        raise PodStepReceiptError(
            f"sizeof_real must be {OPENSIM_EXPECTED_SIZEOF_REAL}, got {sizeof_real}"
        )
    if receipt.integrator_mode != EXPECTED_INTEGRATOR_MODE:
        raise PodStepReceiptError(
            f"integrator_mode must be {EXPECTED_INTEGRATOR_MODE!r}, "
            f"got {receipt.integrator_mode!r}"
        )
    if step_count != expected_step_count:
        raise PodStepReceiptError(
            f"step_count {step_count} != expected {expected_step_count}"
        )
    if status_code != 0:
        raise PodStepReceiptError(f"status_code must be 0, got {status_code}")
    if not math.isclose(
        pod_dt, expected_dt_s, rel_tol=0.0, abs_tol=MAX_STEP_JITTER_ATOL_S
    ):
        raise PodStepReceiptError(
            f"pod_receipt.dt_s {pod_dt!r} != expected {expected_dt_s!r}"
        )

    return PodStepReceiptV1(
        abi_major=abi,
        opensim_major=major,
        opensim_minor=minor,
        sizeof_real=sizeof_real,
        integrator_mode=receipt.integrator_mode,
        step_count=step_count,
        dt_s=pod_dt,
        status_code=status_code,
    )


def evaluate_batch_stepping_gate(
    dt_s: float,
    table: AnalysisOutputTableV1,
    pod_receipt: PodStepReceiptV1,
    *,
    jitter_atol_s: float = MAX_STEP_JITTER_ATOL_S,
) -> BatchSteppingProvenanceReceiptV1:
    """Evaluate all batch-stepping gates and seal a provenance receipt.

    Args:
        dt_s: Nominal fixed step size in seconds.
        table: Analysis output table descriptor.
        pod_receipt: POD step receipt from the OpenSim ABI boundary.
        jitter_atol_s: Maximum allowed step-spacing deviation in seconds.

    Returns:
        Frozen ``BatchSteppingProvenanceReceiptV1`` sealed with SHA-256.
    """
    ts, dt_canon, max_jitter = validate_fixed_step_schedule(
        table.time_s, dt_s, jitter_atol_s=jitter_atol_s
    )
    _, unit_pairs, sha_pairs = validate_analysis_output_table(table)
    step_count = int(ts.shape[0]) - 1
    canon_pod = validate_pod_step_receipt(
        pod_receipt,
        expected_step_count=step_count,
        expected_dt_s=dt_canon,
    )

    unsealed = BatchSteppingProvenanceReceiptV1(
        schema_version=SCHEMA_VERSION,
        analysis_name=table.analysis_name,
        frame_id=table.frame_id,
        units_system=table.units_system,
        abi_major=canon_pod.abi_major,
        step_count=step_count,
        dt_s=dt_canon,
        t_start_s=_canonical_zero(float(ts[0])),
        t_end_s=_canonical_zero(float(ts[-1])),
        max_step_jitter_s=max_jitter,
        column_units=unit_pairs,
        column_sha256s=sha_pairs,
        receipt_sha256="",
    )
    digest = _seal_rfc8259_sha256(_receipt_payload(unsealed))
    return BatchSteppingProvenanceReceiptV1(
        schema_version=unsealed.schema_version,
        analysis_name=unsealed.analysis_name,
        frame_id=unsealed.frame_id,
        units_system=unsealed.units_system,
        abi_major=unsealed.abi_major,
        step_count=unsealed.step_count,
        dt_s=unsealed.dt_s,
        t_start_s=unsealed.t_start_s,
        t_end_s=unsealed.t_end_s,
        max_step_jitter_s=unsealed.max_step_jitter_s,
        column_units=unsealed.column_units,
        column_sha256s=unsealed.column_sha256s,
        receipt_sha256=digest,
    )


def verify_batch_stepping_receipt_digest(
    receipt: BatchSteppingProvenanceReceiptV1,
) -> bool:
    """Verify a provenance receipt's SHA-256 digest using constant-time compare.

    Args:
        receipt: Previously sealed provenance receipt.

    Returns:
        ``True`` if the recomputed RFC-8259 SHA-256 digest matches exactly.
    """
    if not isinstance(receipt.receipt_sha256, str) or len(receipt.receipt_sha256) != 64:
        return False
    try:
        expected = _seal_rfc8259_sha256(_receipt_payload(receipt))
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, receipt.receipt_sha256)


__all__ = [
    "ALLOWED_SI_COLUMN_UNITS",
    "EXPECTED_FRAME_ID",
    "EXPECTED_INTEGRATOR_MODE",
    "EXPECTED_UNITS_SYSTEM",
    "MAX_STEP_JITTER_ATOL_S",
    "OPENSIM_EXPECTED_MAJOR",
    "OPENSIM_EXPECTED_MINOR",
    "OPENSIM_EXPECTED_SIZEOF_REAL",
    "SCHEMA_VERSION",
    "UD_OSIM_ABI_MAJOR",
    "AnalysisOutputTableV1",
    "AnalysisSchemaError",
    "BatchSteppingGateError",
    "BatchSteppingNumericError",
    "BatchSteppingProvenanceReceiptV1",
    "FixedStepDriftError",
    "PodStepReceiptError",
    "PodStepReceiptV1",
    "evaluate_batch_stepping_gate",
    "validate_analysis_output_table",
    "validate_fixed_step_schedule",
    "validate_pod_step_receipt",
    "verify_batch_stepping_receipt_digest",
]
