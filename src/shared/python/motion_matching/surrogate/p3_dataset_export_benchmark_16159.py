"""Phase P3 versioned dataset export & #13777/#14475 warm-start benchmark gate (#16159).

Implements the ``swing-perturbation-dataset-v1`` export bundle with rejected-row
retention, torque-only actuation separation, replay-provenance and zero-synthetic
leakage guards, #13777 warm-start simulator-call speedup gating, and RFC-8259
canonical JSON SHA-256 manifest/verdict sealing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from src.shared.python.core.contracts.exceptions import ContractViolationError

SCHEMA_VERSION: Final[str] = "swing-perturbation-dataset-v1"
MANIFEST_SCHEMA: Final[str] = "p3-dataset-export-benchmark-v1"
FRAME_ID: Final[str] = "z_up_rh"
UNITS: Final[str] = "SI"
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
_EMPTY_SHA256_PREFIX: Final[str] = "e3b0c442"
_ALLOWED_CONSUMERS: Final[frozenset[str]] = frozenset({"#13777", "#14475"})
_ALL_EVIDENCE_LEVELS: Final[frozenset[str]] = frozenset(
    {"synthetic", "native_sim", "open_loop_replay", "physical_qualified"}
)
_REPLAY_EVIDENCE_LEVELS: Final[frozenset[str]] = frozenset(
    {"open_loop_replay", "physical_qualified"}
)
_COMMIT_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_BASIS_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9._:/-]{3,64}$")


class P3ExportContractError(ContractViolationError, ValueError):
    """Base contract violation for #16159 P3 dataset export & benchmark gate."""

    def __init__(self, message: str, *, contract_type: str = "Contract") -> None:
        super().__init__(contract_type, message)


class ActuationSeparationError(P3ExportContractError):
    """Raised when non-torque actuation modes violate torque-only separation."""


class SyntheticLeakageError(P3ExportContractError):
    """Raised when synthetic or non-replay rows enter warm-start benchmarking."""


class ReplayProvenanceError(P3ExportContractError):
    """Raised when replay receipt SHA-256 provenance is missing or malformed."""


class BenchmarkAccuracyMismatchError(P3ExportContractError):
    """Raised when baseline or warm-start delivery error exceeds target tolerance."""


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_f64(
    value: object,
    name: str,
    *,
    non_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise P3ExportContractError(f"{name} must be finite, got {value!r}")
    if non_negative and val < 0.0:
        raise P3ExportContractError(f"{name} must be non-negative, got {val!r}")
    if not allow_zero and val <= 0.0:
        raise P3ExportContractError(f"{name} must be positive, got {val!r}")
    return _normalize_zero(val)


def _require_pos_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    val = int(value)
    if val <= 0:
        raise P3ExportContractError(f"{name} must be > 0, got {val}")
    return val


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise P3ExportContractError(f"{name} must be a non-empty string")
    return value


def _require_sha256(
    value: object,
    name: str,
    *,
    error_cls: type[P3ExportContractError] = P3ExportContractError,
) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise error_cls(f"{name} must be a lowercase 64-hex SHA-256 digest")
    if value == EMPTY_SHA256 or value.startswith(_EMPTY_SHA256_PREFIX):
        raise error_cls(f"{name} must not be EMPTY_SHA256")
    return value


def _normalize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return _normalize_zero(obj)
    if isinstance(obj, dict):
        return {k: _normalize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_json_value(item) for item in obj]
    return obj


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    normalized = _normalize_json_value(payload)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ExportRowV1:
    """Validated ``swing-perturbation-dataset-v1`` row for Phase P3 export."""

    row_id: str
    anchor_id: str
    anchor_commit: str
    model_hash: str
    basis_id: str
    actuation_mode: str
    evidence_level: str
    is_accepted: bool
    reject_reason: str | None
    replay_receipt_sha256: str | None
    delivery_error_norm: float

    def __post_init__(self) -> None:
        _require_non_empty_str(self.row_id, "row_id")
        _require_non_empty_str(self.anchor_id, "anchor_id")
        if not isinstance(self.anchor_commit, str) or not _COMMIT_RE.match(
            self.anchor_commit
        ):
            raise P3ExportContractError(
                "anchor_commit must be 7-40 lowercase hex characters"
            )
        _require_sha256(self.model_hash, "model_hash")
        if not isinstance(self.basis_id, str) or not _BASIS_ID_RE.match(self.basis_id):
            raise P3ExportContractError("basis_id must match ^[a-z0-9._:/-]{3,64}$")
        if self.actuation_mode != "torque_only":
            raise ActuationSeparationError(
                f"actuation_mode must be 'torque_only', got {self.actuation_mode!r}"
            )
        if self.evidence_level not in _ALL_EVIDENCE_LEVELS:
            raise P3ExportContractError(
                f"evidence_level must be one of {sorted(_ALL_EVIDENCE_LEVELS)}, "
                f"got {self.evidence_level!r}"
            )
        if not isinstance(self.is_accepted, bool):
            raise TypeError("is_accepted must be a bool")
        if self.is_accepted:
            if self.reject_reason is not None:
                raise P3ExportContractError(
                    "reject_reason must be None when is_accepted is True"
                )
        elif not isinstance(self.reject_reason, str) or not self.reject_reason.strip():
            raise P3ExportContractError(
                "reject_reason must be non-empty when is_accepted is False"
            )

        if self.replay_receipt_sha256 is not None:
            _require_sha256(
                self.replay_receipt_sha256,
                "replay_receipt_sha256",
                error_cls=ReplayProvenanceError,
            )
        elif self.is_accepted and self.evidence_level in _REPLAY_EVIDENCE_LEVELS:
            raise ReplayProvenanceError(
                "replay_receipt_sha256 is required for replay-qualified rows"
            )

        err = _require_f64(self.delivery_error_norm, "delivery_error_norm")
        object.__setattr__(self, "delivery_error_norm", err)


@dataclass(frozen=True, slots=True)
class WarmStartBenchmarkTrialV1:
    """Single #13777 warm-start vs. baseline simulator-call benchmark trial."""

    trial_id: str
    target_accuracy_tol: float
    baseline_13777_calls: int
    baseline_13777_delivery_error: float
    warmstart_calls: int
    warmstart_delivery_error: float
    training_row_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.trial_id, "trial_id")
        tol = _require_f64(
            self.target_accuracy_tol, "target_accuracy_tol", allow_zero=False
        )
        base_calls = _require_pos_int(self.baseline_13777_calls, "baseline_13777_calls")
        base_err = _require_f64(
            self.baseline_13777_delivery_error, "baseline_13777_delivery_error"
        )
        warm_calls = _require_pos_int(self.warmstart_calls, "warmstart_calls")
        warm_err = _require_f64(
            self.warmstart_delivery_error, "warmstart_delivery_error"
        )
        if isinstance(self.training_row_ids, (str, bytes)) or not isinstance(
            self.training_row_ids, Sequence
        ):
            raise TypeError("training_row_ids must be a sequence of row_id strings")
        row_ids = tuple(
            _require_non_empty_str(rid, "training_row_ids[]")
            for rid in self.training_row_ids
        )
        if not row_ids:
            raise P3ExportContractError("training_row_ids must be non-empty")
        if len(set(row_ids)) != len(row_ids):
            raise P3ExportContractError("training_row_ids must be unique")

        object.__setattr__(self, "target_accuracy_tol", tol)
        object.__setattr__(self, "baseline_13777_calls", base_calls)
        object.__setattr__(self, "baseline_13777_delivery_error", base_err)
        object.__setattr__(self, "warmstart_calls", warm_calls)
        object.__setattr__(self, "warmstart_delivery_error", warm_err)
        object.__setattr__(self, "training_row_ids", row_ids)


@dataclass(frozen=True, slots=True)
class P3ExportBundleV1:
    """Versioned ``swing-perturbation-dataset-v1`` export bundle with SHA-256 seal."""

    schema_version: str
    manifest_schema: str
    frame_id: str
    units: str
    consumer_targets: tuple[str, ...]
    rows: tuple[ExportRowV1, ...]
    total_rows: int
    accepted_rows: int
    rejected_rows: int
    replay_eligible_row_ids: tuple[str, ...]
    retained_rejected_row_ids: tuple[str, ...]
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class WarmStartBenchmarkVerdictV1:
    """Sealed verdict for #13777 warm-start simulator-call speedup gate."""

    manifest_schema: str
    bundle_manifest_sha256: str
    min_speedup: float
    baseline_total_calls: int
    warmstart_total_calls: int
    speedup_ratio: float
    speedup_gate_passed: bool
    trial_ids: tuple[str, ...]
    verdict_sha256: str


def _row_payload(row: ExportRowV1) -> dict[str, Any]:
    return {
        "row_id": row.row_id,
        "anchor_id": row.anchor_id,
        "anchor_commit": row.anchor_commit,
        "model_hash": row.model_hash,
        "basis_id": row.basis_id,
        "actuation_mode": row.actuation_mode,
        "evidence_level": row.evidence_level,
        "is_accepted": row.is_accepted,
        "reject_reason": row.reject_reason,
        "replay_receipt_sha256": row.replay_receipt_sha256,
        "delivery_error_norm": row.delivery_error_norm,
    }


def _bundle_payload(bundle: P3ExportBundleV1) -> dict[str, Any]:
    return {
        "schema_version": bundle.schema_version,
        "manifest_schema": bundle.manifest_schema,
        "frame_id": bundle.frame_id,
        "units": bundle.units,
        "consumer_targets": list(bundle.consumer_targets),
        "total_rows": bundle.total_rows,
        "accepted_rows": bundle.accepted_rows,
        "rejected_rows": bundle.rejected_rows,
        "replay_eligible_row_ids": list(bundle.replay_eligible_row_ids),
        "retained_rejected_row_ids": list(bundle.retained_rejected_row_ids),
        "rows": [_row_payload(r) for r in bundle.rows],
    }


def _verdict_payload(verdict: WarmStartBenchmarkVerdictV1) -> dict[str, Any]:
    return {
        "manifest_schema": verdict.manifest_schema,
        "bundle_manifest_sha256": verdict.bundle_manifest_sha256,
        "min_speedup": verdict.min_speedup,
        "baseline_total_calls": verdict.baseline_total_calls,
        "warmstart_total_calls": verdict.warmstart_total_calls,
        "speedup_ratio": verdict.speedup_ratio,
        "speedup_gate_passed": verdict.speedup_gate_passed,
        "trial_ids": list(verdict.trial_ids),
    }


def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    val = int(value)
    if val < 0:
        raise P3ExportContractError(f"{name} must be >= 0, got {val}")
    return val


def verify_bundle_manifest_digest(bundle: P3ExportBundleV1) -> bool:
    """Verify a bundle by recomputing its structure and RFC-8259 digest.

    Recomputation (not digest comparison alone) rejects forged records whose
    digest was recomputed over inconsistent totals, row accounting, or
    consumer targets.
    """
    if not isinstance(bundle, P3ExportBundleV1):
        return False
    try:
        if (
            bundle.schema_version != SCHEMA_VERSION
            or bundle.manifest_schema != MANIFEST_SCHEMA
            or bundle.frame_id != FRAME_ID
            or bundle.units != UNITS
            or not isinstance(bundle.manifest_sha256, str)
        ):
            return False
        if isinstance(bundle.consumer_targets, (str, bytes)) or not isinstance(
            bundle.consumer_targets, Sequence
        ):
            return False
        targets = tuple(bundle.consumer_targets)
        if (
            not targets
            or targets != tuple(sorted(set(targets)))
            or not set(targets).issubset(_ALLOWED_CONSUMERS)
            or any(not isinstance(t, str) for t in targets)
        ):
            return False
        if isinstance(bundle.rows, (str, bytes)) or not isinstance(
            bundle.rows, Sequence
        ):
            return False
        rows = tuple(bundle.rows)
        if any(not isinstance(r, ExportRowV1) for r in rows):
            return False
        # Re-validate every row from its payload so forged fields fail closed.
        for row in rows:
            if ExportRowV1(**_row_payload(row)) != row:
                return False
        row_ids = tuple(r.row_id for r in rows)
        if row_ids != tuple(sorted(row_ids)) or len(set(row_ids)) != len(row_ids):
            return False
        accepted = sum(1 for r in rows if r.is_accepted)
        expected_replay = tuple(
            r.row_id
            for r in rows
            if r.is_accepted and r.evidence_level in _REPLAY_EVIDENCE_LEVELS
        )
        expected_rejected = tuple(r.row_id for r in rows if not r.is_accepted)
        if (
            _require_non_negative_int(bundle.total_rows, "total_rows") != len(rows)
            or _require_non_negative_int(bundle.accepted_rows, "accepted_rows")
            != accepted
            or _require_non_negative_int(bundle.rejected_rows, "rejected_rows")
            != len(rows) - accepted
            or bundle.consumer_targets != targets
            or bundle.rows != rows
            or bundle.replay_eligible_row_ids != expected_replay
            or bundle.retained_rejected_row_ids != expected_rejected
        ):
            return False
        expected = _canonical_json_sha256(_bundle_payload(bundle))
    except (TypeError, ValueError, AttributeError):
        return False
    return hmac.compare_digest(expected, bundle.manifest_sha256)


def verify_benchmark_verdict_digest(verdict: WarmStartBenchmarkVerdictV1) -> bool:
    """Verify a verdict by recomputing speedup/gate from its totals, then digest.

    Recomputation (not digest comparison alone) rejects forged records whose
    digest was recomputed over an inflated speedup ratio or flipped gate.
    Float agreement uses a relative tolerance scaled by the expected ratio.
    """
    if not isinstance(verdict, WarmStartBenchmarkVerdictV1):
        return False
    try:
        if verdict.manifest_schema != MANIFEST_SCHEMA or not isinstance(
            verdict.verdict_sha256, str
        ):
            return False
        _require_sha256(verdict.bundle_manifest_sha256, "bundle_manifest_sha256")
        min_speedup = _require_f64(verdict.min_speedup, "min_speedup", allow_zero=False)
        if min_speedup < 1.0 or verdict.min_speedup != min_speedup:
            return False
        baseline_total = _require_pos_int(
            verdict.baseline_total_calls, "baseline_total_calls"
        )
        warmstart_total = _require_pos_int(
            verdict.warmstart_total_calls, "warmstart_total_calls"
        )
        if verdict.baseline_total_calls != baseline_total or (
            verdict.warmstart_total_calls != warmstart_total
        ):
            return False
        ratio = _require_f64(verdict.speedup_ratio, "speedup_ratio", allow_zero=False)
        expected_ratio = _normalize_zero(float(baseline_total) / float(warmstart_total))
        if not math.isclose(ratio, expected_ratio, rel_tol=1e-12, abs_tol=0.0):
            return False
        if not isinstance(verdict.speedup_gate_passed, bool) or (
            verdict.speedup_gate_passed != (expected_ratio >= min_speedup)
        ):
            return False
        if isinstance(verdict.trial_ids, (str, bytes)) or not isinstance(
            verdict.trial_ids, Sequence
        ):
            return False
        trial_ids = tuple(verdict.trial_ids)
        if (
            not trial_ids
            or verdict.trial_ids != trial_ids
            or len(set(trial_ids)) != len(trial_ids)
            or any(not isinstance(t, str) or not t.strip() for t in trial_ids)
        ):
            return False
        expected = _canonical_json_sha256(_verdict_payload(verdict))
    except (TypeError, ValueError, AttributeError):
        return False
    return hmac.compare_digest(expected, verdict.verdict_sha256)


def build_p3_export_bundle(
    rows: Sequence[ExportRowV1],
    *,
    consumer_targets: Sequence[str] = ("#13777", "#14475"),
) -> P3ExportBundleV1:
    """Build a canonically sorted, SHA-256-sealed Phase P3 dataset export bundle."""
    if isinstance(consumer_targets, (str, bytes)) or not isinstance(
        consumer_targets, Sequence
    ):
        raise TypeError("consumer_targets must be a sequence of target identifiers")
    targets_set = set(consumer_targets)
    if not targets_set or not targets_set.issubset(_ALLOWED_CONSUMERS):
        raise P3ExportContractError(
            f"consumer_targets must be a non-empty subset of {sorted(_ALLOWED_CONSUMERS)}"
        )
    sorted_targets = tuple(sorted(targets_set))

    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of ExportRowV1")
    seen_ids: set[str] = set()
    validated_rows: list[ExportRowV1] = []
    for item in rows:
        if not isinstance(item, ExportRowV1):
            raise TypeError(f"Expected ExportRowV1, got {type(item).__name__}")
        if item.row_id in seen_ids:
            raise P3ExportContractError(f"Duplicate row_id {item.row_id!r}")
        seen_ids.add(item.row_id)
        validated_rows.append(item)

    sorted_rows = tuple(sorted(validated_rows, key=lambda r: r.row_id))
    accepted_rows = sum(1 for r in sorted_rows if r.is_accepted)
    rejected_rows = len(sorted_rows) - accepted_rows
    replay_eligible_ids = tuple(
        r.row_id
        for r in sorted_rows
        if r.is_accepted and r.evidence_level in _REPLAY_EVIDENCE_LEVELS
    )
    retained_rejected_ids = tuple(r.row_id for r in sorted_rows if not r.is_accepted)

    draft = P3ExportBundleV1(
        schema_version=SCHEMA_VERSION,
        manifest_schema=MANIFEST_SCHEMA,
        frame_id=FRAME_ID,
        units=UNITS,
        consumer_targets=sorted_targets,
        rows=sorted_rows,
        total_rows=len(sorted_rows),
        accepted_rows=accepted_rows,
        rejected_rows=rejected_rows,
        replay_eligible_row_ids=replay_eligible_ids,
        retained_rejected_row_ids=retained_rejected_ids,
        manifest_sha256="",
    )
    digest = _canonical_json_sha256(_bundle_payload(draft))
    bundle = P3ExportBundleV1(
        schema_version=draft.schema_version,
        manifest_schema=draft.manifest_schema,
        frame_id=draft.frame_id,
        units=draft.units,
        consumer_targets=draft.consumer_targets,
        rows=draft.rows,
        total_rows=draft.total_rows,
        accepted_rows=draft.accepted_rows,
        rejected_rows=draft.rejected_rows,
        replay_eligible_row_ids=draft.replay_eligible_row_ids,
        retained_rejected_row_ids=draft.retained_rejected_row_ids,
        manifest_sha256=digest,
    )

    if bundle.total_rows != len(bundle.rows) or (
        bundle.total_rows != bundle.accepted_rows + bundle.rejected_rows
    ):
        raise P3ExportContractError(
            "Bundle row accounting mismatch", contract_type="Postcondition"
        )
    if not verify_bundle_manifest_digest(bundle):
        raise P3ExportContractError(
            "Bundle manifest digest verification failed", contract_type="Postcondition"
        )
    return bundle


def _validate_benchmark_trial(
    trial: WarmStartBenchmarkTrialV1,
    row_by_id: dict[str, ExportRowV1],
) -> None:
    if not isinstance(trial, WarmStartBenchmarkTrialV1):
        raise TypeError(
            f"Expected WarmStartBenchmarkTrialV1, got {type(trial).__name__}"
        )
    for row_id in trial.training_row_ids:
        row = row_by_id.get(row_id)
        if row is None:
            raise P3ExportContractError(
                f"Trial {trial.trial_id!r} references unknown row_id {row_id!r}"
            )
        if not row.is_accepted:
            raise P3ExportContractError(
                f"Trial {trial.trial_id!r} references rejected row {row_id!r}"
            )
        if row.evidence_level not in _REPLAY_EVIDENCE_LEVELS:
            raise SyntheticLeakageError(
                f"Row {row_id!r} has non-replay evidence_level {row.evidence_level!r}"
            )
        if row.replay_receipt_sha256 is None:
            raise ReplayProvenanceError(
                f"Row {row_id!r} is missing replay_receipt_sha256"
            )
        _require_sha256(
            row.replay_receipt_sha256,
            "replay_receipt_sha256",
            error_cls=ReplayProvenanceError,
        )

    if trial.baseline_13777_delivery_error > trial.target_accuracy_tol:
        raise BenchmarkAccuracyMismatchError(
            f"Trial {trial.trial_id!r} baseline delivery error "
            f"{trial.baseline_13777_delivery_error} exceeds tol "
            f"{trial.target_accuracy_tol}"
        )
    if trial.warmstart_delivery_error > trial.target_accuracy_tol:
        raise BenchmarkAccuracyMismatchError(
            f"Trial {trial.trial_id!r} warmstart delivery error "
            f"{trial.warmstart_delivery_error} exceeds tol "
            f"{trial.target_accuracy_tol}"
        )


def evaluate_warmstart_benchmark(
    bundle: P3ExportBundleV1,
    trials: Sequence[WarmStartBenchmarkTrialV1],
    *,
    min_speedup: float = 1.0,
) -> WarmStartBenchmarkVerdictV1:
    """Evaluate #13777 warm-start simulator-call speedup at matched delivery accuracy."""
    if not isinstance(bundle, P3ExportBundleV1):
        raise TypeError("bundle must be a P3ExportBundleV1")
    if not verify_bundle_manifest_digest(bundle):
        raise P3ExportContractError("bundle manifest_sha256 failed verification")
    min_speedup_f = _require_f64(min_speedup, "min_speedup", allow_zero=False)
    if min_speedup_f < 1.0:
        raise P3ExportContractError(
            f"min_speedup must be >= 1.0 (no gate loosening), got {min_speedup_f!r}"
        )
    if isinstance(trials, (str, bytes)) or not isinstance(trials, Sequence):
        raise TypeError("trials must be a sequence of WarmStartBenchmarkTrialV1")
    if not trials:
        raise P3ExportContractError("trials must be non-empty")

    row_by_id = {r.row_id: r for r in bundle.rows}
    baseline_total = 0
    warmstart_total = 0
    trial_ids: list[str] = []

    seen_trial_ids: set[str] = set()
    for trial in trials:
        _validate_benchmark_trial(trial, row_by_id)
        if trial.trial_id in seen_trial_ids:
            raise P3ExportContractError(f"Duplicate trial_id {trial.trial_id!r}")
        seen_trial_ids.add(trial.trial_id)
        baseline_total += trial.baseline_13777_calls
        warmstart_total += trial.warmstart_calls
        trial_ids.append(trial.trial_id)

    speedup_ratio = _normalize_zero(float(baseline_total) / float(warmstart_total))
    gate_passed = speedup_ratio >= min_speedup_f

    draft = WarmStartBenchmarkVerdictV1(
        manifest_schema=MANIFEST_SCHEMA,
        bundle_manifest_sha256=bundle.manifest_sha256,
        min_speedup=min_speedup_f,
        baseline_total_calls=baseline_total,
        warmstart_total_calls=warmstart_total,
        speedup_ratio=speedup_ratio,
        speedup_gate_passed=gate_passed,
        trial_ids=tuple(trial_ids),
        verdict_sha256="",
    )
    digest = _canonical_json_sha256(_verdict_payload(draft))
    verdict = WarmStartBenchmarkVerdictV1(
        manifest_schema=draft.manifest_schema,
        bundle_manifest_sha256=draft.bundle_manifest_sha256,
        min_speedup=draft.min_speedup,
        baseline_total_calls=draft.baseline_total_calls,
        warmstart_total_calls=draft.warmstart_total_calls,
        speedup_ratio=draft.speedup_ratio,
        speedup_gate_passed=draft.speedup_gate_passed,
        trial_ids=draft.trial_ids,
        verdict_sha256=digest,
    )

    if verdict.speedup_ratio != (baseline_total / warmstart_total) or (
        verdict.speedup_gate_passed != (verdict.speedup_ratio >= min_speedup_f)
    ):
        raise P3ExportContractError(
            "Benchmark verdict accounting mismatch", contract_type="Postcondition"
        )
    if not verify_benchmark_verdict_digest(verdict):
        raise P3ExportContractError(
            "Benchmark verdict digest verification failed",
            contract_type="Postcondition",
        )
    return verdict
