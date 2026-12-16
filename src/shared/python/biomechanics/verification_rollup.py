"""Cross-run rollup gate for the MuJoCo verification Runs 1-5 (#16735).

Each run emits one receipt: a z-up, SI, float64 envelope carrying the run's
``angular_speed_schema`` and ``energy_transfer_schema`` records from the
merged #16739 Two-Schema Reporting Standard
(:mod:`src.shared.python.biomechanics.two_schema_reporting`), sealed with a
canonical SHA-256. :func:`evaluate_verification_rollup` admits a set of
receipts only when it is an exact bijection onto ``run1``..``run5``, every run
passed, every record satisfies the Two-Schema contract (including target
energy-balance closure) and every digest recomputes. Its report is sealed with
an order-independent digest.

All guards are explicit ``raise`` statements, so they stay active under
``python -O`` and under any contract level. The module imports no engine SDK.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    ENERGY_TRANSFER_SCHEMA_ID,
    TwoSchemaContractError,
    validate_record,
)
from src.shared.python.contracts import ContractViolationError
from src.shared.python.core.physics_constants import GRAVITY_M_S2

__all__ = [
    "EMPTY_SHA256",
    "EXPECTED_RUN_IDS",
    "ROLLUP_SCHEMA_VERSION",
    "ReceiptDigestError",
    "RollupCompletenessError",
    "RollupHygieneError",
    "RunReceiptSummaryV1",
    "TwoSchemaInvariantError",
    "VerificationRollupError",
    "VerificationRollupReportV1",
    "compute_receipt_sha256",
    "evaluate_verification_rollup",
    "validate_run_receipt",
    "verify_rollup_report_digest",
]

ROLLUP_SCHEMA_VERSION: Final[str] = "mujoco-verification-rollup/v1"
EXPECTED_RUN_IDS: Final[tuple[str, ...]] = ("run1", "run2", "run3", "run4", "run5")
EMPTY_SHA256: Final[str] = hashlib.sha256(b"").hexdigest()
DIGEST_KEY: Final[str] = "canonical_sha256"
GRAVITY_TOL_M_S2: Final[float] = 1.0e-12
_GRAVITY: Final[tuple[float, float, float]] = (0.0, 0.0, -float(GRAVITY_M_S2))
_ENVELOPE_TEXT: Final[dict[str, str]] = {
    "frame_id": "z_up_rh",
    "units": "SI",
    "dtype": "float64",
}
_SCHEMA_KEYS: Final[dict[str, str]] = {
    "angular_speed": ANGULAR_SPEED_SCHEMA_ID,
    "energy_transfer": ENERGY_TRANSFER_SCHEMA_ID,
}
_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset(
    {"run_id", "issue_ref", "passed", "gravity_m_s2", DIGEST_KEY, *_ENVELOPE_TEXT}
)
_SHA_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")


class VerificationRollupError(ContractViolationError):
    """Base class: a receipt set violates the #16735 rollup contract."""

    def __init__(self, message: str) -> None:
        super().__init__("precondition", message)


class RollupHygieneError(VerificationRollupError):
    """Envelope type, frame, unit, dtype or gravity violation."""


class RollupCompletenessError(VerificationRollupError):
    """Missing, duplicate, unknown or failed run."""


class TwoSchemaInvariantError(VerificationRollupError):
    """An embedded #16739 record is missing or violates its schema."""


class ReceiptDigestError(VerificationRollupError):
    """A receipt digest is malformed, empty or does not recompute."""


@dataclass(frozen=True, slots=True)
class RunReceiptSummaryV1:
    """Validated per-run facts carried into the rollup report."""

    run_id: str
    issue_ref: int
    peak_angular_speed_rad_s: float
    energy_residual_j: float
    canonical_sha256: str


@dataclass(frozen=True, slots=True)
class VerificationRollupReportV1:
    """Sealed rollup of all five runs, ordered by ``EXPECTED_RUN_IDS``."""

    schema_version: str
    verified_run_ids: tuple[str, ...]
    run_summaries: tuple[RunReceiptSummaryV1, ...]
    all_passed: bool
    max_energy_residual_j: float
    max_peak_angular_speed_rad_s: float
    rollup_sha256: str

    def unsealed_payload(self) -> dict[str, Any]:
        """Return the report as a JSON-ready mapping without its digest."""
        payload = asdict(self)
        del payload["rollup_sha256"]
        return payload

    def to_canonical_json(self) -> str:
        """Return the full sealed report as canonical JSON."""
        return _canonical_json(
            {**self.unsealed_payload(), "rollup_sha256": self.rollup_sha256}
        )


def _normalize(value: object, path: str) -> object:
    """Return ``value`` as canonical JSON data (-0.0 -> 0.0, finite only)."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ReceiptDigestError(f"{path}: non-finite value {number!r}")
        return 0.0 if number == 0.0 else number
    if isinstance(value, Mapping):
        return {_key(k, path): _normalize(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v, f"{path}[{i}]") for i, v in enumerate(value)]
    raise ReceiptDigestError(f"{path}: unsupported type {type(value).__name__}")


def _key(key: object, path: str) -> str:
    if not isinstance(key, str):
        raise ReceiptDigestError(f"{path}: non-string key {key!r}")
    return key


def _canonical_json(payload: Mapping[str, object]) -> str:
    normalized = _normalize(payload, "$")
    return json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _sha256(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_receipt_sha256(payload: Mapping[str, object]) -> str:
    """Return the canonical digest of ``payload`` excluding ``canonical_sha256``.

    Postcondition: 64 lowercase hex characters, independent of key order and
    of the sign of zero.
    """
    if not isinstance(payload, Mapping):
        raise ReceiptDigestError(f"mapping expected, got {type(payload).__name__}")
    return _sha256({k: v for k, v in payload.items() if k != DIGEST_KEY})


def _finite(raw: object, name: str) -> float:
    """Return ``raw`` as a finite float64, rejecting bools before coercion."""
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, np.number)
    ):
        raise RollupHygieneError(f"{name}: real number expected, got {raw!r}")
    number = float(np.float64(raw))
    if not math.isfinite(number):
        raise RollupHygieneError(f"{name}: must be finite, got {number!r}")
    return number


def _check_gravity(raw: object) -> None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise RollupHygieneError(f"gravity_m_s2: 3-vector expected, got {raw!r}")
    vector = [_finite(v, f"gravity_m_s2[{i}]") for i, v in enumerate(raw)]
    if not np.allclose(vector, _GRAVITY, rtol=0.0, atol=GRAVITY_TOL_M_S2):
        raise RollupHygieneError(f"gravity_m_s2: {vector} is not z-up {_GRAVITY}")


def _check_envelope(payload: Mapping[str, object]) -> None:
    """Envelope preconditions: closed key set, types, frame, units, gravity."""
    unknown = set(payload) - _ENVELOPE_KEYS - set(_SCHEMA_KEYS)
    missing = _ENVELOPE_KEYS - set(payload)
    if unknown or missing:
        raise RollupHygieneError(
            f"envelope keys: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    if not isinstance(payload["run_id"], str):
        raise RollupHygieneError(f"run_id: str expected, got {payload['run_id']!r}")
    ref = payload["issue_ref"]
    if isinstance(ref, bool) or not isinstance(ref, int) or ref <= 0:
        raise RollupHygieneError(f"issue_ref: positive int expected, got {ref!r}")
    if not isinstance(payload["passed"], bool):
        raise RollupHygieneError(f"passed: bool expected, got {payload['passed']!r}")
    for name, expected in _ENVELOPE_TEXT.items():
        if payload[name] != expected:
            raise RollupHygieneError(
                f"{name}: expected {expected!r}, got {payload[name]!r}"
            )
    _check_gravity(payload["gravity_m_s2"])


def _validated_schemas(payload: Mapping[str, object]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, schema_id in _SCHEMA_KEYS.items():
        if key not in payload:
            raise TwoSchemaInvariantError(f"{key}: {schema_id} record missing")
        try:
            out[key] = validate_record(schema_id, payload[key])  # type: ignore[arg-type]
        except TwoSchemaContractError as exc:
            raise TwoSchemaInvariantError(f"{key}: {exc}") from exc
    return out


def _check_digest(payload: Mapping[str, object]) -> str:
    claimed = payload[DIGEST_KEY]
    if not isinstance(claimed, str) or not _SHA_RE.fullmatch(claimed):
        raise ReceiptDigestError(
            f"{DIGEST_KEY}: 64 lowercase hex expected, got {claimed!r}"
        )
    if claimed == EMPTY_SHA256:
        raise ReceiptDigestError(f"{DIGEST_KEY}: digest of empty input")
    actual = compute_receipt_sha256(payload)
    if claimed != actual:
        raise ReceiptDigestError(
            f"{payload['run_id']}: digest {claimed} != recomputed {actual}"
        )
    return claimed


def validate_run_receipt(payload: Mapping[str, object]) -> RunReceiptSummaryV1:
    """Validate one receipt: envelope, then Two-Schema records, then digest.

    Hygiene runs first so bool/NaN/frame violations fail with
    :class:`RollupHygieneError` rather than surfacing from JSON encoding.
    """
    if not isinstance(payload, Mapping):
        raise RollupHygieneError(
            f"receipt: mapping expected, got {type(payload).__name__}"
        )
    _check_envelope(payload)
    records = _validated_schemas(payload)
    digest = _check_digest(payload)
    ledger = records["energy_transfer"]
    delivered = ledger["interface_work_j"] + ledger["external_work_on_target_j"]
    residual = abs(ledger["target_energy_change_j"] - delivered)
    return RunReceiptSummaryV1(
        run_id=str(payload["run_id"]),
        issue_ref=int(payload["issue_ref"]),  # type: ignore[call-overload]
        peak_angular_speed_rad_s=abs(records["angular_speed"]["peak_value_rad_s"]),
        energy_residual_j=residual + 0.0,
        canonical_sha256=digest,
    )


def _check_completeness(receipts: Sequence[Mapping[str, object]]) -> None:
    run_ids = [r["run_id"] for r in receipts]
    if sorted(run_ids) != sorted(EXPECTED_RUN_IDS):  # type: ignore[type-var]
        raise RollupCompletenessError(
            f"run ids {run_ids} are not a bijection onto {EXPECTED_RUN_IDS}"
        )
    failed = sorted(str(r["run_id"]) for r in receipts if r["passed"] is not True)
    if failed:
        raise RollupCompletenessError(f"runs did not pass: {failed}")


def evaluate_verification_rollup(
    receipts: Sequence[Mapping[str, object]],
) -> VerificationRollupReportV1:
    """Return the sealed rollup of exactly one passing receipt per run.

    Postconditions: ``verified_run_ids == EXPECTED_RUN_IDS``, ``all_passed``,
    the report digest is independent of input order and
    :func:`verify_rollup_report_digest` holds. Inputs are never mutated.
    """
    if isinstance(receipts, (str, bytes)) or not isinstance(receipts, Sequence):
        raise RollupHygieneError(
            f"receipts: sequence expected, got {type(receipts).__name__}"
        )
    summaries = {s.run_id: s for s in (validate_run_receipt(r) for r in receipts)}
    _check_completeness(receipts)
    ordered = tuple(summaries[run_id] for run_id in EXPECTED_RUN_IDS)
    draft = VerificationRollupReportV1(
        schema_version=ROLLUP_SCHEMA_VERSION,
        verified_run_ids=EXPECTED_RUN_IDS,
        run_summaries=ordered,
        all_passed=True,
        max_energy_residual_j=max(s.energy_residual_j for s in ordered),
        max_peak_angular_speed_rad_s=max(s.peak_angular_speed_rad_s for s in ordered),
        rollup_sha256="",
    )
    sealed = VerificationRollupReportV1(
        **{**_fields(draft), "rollup_sha256": _sha256(draft.unsealed_payload())}
    )
    if not verify_rollup_report_digest(sealed):
        raise VerificationRollupError("postcondition: rollup digest does not recompute")
    return sealed


def _fields(report: VerificationRollupReportV1) -> dict[str, Any]:
    return {name: getattr(report, name) for name in report.__dataclass_fields__}


def verify_rollup_report_digest(report: VerificationRollupReportV1) -> bool:
    """Return whether ``report.rollup_sha256`` recomputes from its contents."""
    if not isinstance(report, VerificationRollupReportV1):
        raise RollupHygieneError(
            f"report: VerificationRollupReportV1 expected, got {type(report).__name__}"
        )
    expected = _sha256(report.unsealed_payload())
    return report.rollup_sha256 == expected and expected != EMPTY_SHA256
