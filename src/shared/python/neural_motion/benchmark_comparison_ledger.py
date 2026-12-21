"""Pinned paired benchmark comparison ledger for ML warm-start initializers (#13777).

Pure-Python/NumPy DbC ledger evaluating paired (canonical_driver, canonical_7iron)
mjx_benchmark_lbfgs60 submissions without training, corpus generation, or engine imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
import re
from types import MappingProxyType

import numpy as np

PINNED_LBFGS60_BASELINES_M: Mapping[str, float] = MappingProxyType(
    {"canonical_driver": 0.0408, "canonical_7iron": 0.0426}
)
G1_GATE_CEILING_M: float = 0.0250
#: Relative band within which a paired cold L-BFGS-60 re-run must reproduce the
#: pinned baseline; outside it the submission is not the pinned benchmark.
COLD_ARM_PINNED_REL_TOL: float = 0.05
LBFGS60_MAX_ITERS: int = 60
EMPTY_SHA256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_CANONICAL_CLUB_ORDER: tuple[str, str] = ("canonical_driver", "canonical_7iron")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_VERSION = "1.0.0"
_NEXT_BLOCKED_SLICE = "ml_ws_10_13787_blocked_on_13758"
#: Largest integer magnitude a float64 represents exactly; larger integer knots
#: would collide in the ``<f8`` digest.
_MAX_EXACT_INT = 2**53
#: Rejection reasons from submission flags that a sealed row does not carry, in
#: the order the evaluator emits them (they always precede the metric reasons).
_FLAG_REASONS: tuple[str, ...] = (
    "non_native_replay_engine",
    "native_replay_unverified",
    "rk4_anchor_unverified",
    "ood_flagged",
    "warm_not_converged",
)


class BenchmarkLedgerContractError(ValueError):
    """Raised when a paired benchmark ledger submission violates DbC preconditions."""


class BlockedPre13758ArtifactError(BenchmarkLedgerContractError):
    """Raised when training, corpus generation, or non-stub models run pre-#13758."""


@dataclass(frozen=True, slots=True)
class ClubBenchmarkSubmissionV1:
    """Single-club benchmark submission for paired L-BFGS-60 evaluation."""

    club_id: str
    model_kind: str
    proposal_only: bool
    training_invoked: bool
    corpus_generation_invoked: bool
    hand_fix_13758_merged: bool
    replay_engine: str
    native_replay_verified: bool
    rk4_anchor_verified: bool
    ood_flagged: bool
    warm_converged: bool
    warm_native_rmse_m: float
    cold_native_rmse_m: float
    surrogate_rms_m: float
    warm_lbfgs_iters: int
    cold_lbfgs_iters: int
    warm_wall_time_s: float
    cold_wall_time_s: float
    stub_proposal_sha256: str


@dataclass(frozen=True, slots=True)
class ClubComparisonRowV1:
    """Evaluated comparison row for one canonical club."""

    club_id: str
    pinned_baseline_m: float
    warm_native_rmse_m: float
    cold_native_rmse_m: float
    delta_vs_pinned_baseline_m: float
    delta_vs_cold_arm_m: float
    g1_margin_m: float
    iter_reduction: int
    speedup_ratio: float
    club_r05_promoted: bool
    rejection_reasons: tuple[str, ...]
    stub_proposal_sha256: str


@dataclass(frozen=True, slots=True)
class WarmStartBenchmarkLedgerV1:
    """Sealed paired benchmark comparison ledger across canonical_driver and canonical_7iron."""

    schema_version: str
    rows: tuple[ClubComparisonRowV1, ...]
    batch_r05_promoted: bool
    batch_status: str
    next_blocked_slice: str
    ledger_sha256: str


def _normalize_neg_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_clean_f64(
    value: object, name: str, *, strictly_positive: bool = False
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, got bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        coerced = float(value)
    except OverflowError as exc:
        raise BenchmarkLedgerContractError(f"{name} outside float64 range") from exc
    if not math.isfinite(coerced):
        raise ValueError(f"{name} must be finite, got {coerced!r}")
    if (strictly_positive and coerced <= 0.0) or (
        not strictly_positive and coerced < 0.0
    ):
        raise ValueError(f"{name} out of range: {coerced!r}")
    return _normalize_neg_zero(coerced)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_bounded_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an int, got bool")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    coerced = int(value)
    if coerced < 1 or coerced > LBFGS60_MAX_ITERS:
        raise BenchmarkLedgerContractError(
            f"{name} must be in [1, {LBFGS60_MAX_ITERS}], got {coerced}"
        )
    return coerced


def _require_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise BenchmarkLedgerContractError(
            f"{name} must be a str, got {type(value).__name__}"
        )
    return value


def _metric_reasons(
    warm_rmse: float, cold_rmse: float, pinned: float, iter_reduction: int
) -> tuple[str, ...]:
    """Rejection reasons recomputable from a row's own metrics, in emitted order."""
    checks = (
        (warm_rmse <= G1_GATE_CEILING_M, "g1_ceiling_exceeded"),
        (warm_rmse < pinned, "did_not_beat_pinned_baseline"),
        (iter_reduction >= 0, "lbfgs_iter_regression"),
        (warm_rmse <= cold_rmse, "warm_rmse_regression_vs_cold_arm"),
        (
            abs(cold_rmse - pinned) <= COLD_ARM_PINNED_REL_TOL * pinned,
            "cold_arm_off_pinned_baseline",
        ),
    )
    return tuple(msg for ok, msg in checks if not ok)


def _derived_deltas(
    warm_rmse: float, cold_rmse: float, pinned: float
) -> tuple[float, float, float]:
    """(delta vs pinned baseline, delta vs cold arm, G1 margin), -0.0 normalised."""
    return (
        _normalize_neg_zero(warm_rmse - pinned),
        _normalize_neg_zero(warm_rmse - cold_rmse),
        _normalize_neg_zero(G1_GATE_CEILING_M - warm_rmse),
    )


def _clean_json_obj(obj: object) -> object:
    if isinstance(obj, float):
        return _normalize_neg_zero(obj)
    if isinstance(obj, dict):
        return {k: _clean_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json_obj(v) for v in obj]
    return obj


def _ledger_digest(ledger_fields: dict[str, object]) -> str:
    encoded = json.dumps(
        _clean_json_obj(ledger_fields),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_stub_knot_proposal(knot_times_s: np.ndarray, qpos_knots: np.ndarray) -> str:
    """Compute canonical little-endian IEEE-754 float64 SHA-256 for stub knot proposals."""
    t_arr, q_arr = knot_times_s, qpos_knots
    if not (isinstance(t_arr, np.ndarray) and isinstance(q_arr, np.ndarray)):
        raise TypeError("knot_times_s and qpos_knots must be numpy.ndarray")
    if t_arr.dtype == np.bool_ or q_arr.dtype == np.bool_:
        raise TypeError("knot_times_s and qpos_knots must not be boolean")
    if np.issubdtype(t_arr.dtype, np.complexfloating) or np.issubdtype(
        q_arr.dtype, np.complexfloating
    ):
        raise TypeError("knot_times_s and qpos_knots must be real, not complex")
    if not (
        np.issubdtype(t_arr.dtype, np.number) and np.issubdtype(q_arr.dtype, np.number)
    ):
        raise TypeError("knot_times_s and qpos_knots must be numeric")
    for arr in (t_arr, q_arr):
        if np.issubdtype(arr.dtype, np.integer) and bool(
            np.any(arr > _MAX_EXACT_INT) or np.any(arr < -_MAX_EXACT_INT)
        ):
            raise ValueError("integer knots must satisfy |x| <= 2**53 (float64-exact)")
    if t_arr.ndim != 1 or t_arr.shape[0] < 2:
        raise ValueError("knot_times_s must be 1D with length >= 2")
    if q_arr.ndim != 2 or q_arr.shape[0] != t_arr.shape[0] or q_arr.shape[1] < 1:
        raise ValueError("qpos_knots must be 2D (N, nq) matching knot_times_s")

    t_f64 = np.array(t_arr, dtype=np.float64, copy=True)
    q_f64 = np.array(q_arr, dtype=np.float64, copy=True)
    if not (np.all(np.isfinite(t_f64)) and np.all(np.isfinite(q_f64))):
        raise ValueError("knot_times_s and qpos_knots must be finite")
    if not np.all(np.diff(t_f64) > 0.0):
        raise ValueError("knot_times_s must be strictly increasing")

    t_le = np.ascontiguousarray(np.where(t_f64 == 0.0, 0.0, t_f64), dtype="<f8")
    q_le = np.ascontiguousarray(np.where(q_f64 == 0.0, 0.0, q_f64), dtype="<f8")
    hdr = f"t:{t_le.shape[0]};q:{q_le.shape[0]}x{q_le.shape[1]};".encode("ascii")
    return hashlib.sha256(hdr + t_le.tobytes() + q_le.tobytes()).hexdigest()


def _evaluate_single_submission(sub: ClubBenchmarkSubmissionV1) -> ClubComparisonRowV1:
    sha = sub.stub_proposal_sha256
    if not isinstance(sha, str) or not _SHA256_RE.match(sha) or sha == EMPTY_SHA256:
        raise BenchmarkLedgerContractError("invalid or empty stub_proposal_sha256")

    warm_rmse = _require_clean_f64(sub.warm_native_rmse_m, "warm_native_rmse_m")
    cold_rmse = _require_clean_f64(sub.cold_native_rmse_m, "cold_native_rmse_m")
    _require_clean_f64(sub.surrogate_rms_m, "surrogate_rms_m")
    warm_wall = _require_clean_f64(
        sub.warm_wall_time_s, "warm_wall_time_s", strictly_positive=True
    )
    cold_wall = _require_clean_f64(
        sub.cold_wall_time_s, "cold_wall_time_s", strictly_positive=True
    )
    warm_iters = _require_bounded_int(sub.warm_lbfgs_iters, "warm_lbfgs_iters")
    cold_iters = _require_bounded_int(sub.cold_lbfgs_iters, "cold_lbfgs_iters")
    proposal_only = _require_bool(sub.proposal_only, "proposal_only")
    training_invoked = _require_bool(sub.training_invoked, "training_invoked")
    corpus_invoked = _require_bool(
        sub.corpus_generation_invoked, "corpus_generation_invoked"
    )
    hand_fix_merged = _require_bool(sub.hand_fix_13758_merged, "hand_fix_13758_merged")
    native_verified = _require_bool(
        sub.native_replay_verified, "native_replay_verified"
    )
    rk4_verified = _require_bool(sub.rk4_anchor_verified, "rk4_anchor_verified")
    ood_flagged = _require_bool(sub.ood_flagged, "ood_flagged")
    warm_converged = _require_bool(sub.warm_converged, "warm_converged")
    model_kind = _require_str(sub.model_kind, "model_kind")
    replay_engine = _require_str(sub.replay_engine, "replay_engine")

    if training_invoked or corpus_invoked:
        raise BlockedPre13758ArtifactError("training/corpus_generation must be False")
    if not hand_fix_merged and (
        model_kind != "stub_deterministic" or not proposal_only
    ):
        raise BlockedPre13758ArtifactError("pre-#13758 requires stub_deterministic")

    pinned = PINNED_LBFGS60_BASELINES_M[sub.club_id]
    iter_reduction = cold_iters - warm_iters
    flags = (
        replay_engine == "mujoco_native_full_body",
        native_verified,
        rk4_verified,
        not ood_flagged,
        warm_converged,
    )
    reasons = tuple(
        msg for ok, msg in zip(flags, _FLAG_REASONS, strict=True) if not ok
    ) + _metric_reasons(warm_rmse, cold_rmse, pinned, iter_reduction)
    derived = (
        *_derived_deltas(warm_rmse, cold_rmse, pinned),
        _normalize_neg_zero(cold_wall / warm_wall),
    )
    if not all(math.isfinite(value) for value in derived):
        raise BenchmarkLedgerContractError("derived comparison values must be finite")
    return ClubComparisonRowV1(
        club_id=sub.club_id,
        pinned_baseline_m=pinned,
        warm_native_rmse_m=warm_rmse,
        cold_native_rmse_m=cold_rmse,
        delta_vs_pinned_baseline_m=derived[0],
        delta_vs_cold_arm_m=derived[1],
        g1_margin_m=derived[2],
        iter_reduction=iter_reduction,
        speedup_ratio=derived[3],
        club_r05_promoted=not reasons,
        rejection_reasons=reasons,
        stub_proposal_sha256=sha,
    )


def evaluate_lbfgs60_comparison_ledger(
    submissions: Sequence[ClubBenchmarkSubmissionV1],
) -> WarmStartBenchmarkLedgerV1:
    """Evaluate paired canonical_driver and canonical_7iron submissions into a sealed ledger."""
    if not isinstance(submissions, (list, tuple)):
        raise BenchmarkLedgerContractError(
            f"submissions must be a list or tuple, got {type(submissions).__name__}"
        )
    if len(submissions) != 2:
        raise BenchmarkLedgerContractError(f"expected 2 clubs, got {len(submissions)}")
    by_club: dict[str, ClubBenchmarkSubmissionV1] = {}
    for sub in submissions:
        if not isinstance(sub, ClubBenchmarkSubmissionV1):
            raise BenchmarkLedgerContractError(
                f"submission must be ClubBenchmarkSubmissionV1, got {type(sub).__name__}"
            )
        if not isinstance(sub.club_id, str):
            raise BenchmarkLedgerContractError(
                f"club_id must be a str, got {type(sub.club_id).__name__}"
            )
        if sub.club_id not in PINNED_LBFGS60_BASELINES_M or sub.club_id in by_club:
            raise BenchmarkLedgerContractError(f"bad club_id: {sub.club_id!r}")
        by_club[sub.club_id] = sub

    rows = tuple(_evaluate_single_submission(by_club[c]) for c in _CANONICAL_CLUB_ORDER)
    batch_promoted = all(row.club_r05_promoted for row in rows)
    batch_status = "promoted_r05_paired" if batch_promoted else "rejected_paired_gate"
    payload: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "rows": [asdict(r) for r in rows],
        "batch_r05_promoted": batch_promoted,
        "batch_status": batch_status,
        "next_blocked_slice": _NEXT_BLOCKED_SLICE,
    }
    ledger = WarmStartBenchmarkLedgerV1(
        schema_version=_SCHEMA_VERSION,
        rows=rows,
        batch_r05_promoted=batch_promoted,
        batch_status=batch_status,
        next_blocked_slice=_NEXT_BLOCKED_SLICE,
        ledger_sha256=_ledger_digest(payload),
    )
    if (
        tuple(r.club_id for r in ledger.rows) != _CANONICAL_CLUB_ORDER
        or ledger.batch_r05_promoted != all(r.club_r05_promoted for r in ledger.rows)
        or not verify_benchmark_ledger_digest(ledger)
    ):
        raise AssertionError("postcondition failed")
    return ledger


def _row_consistent(row: object, club_id: str) -> bool:
    """Recompute everything a sealed row carries from its own metrics."""
    if not isinstance(row, ClubComparisonRowV1) or row.club_id != club_id:
        return False
    pinned = PINNED_LBFGS60_BASELINES_M[club_id]
    if type(row.pinned_baseline_m) is not float or row.pinned_baseline_m != pinned:
        return False
    warm = _require_clean_f64(row.warm_native_rmse_m, "warm_native_rmse_m")
    cold = _require_clean_f64(row.cold_native_rmse_m, "cold_native_rmse_m")
    speedup = _require_clean_f64(
        row.speedup_ratio, "speedup_ratio", strictly_positive=True
    )
    iters = row.iter_reduction
    if type(iters) is not int or abs(iters) > LBFGS60_MAX_ITERS - 1:
        return False
    sealed = (row.delta_vs_pinned_baseline_m, row.delta_vs_cold_arm_m, row.g1_margin_m)
    if sealed != _derived_deltas(warm, cold, pinned) or speedup != row.speedup_ratio:
        return False
    sha = row.stub_proposal_sha256
    if not isinstance(sha, str) or not _SHA256_RE.match(sha) or sha == EMPTY_SHA256:
        return False
    reasons = row.rejection_reasons
    if not isinstance(reasons, tuple) or not all(type(r) is str for r in reasons):
        return False
    metric = _metric_reasons(warm, cold, pinned, iters)
    n_flag = len(reasons) - len(metric)
    flag_part = reasons[: max(n_flag, 0)]
    expected_flags = tuple(r for r in _FLAG_REASONS if r in flag_part)
    return (
        n_flag >= 0
        and reasons[n_flag:] == metric
        and flag_part == expected_flags
        and row.club_r05_promoted is (not reasons)
    )


def _ledger_consistent(ledger: WarmStartBenchmarkLedgerV1) -> bool:
    """Re-check every invariant the evaluator establishes (fail closed)."""
    rows = ledger.rows
    if (
        ledger.schema_version != _SCHEMA_VERSION
        or ledger.next_blocked_slice != _NEXT_BLOCKED_SLICE
        or not isinstance(rows, tuple)
        or len(rows) != len(_CANONICAL_CLUB_ORDER)
    ):
        return False
    if not all(
        _row_consistent(r, c) for r, c in zip(rows, _CANONICAL_CLUB_ORDER, strict=True)
    ):
        return False
    promoted = all(r.club_r05_promoted for r in rows)
    status = "promoted_r05_paired" if promoted else "rejected_paired_gate"
    return ledger.batch_r05_promoted is promoted and ledger.batch_status == status


def verify_benchmark_ledger_digest(ledger: WarmStartBenchmarkLedgerV1) -> bool:
    """Verify the canonical SHA-256 seal and every recomputable ledger invariant.

    The seal is unkeyed, so a matching digest alone proves nothing: the verifier
    also recomputes the club set and order, the pinned baselines, every derived
    delta, each row's metric rejection reasons and promotion flag, and the batch
    verdict. Returns ``False`` for any forged, inconsistent or unserialisable
    ledger; raises ``BenchmarkLedgerContractError`` only for a non-ledger.

    Limitation: a row does not carry the submission flags behind the
    ``_FLAG_REASONS`` (replay engine, native/RK4 verification, OOD, convergence),
    so those reasons are only checked for order and membership, not recomputed.
    """
    if not isinstance(ledger, WarmStartBenchmarkLedgerV1):
        raise BenchmarkLedgerContractError(
            f"ledger must be WarmStartBenchmarkLedgerV1, got {type(ledger).__name__}"
        )
    sha = ledger.ledger_sha256
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        return False
    try:
        if not _ledger_consistent(ledger):
            return False
        payload = asdict(ledger)
        payload.pop("ledger_sha256", None)
        digest = _ledger_digest(payload)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return hmac.compare_digest(digest, sha)


def verify_benchmark_ledger_against_submissions(
    ledger: WarmStartBenchmarkLedgerV1,
    submissions: Sequence[ClubBenchmarkSubmissionV1],
) -> bool:
    """Recompute the ledger from its submissions and require exact equality.

    The seal-only verifier cannot recompute the submission-flag rejection
    reasons (replay engine, native/RK4 verification, OOD, convergence), so a
    resealed ledger that drops a flag reason still looks internally
    consistent. This verifier closes that gap (#13777): it re-evaluates the
    paired submissions through :func:`evaluate_lbfgs60_comparison_ledger`
    and requires the recomputed ledger — rows, batch verdict, and seal — to
    equal the presented ledger exactly.

    Returns ``False`` for any mismatch or invalid submission set (wrong
    types, bools, NaN/inf, out-of-range values, wrong club set); raises
    ``BenchmarkLedgerContractError`` only for a non-ledger first argument.
    """
    if not isinstance(ledger, WarmStartBenchmarkLedgerV1):
        raise BenchmarkLedgerContractError(
            f"ledger must be WarmStartBenchmarkLedgerV1, got {type(ledger).__name__}"
        )
    try:
        if not verify_benchmark_ledger_digest(ledger):
            return False
        recomputed = evaluate_lbfgs60_comparison_ledger(submissions)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return recomputed == ledger
