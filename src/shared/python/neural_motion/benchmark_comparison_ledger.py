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

    if training_invoked or corpus_invoked:
        raise BlockedPre13758ArtifactError("training/corpus_generation must be False")
    if not hand_fix_merged and (
        sub.model_kind != "stub_deterministic" or not proposal_only
    ):
        raise BlockedPre13758ArtifactError("pre-#13758 requires stub_deterministic")

    pinned = PINNED_LBFGS60_BASELINES_M[sub.club_id]
    checks = (
        (sub.replay_engine == "mujoco_native_full_body", "non_native_replay_engine"),
        (native_verified, "native_replay_unverified"),
        (rk4_verified, "rk4_anchor_unverified"),
        (not ood_flagged, "ood_flagged"),
        (warm_converged, "warm_not_converged"),
        (warm_rmse <= G1_GATE_CEILING_M, "g1_ceiling_exceeded"),
        (warm_rmse < pinned, "did_not_beat_pinned_baseline"),
        (warm_iters <= cold_iters, "lbfgs_iter_regression"),
        (warm_rmse <= cold_rmse, "warm_rmse_regression_vs_cold_arm"),
        (
            abs(cold_rmse - pinned) <= COLD_ARM_PINNED_REL_TOL * pinned,
            "cold_arm_off_pinned_baseline",
        ),
    )
    reasons = tuple(msg for ok, msg in checks if not ok)
    derived = (
        _normalize_neg_zero(warm_rmse - pinned),
        _normalize_neg_zero(warm_rmse - cold_rmse),
        _normalize_neg_zero(G1_GATE_CEILING_M - warm_rmse),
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
        iter_reduction=cold_iters - warm_iters,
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


def verify_benchmark_ledger_digest(ledger: WarmStartBenchmarkLedgerV1) -> bool:
    """Verify RFC-8259 canonical SHA-256 digest of a WarmStartBenchmarkLedgerV1."""
    if not isinstance(ledger, WarmStartBenchmarkLedgerV1):
        raise BenchmarkLedgerContractError(
            f"ledger must be WarmStartBenchmarkLedgerV1, got {type(ledger).__name__}"
        )
    sha = ledger.ledger_sha256
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        return False
    payload = asdict(ledger)
    payload.pop("ledger_sha256", None)
    return hmac.compare_digest(_ledger_digest(payload), sha)
