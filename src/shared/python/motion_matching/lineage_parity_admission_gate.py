"""Lineage-bound cross-engine parity and #10350 negative-control admission gate.

Rejections are deliberately split in two: ``LineageAdmissionContractError`` (a
``ValueError``) for a violated numeric, lineage or context invariant, and a
plain ``TypeError`` for a wrong argument *type* at a boundary. A caller that
wants every rejection must catch both, e.g.
``except (TypeError, LineageAdmissionContractError)``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from src.shared.python.contracts import ContractViolationError

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_SHA_RE = re.compile(r"\A[0-9a-f]{64}\Z")
CANDIDATE_ENGINES = frozenset({"drake", "pinocchio", "opensim", "myosuite", "simscape"})

# Single source of truth for the non-widening ceilings. Lookups are keyed by
# policy field name, so adding or reordering a field can never silently shift a
# ceiling onto a different metric.
CANONICAL_CEILINGS: Final[Mapping[str, float]] = MappingProxyType(
    {
        "max_q_pairwise_rms_rad": 2.0e-3,
        "max_q_pairwise_inf_rad": 5.0e-3,
        "max_pos_pairwise_rms_m": 1.0e-4,
        "max_terminal_pos_rms_m": 1.5e-4,
        "max_torque_rel_err": 1.0e-3,
        "max_target_rmse_diff_rad": 1.0e-4,
        "max_timestamp_skew_s": 1.0e-12,
    }
)

# Maps each receipt metric onto the policy ceiling that bounds it.
_RECEIPT_METRIC_CEILINGS: Final[tuple[tuple[str, str], ...]] = (
    ("q_pairwise_rms_rad", "max_q_pairwise_rms_rad"),
    ("q_pairwise_max_rad", "max_q_pairwise_inf_rad"),
    ("pos_pairwise_rms_m", "max_pos_pairwise_rms_m"),
    ("terminal_pos_rms_m", "max_terminal_pos_rms_m"),
    ("max_torque_rel_err", "max_torque_rel_err"),
)


class LineageAdmissionContractError(ContractViolationError, ValueError):
    """Contract violation in lineage parity admission gate."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("PRE/INV", message, value)


class LineageAdmissionContextError(LineageAdmissionContractError):
    """Invalid engine, coordinate frame, units, or trajectory alignment context."""


class AdmissionToleranceWideningError(LineageAdmissionContractError):
    """Policy threshold exceeds canonical non-widening ceiling."""


def _req_num(
    v: Any, name: str, *, is_int: bool = False, min_v: float = 0.0, pos: bool = False
) -> Any:
    if (
        isinstance(v, (bool, np.bool_, complex))
        or (is_int and not isinstance(v, (int, np.integer)))
        or (not is_int and not isinstance(v, (int, float, np.integer, np.floating)))
    ):
        raise TypeError(f"{name} invalid type")
    try:
        out = int(v) if is_int else float(v)
        finite = math.isfinite(out)
    except OverflowError as exc:
        raise LineageAdmissionContractError(f"{name} outside float64 range", v) from exc
    if not finite or (pos and out <= 0.0) or (not pos and out < min_v):
        raise LineageAdmissionContractError(f"{name} out of range", out)
    return out if is_int else (0.0 if out == 0.0 else out)


def _req_sha(v: Any, name: str) -> str:
    if (
        not isinstance(v, str)
        or not _SHA_RE.match(v)
        or hmac.compare_digest(v, EMPTY_SHA256)
    ):
        raise LineageAdmissionContractError(f"{name} invalid sha256", v)
    return v


def _freeze(arr: Any, name: str, ndim: int) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "fiu":
        raise TypeError(
            f"{name} must be a real numeric ndarray (not bool, complex or object)"
        )
    if arr.ndim != ndim or arr.size == 0:
        raise LineageAdmissionContractError(f"{name} bad shape", arr.shape)
    if arr.dtype.kind in "iu" and arr.size:
        too_big = (
            bool(np.max(arr) > 2**53)
            if arr.dtype.kind == "u"
            else bool(np.max(arr) > 2**53 or np.min(arr) < -(2**53))
        )
        if too_big:
            raise LineageAdmissionContractError(
                f"{name} integer magnitude exceeds 2**53 for lossless float64"
            )
    out = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise LineageAdmissionContractError(f"{name} non-finite")
    out.flags.writeable = False
    return out


@dataclass(frozen=True, slots=True)
class LineageChainAnchorV1:
    """Lineage and #16789 hash-chain tip anchor."""

    model_sha256: str
    source_capture_sha256: str
    fit_params_sha256: str
    chain_tip_sha256: str
    chain_index: int

    def __post_init__(self) -> None:
        for k in self.__dataclass_fields__:
            if k != "chain_index":
                _req_sha(getattr(self, k), k)
        object.__setattr__(
            self, "chain_index", _req_num(self.chain_index, "idx", is_int=True, min_v=1)
        )


@dataclass(frozen=True, slots=True)
class BoundedTorqueSummaryV1:
    """Summary of #16812 torque parity gate execution."""

    gate_passed: bool
    total_frames: int
    evaluated_frames: int
    max_frames_bound: int | None
    max_torque_rel_err: float
    torque_receipt_sha256: str
    chain_tip_sha256: str | None = None
    chain_index: int | None = None
    engine_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.gate_passed, bool):
            raise TypeError("gate_passed must be bool")
        tot = _req_num(self.total_frames, "tot", is_int=True, min_v=4)
        ev = _req_num(self.evaluated_frames, "ev", is_int=True)
        if ev > tot:
            raise LineageAdmissionContractError("evaluated > total", ev)
        if self.gate_passed and ev < 1:
            raise LineageAdmissionContractError(
                "gate_passed requires evaluated_frames >= 1", ev
            )
        _set = object.__setattr__
        _set(self, "total_frames", tot)
        _set(self, "evaluated_frames", ev)
        if self.max_frames_bound is not None:
            cap = _req_num(self.max_frames_bound, "cap", is_int=True, min_v=1)
            if ev > cap:
                raise LineageAdmissionContractError("evaluated > max_frames_bound", ev)
            _set(self, "max_frames_bound", cap)
        _set(self, "max_torque_rel_err", _req_num(self.max_torque_rel_err, "err"))
        _req_sha(self.torque_receipt_sha256, "torque_receipt_sha256")
        if self.chain_tip_sha256 is not None:
            _req_sha(self.chain_tip_sha256, "chain_tip_sha256")
        if self.chain_index is not None:
            _set(
                self,
                "chain_index",
                _req_num(self.chain_index, "chain_index", is_int=True, min_v=1),
            )
        if self.engine_id is not None and self.engine_id not in (
            CANDIDATE_ENGINES | {"mujoco"}
        ):
            raise LineageAdmissionContextError(
                "Invalid torque engine_id", self.engine_id
            )


@dataclass(frozen=True, slots=True)
class AdmissionPolicyV1:
    """Non-widening admission policy thresholds."""

    max_q_pairwise_rms_rad: float = CANONICAL_CEILINGS["max_q_pairwise_rms_rad"]
    max_q_pairwise_inf_rad: float = CANONICAL_CEILINGS["max_q_pairwise_inf_rad"]
    max_pos_pairwise_rms_m: float = CANONICAL_CEILINGS["max_pos_pairwise_rms_m"]
    max_terminal_pos_rms_m: float = CANONICAL_CEILINGS["max_terminal_pos_rms_m"]
    max_torque_rel_err: float = CANONICAL_CEILINGS["max_torque_rel_err"]
    max_target_rmse_diff_rad: float = CANONICAL_CEILINGS["max_target_rmse_diff_rad"]
    max_timestamp_skew_s: float = CANONICAL_CEILINGS["max_timestamp_skew_s"]

    def __post_init__(self) -> None:
        for k in self.__dataclass_fields__:
            ceil = CANONICAL_CEILINGS[k]
            v = _req_num(getattr(self, k), k, pos=True)
            if v > ceil:
                raise AdmissionToleranceWideningError(f"{k} > {ceil}", v)
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class EngineFitSubmissionV1:
    """Immutable engine fit submission with defensive read-only array copies."""

    engine_id: str
    frame_id: str
    units: str
    timestamps_s: np.ndarray
    q_rad: np.ndarray
    marker_pos_m: np.ndarray
    target_q_rmse_rad: float
    lineage: LineageChainAnchorV1

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, LineageChainAnchorV1):
            raise TypeError(
                f"lineage must be LineageChainAnchorV1, got {type(self.lineage).__name__}"
            )
        if (
            self.engine_id not in (CANDIDATE_ENGINES | {"mujoco"})
            or self.frame_id != "z_up_rh"
            or self.units != "SI"
        ):
            raise LineageAdmissionContextError(
                "Invalid engine/frame/units", self.engine_id
            )
        t = _freeze(self.timestamps_s, "timestamps_s", 1)
        if t.shape[0] < 4 or not np.all(np.diff(t) > 0.0):
            raise LineageAdmissionContractError("timestamps_s must increase, T >= 4")
        q, p = _freeze(self.q_rad, "q_rad", 2), _freeze(self.marker_pos_m, "pos", 3)
        if q.shape[0] != t.shape[0] or p.shape[0] != t.shape[0] or p.shape[2] != 3:
            raise LineageAdmissionContractError("Array leading dims must match t")
        _set = object.__setattr__
        _set(self, "timestamps_s", t)
        _set(self, "q_rad", q)
        _set(self, "marker_pos_m", p)
        _set(self, "target_q_rmse_rad", _req_num(self.target_q_rmse_rad, "rmse"))

    def compute_pairwise_metrics(
        self,
        ref: EngineFitSubmissionV1,
        max_skew_s: float = 1e-12,
        quat_slices: tuple[tuple[int, int], ...] = (),
    ) -> tuple[int, float, float, float, float, float]:
        """Compute #10350 residuals; position metrics are worst-marker 3D RMS.

        For each marker, sum squared XYZ residuals and average over time,
        then take the largest marker RMS. Repeat on the final 20% time window.
        Neither additional markers nor XYZ components dilute a marker error.
        """
        if not isinstance(ref, EngineFitSubmissionV1):
            raise TypeError(
                f"ref must be EngineFitSubmissionV1, got {type(ref).__name__}"
            )
        skew = _req_num(max_skew_s, "max_skew_s", pos=True)
        if skew > 1.0e-12:
            raise LineageAdmissionContractError("max_skew_s exceeds 1e-12 bound", skew)
        for a in ("timestamps_s", "q_rad", "marker_pos_m"):
            if getattr(self, a).shape != getattr(ref, a).shape:
                raise LineageAdmissionContextError("Candidate/ref shapes must match")
        if float(np.max(np.abs(self.timestamps_s - ref.timestamps_s))) > skew:
            raise LineageAdmissionContextError("Timestamp skew exceeds bound")
        _check_quat_slices(quat_slices, self.q_rad.shape[1])
        qc = self.q_rad.copy() if quat_slices else self.q_rad
        for s, e in quat_slices:
            neg = np.sum(qc[:, s:e] * ref.q_rad[:, s:e], axis=1, keepdims=True) < 0
            qc[:, s:e] = np.where(neg, -qc[:, s:e], qc[:, s:e])
        dq, dp = qc - ref.q_rad, self.marker_pos_m - ref.marker_pos_m
        if quat_slices:
            thetas: list[np.ndarray] = []
            quat_cols = np.zeros(self.q_rad.shape[1], dtype=bool)
            for s, e in quat_slices:
                quat_cols[s:e] = True
                for arr in (self.q_rad, ref.q_rad):
                    norms = np.sqrt(np.sum(arr[:, s:e] ** 2, axis=1))
                    if float(np.max(np.abs(norms - 1.0))) > 1.0e-10:
                        raise LineageAdmissionContractError(
                            "quaternion slices must be unit norm within 1e-10"
                        )
                dots = np.sum(self.q_rad[:, s:e] * ref.q_rad[:, s:e], axis=1)
                thetas.append(2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))
            q_resid = (
                np.concatenate([dq[:, ~quat_cols].ravel(), *thetas])
                if thetas
                else dq.ravel()
            )
        else:
            q_resid = dq.ravel()
        t = self.timestamps_s
        t_start = float(t[0] + 0.80 * (t[-1] - t[0]))
        term_mask = t >= t_start
        if not np.any(term_mask):
            term_mask[-1] = True
        dp_t = dp[term_mask]
        rms = lambda x: float(np.sqrt(np.mean(x * x)))  # noqa: E731

        def marker_rms(x: np.ndarray) -> float:
            return float(np.sqrt(np.max(np.mean(np.sum(x * x, axis=2), axis=0))))

        return (
            int(self.timestamps_s.shape[0]),
            rms(q_resid),
            float(np.max(np.abs(q_resid))),
            marker_rms(dp),
            marker_rms(dp_t),
            abs(self.target_q_rmse_rad - ref.target_q_rmse_rad),
        )


def _check_quat_slices(slices: Any, width: int) -> None:
    """Require disjoint in-range width-4 ``(start, stop)`` quaternion column slices."""
    if not isinstance(slices, tuple):
        raise LineageAdmissionContextError("quat slices must be a tuple", slices)
    for sl in slices:
        if not (
            isinstance(sl, tuple)
            and len(sl) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in sl)
        ):
            raise LineageAdmissionContextError(
                f"quat slice must be a disjoint in-range 4-wide (start, stop) within {width}",
                sl,
            )
    last = 0
    for sl in sorted(slices, key=lambda x: x[0]):
        if not (last <= sl[0] and sl[1] - sl[0] == 4 and sl[1] <= width):
            raise LineageAdmissionContextError(
                f"quat slice must be a disjoint in-range 4-wide (start, stop) within {width}",
                sl,
            )
        last = sl[1]


def _receipt_metrics(r: LineageParityAdmissionReceiptV1) -> tuple[float, ...]:
    """Bounded metrics of a receipt, in ``_RECEIPT_METRIC_CEILINGS`` order."""
    return tuple(getattr(r, field) for field, _ in _RECEIPT_METRIC_CEILINGS)


def _over_canonical_ceiling(r: LineageParityAdmissionReceiptV1) -> bool:
    """True when a receipt carries a metric above its canonical ceiling."""
    return any(
        getattr(r, field) > CANONICAL_CEILINGS[ceiling]
        for field, ceiling in _RECEIPT_METRIC_CEILINGS
    )


@dataclass(frozen=True, slots=True)
class LineageParityAdmissionReceiptV1:
    """Sealed admission receipt with deterministic RFC-8259 SHA-256.

    Fields are validated at construction. The seal is an unkeyed integrity digest: it
    detects accidental edits, not a forger who recomputes it.
    """

    admitted: bool
    reason_codes: tuple[str, ...]
    reference_engine_id: str
    candidate_engine_id: str
    frame_count: int
    q_pairwise_rms_rad: float
    q_pairwise_max_rad: float
    pos_pairwise_rms_m: float
    terminal_pos_rms_m: float
    max_torque_rel_err: float
    chain_tip_sha256: str
    chain_index: int
    torque_receipt_sha256: str
    model_sha256: str = ""
    source_capture_sha256: str = ""
    fit_params_sha256: str = ""
    receipt_sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.admitted, bool):
            raise TypeError("admitted must be bool")
        rc = self.reason_codes
        if not isinstance(rc, tuple) or not all(isinstance(c, str) and c for c in rc):
            raise TypeError("reason_codes must be a tuple of non-empty str")
        if self.admitted != (not rc):
            raise LineageAdmissionContractError(
                "admitted must equal (no reason_codes)", rc
            )
        if (
            self.reference_engine_id != "mujoco"
            or self.candidate_engine_id not in CANDIDATE_ENGINES
        ):
            raise LineageAdmissionContextError("Invalid receipt engine pair")
        _set = object.__setattr__
        _set(
            self,
            "frame_count",
            _req_num(self.frame_count, "frame_count", is_int=True, min_v=4),
        )
        for k in (
            "q_pairwise_rms_rad",
            "q_pairwise_max_rad",
            "pos_pairwise_rms_m",
            "terminal_pos_rms_m",
            "max_torque_rel_err",
        ):
            _set(self, k, _req_num(getattr(self, k), k))
        _set(
            self,
            "chain_index",
            _req_num(self.chain_index, "chain_index", is_int=True, min_v=1),
        )
        if self.admitted and _over_canonical_ceiling(self):
            raise LineageAdmissionContractError(
                "admitted receipt metrics exceed canonical ceilings",
                _receipt_metrics(self),
            )
        _req_sha(self.chain_tip_sha256, "chain_tip_sha256")
        _req_sha(self.torque_receipt_sha256, "torque_receipt_sha256")
        _req_sha(self.model_sha256, "model_sha256")
        _req_sha(self.source_capture_sha256, "source_capture_sha256")
        _req_sha(self.fit_params_sha256, "fit_params_sha256")
        if isinstance(self.receipt_sha256, str) and self.receipt_sha256 == "":
            object.__setattr__(self, "receipt_sha256", _digest_receipt(self))
        else:
            _req_sha(self.receipt_sha256, "receipt_sha256")


def _digest_receipt(r: LineageParityAdmissionReceiptV1) -> str:
    d = asdict(r)
    d.pop("receipt_sha256", None)
    clean = {k: (0.0 if isinstance(v, float) and v == 0.0 else v) for k, v in d.items()}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_admission_receipt_sha256(receipt: LineageParityAdmissionReceiptV1) -> bool:
    """Verify RFC-8259 SHA-256 digest of an admission receipt."""
    if not isinstance(receipt, LineageParityAdmissionReceiptV1):
        return False
    try:
        if receipt.admitted and _over_canonical_ceiling(receipt):
            return False
        _req_sha(receipt.receipt_sha256, "receipt_sha256")
        _req_sha(receipt.model_sha256, "model_sha256")
        _req_sha(receipt.source_capture_sha256, "source_capture_sha256")
        _req_sha(receipt.fit_params_sha256, "fit_params_sha256")
        return hmac.compare_digest(receipt.receipt_sha256, _digest_receipt(receipt))
    except (TypeError, ValueError, KeyError, OverflowError):
        return False


def evaluate_lineage_parity_admission(
    reference: EngineFitSubmissionV1,
    candidate: EngineFitSubmissionV1,
    torque_summary: BoundedTorqueSummaryV1,
    expected_chain_tip_sha256: str,
    expected_chain_index: int,
    policy: AdmissionPolicyV1 | None = None,
    quat_wxyz_slices: tuple[tuple[int, int], ...] = (),
) -> LineageParityAdmissionReceiptV1:
    """Evaluate lineage-bound cross-engine parity and #10350 negative-control gate."""
    for name, val, kind in (
        ("reference", reference, EngineFitSubmissionV1),
        ("candidate", candidate, EngineFitSubmissionV1),
        ("torque_summary", torque_summary, BoundedTorqueSummaryV1),
    ):
        if not isinstance(val, kind):
            raise TypeError(f"{name} must be {kind.__name__}, got {type(val).__name__}")
    if policy is not None and not isinstance(policy, AdmissionPolicyV1):
        raise TypeError("policy must be AdmissionPolicyV1 or None")
    if reference.engine_id != "mujoco" or candidate.engine_id not in CANDIDATE_ENGINES:
        raise LineageAdmissionContextError("Invalid reference/candidate engine pair")
    tip = _req_sha(expected_chain_tip_sha256, "tip")
    idx = _req_num(expected_chain_index, "idx", is_int=True, min_v=1)
    pol = policy if policy is not None else AdmissionPolicyV1()
    eq = hmac.compare_digest
    ca, ra = candidate.lineage, reference.lineage
    flds = ("model_sha256", "source_capture_sha256", "fit_params_sha256")
    for anc in (ca, ra):
        for f in (*flds, "chain_tip_sha256"):
            _req_sha(getattr(anc, f), f)
    lin_ok = (
        ca.chain_index == idx == ra.chain_index
        and all(eq(getattr(ca, f), getattr(ra, f)) for f in flds)
        and eq(ca.chain_tip_sha256, tip)
        and eq(ra.chain_tip_sha256, tip)
    )
    reasons: list[str] = [] if lin_ok else ["STALE_LINEAGE_HASH_CHAIN_16789"]
    m = candidate.compute_pairwise_metrics(
        reference, pol.max_timestamp_skew_s, quat_wxyz_slices
    )
    if m[5] > pol.max_target_rmse_diff_rad:
        reasons.append("TARGET_RMSE_PARITY_MISMATCH_10350")
    ceil = (
        pol.max_q_pairwise_rms_rad,
        pol.max_q_pairwise_inf_rad,
        pol.max_pos_pairwise_rms_m,
        pol.max_terminal_pos_rms_m,
    )
    if any(v > c for v, c in zip(m[1:5], ceil, strict=True)):
        reasons.append("TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350")
    t = torque_summary
    torque_bound = (
        t.chain_tip_sha256 is not None
        and t.chain_index is not None
        and t.engine_id is not None
        and hmac.compare_digest(t.chain_tip_sha256, tip)
        and t.chain_index == idx
        and t.engine_id == candidate.engine_id
        and hmac.compare_digest(t.chain_tip_sha256, ca.chain_tip_sha256)
    )
    if not torque_bound and "STALE_LINEAGE_HASH_CHAIN_16789" not in reasons:
        reasons.append("STALE_LINEAGE_HASH_CHAIN_16789")
    if (
        t.total_frames != m[0]
        or t.evaluated_frames < m[0]
        or (t.max_frames_bound and t.max_frames_bound < m[0])
    ):
        reasons.append("TORQUE_GATE_FRAME_TRUNCATION_16812")
    if not t.gate_passed or t.max_torque_rel_err > pol.max_torque_rel_err:
        reasons.append("TORQUE_GATE_FAILED_16812")
    c = candidate
    rec = LineageParityAdmissionReceiptV1(
        not reasons,
        tuple(reasons),
        reference.engine_id,
        c.engine_id,
        *m[:5],
        t.max_torque_rel_err,
        c.lineage.chain_tip_sha256,
        c.lineage.chain_index,
        t.torque_receipt_sha256,
        model_sha256=c.lineage.model_sha256,
        source_capture_sha256=c.lineage.source_capture_sha256,
        fit_params_sha256=c.lineage.fit_params_sha256,
    )
    if rec.admitted != (not rec.reason_codes) or not verify_admission_receipt_sha256(
        rec
    ):
        raise LineageAdmissionContractError("Postcondition failed on sealed receipt")
    return rec
