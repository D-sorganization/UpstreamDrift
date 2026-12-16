"""SHOW-C5 closure kernel: Pareto front, rollback guard, receipt (#14561).

Solver-independent kernel over plain rung outcomes (SI units, m/s):

* :func:`extract_speed_deviation_pareto` -- strict non-dominated front
  (max ``club_speed_mps``, min ``deviation_norm``) over feasible accepted
  rungs only, with exact rung accounting.
* :func:`evaluate_rung_rollback` -- trust-region guard: a rung breaking ROM,
  torque or face tolerances (or a non-finite theta) keeps the last accepted
  theta and sets ``delta_next = max(delta_min, factor * delta_curr)``.
* :func:`build_c5_closure_receipt` -- the three acceptance items plus a
  canonical SHA-256 digest, locked to the #14497 ZTCF/ZVCF naming.

Design by Contract: bool, NaN and +/-Inf are rejected before float coercion;
postconditions are enforced with ``ensure`` at each function exit.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import PostconditionError, PreconditionError

MPH_TO_MPS: float = 0.44704
FIRM_TOP_SPEED_MPS: float = 125.0 * MPH_TO_MPS
DECOMPOSITION_CONTRACT: str = "ztcf_drift_zvcf_control_14497"
_FLAG_FIELDS = ("accepted", "rom_ok", "torque_ok", "face_ok", "assumed_limit_binding")


def require(condition: bool, message: str, value: Any = None) -> None:
    """Precondition that raises even under ``python -O`` (shared ``require`` is off then)."""
    if not condition:
        raise PreconditionError(message, value)


def ensure(condition: bool, message: str, value: Any = None) -> None:
    """Postcondition counterpart of :func:`require`, also enforced under ``python -O``."""
    if not condition:
        raise PostconditionError(message, value)


def _require_finite_float(value: object, name: str) -> float:
    """Reject bool / non-real / non-finite values before coercing to float."""
    require(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be a real number, not bool",
        value,
    )
    out = float(value)  # type: ignore[arg-type]
    require(math.isfinite(out), f"{name} must be finite", value)
    return out


def _require_count(value: object, name: str, minimum: int) -> int:
    require(
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
        and int(value) >= minimum,
        f"{name} must be an int >= {minimum}",
        value,
    )
    return int(value)  # type: ignore[call-overload]


def _require_vector(arr: object, name: str, *, finite: bool) -> np.ndarray:
    """Non-empty 1-D real vector, copied as float64; bool dtype rejected."""
    raw = np.asarray(arr)
    require(
        raw.ndim == 1 and raw.size > 0 and raw.dtype.kind in "iuf",
        f"{name} must be a non-empty 1-D real (non-bool) vector",
        raw.dtype,
    )
    out = np.array(raw, dtype=np.float64, copy=True)
    require(not finite or bool(np.all(np.isfinite(out))), f"{name} must be finite")
    return out


@dataclass(frozen=True, slots=True)
class C5RungOutcome:
    """Scalar outcome of one ladder rung (speeds in m/s)."""

    rung_index: int
    target_speed_mps: float
    club_speed_mps: float
    deviation_norm: float
    accepted: bool
    rom_ok: bool
    torque_ok: bool
    face_ok: bool
    assumed_limit_binding: bool = False

    def __post_init__(self) -> None:
        _require_count(self.rung_index, "rung_index", 0)
        for name in ("target_speed_mps", "club_speed_mps"):
            speed = _require_finite_float(getattr(self, name), name)
            require(speed > 0.0, f"{name} must be > 0", speed)
        dev = _require_finite_float(self.deviation_norm, "deviation_norm")
        require(dev >= 0.0, "deviation_norm must be >= 0", dev)
        for name in _FLAG_FIELDS:
            require(isinstance(getattr(self, name), bool), f"{name} must be bool")

    @property
    def feasible(self) -> bool:
        """Accepted and inside ROM, torque and face tolerances."""
        return self.accepted and self.rom_ok and self.torque_ok and self.face_ok

    def violation_reasons(self) -> tuple[str, ...]:
        """Sorted named violations; ``not_accepted`` only when none is named."""
        flags = (
            ("face_tolerance", self.face_ok),
            ("rom_limit", self.rom_ok),
            ("torque_limit", self.torque_ok),
        )
        named = tuple(sorted(reason for reason, ok in flags if not ok))
        return named or (() if self.accepted else ("not_accepted",))


@dataclass(frozen=True, slots=True)
class SpeedParetoFront:
    frontier: tuple[C5RungOutcome, ...]
    max_feasible_speed_mps: float | None
    dominated_count: int
    rejected_infeasible_count: int
    total_rungs: int


def _dominates(q: C5RungOutcome, p: C5RungOutcome, atol: float) -> bool:
    """``q`` is no slower and no more deviant than ``p``, and better in one."""
    no_worse = (
        q.club_speed_mps >= p.club_speed_mps - atol
        and q.deviation_norm <= p.deviation_norm + atol
    )
    better = (
        q.club_speed_mps > p.club_speed_mps + atol
        or q.deviation_norm < p.deviation_norm - atol
    )
    return no_worse and better


def _ties(a: C5RungOutcome, b: C5RungOutcome, atol: float) -> bool:
    return (
        abs(a.club_speed_mps - b.club_speed_mps) <= atol
        and abs(a.deviation_norm - b.deviation_norm) <= atol
    )


def extract_speed_deviation_pareto(
    rungs: Sequence[C5RungOutcome], atol: float = 1e-12
) -> SpeedParetoFront:
    """Strict non-dominated front over feasible accepted rungs."""
    tol = _require_finite_float(atol, "atol")
    require(0.0 < tol <= 1e-6, "atol must be in (0, 1e-6]", tol)
    require(
        all(isinstance(r, C5RungOutcome) for r in rungs),
        "rungs must be C5RungOutcome",
    )
    feasible = [r for r in rungs if r.feasible]
    undominated = [
        p for p in feasible if not any(_dominates(q, p, tol) for q in feasible)
    ]
    frontier: list[C5RungOutcome] = []
    for rung in sorted(undominated, key=lambda r: (r.club_speed_mps, r.rung_index)):
        if not any(_ties(kept, rung, tol) for kept in frontier):
            frontier.append(rung)
    front = SpeedParetoFront(
        frontier=tuple(frontier),
        max_feasible_speed_mps=frontier[-1].club_speed_mps if frontier else None,
        dominated_count=len(feasible) - len(frontier),
        rejected_infeasible_count=len(rungs) - len(feasible),
        total_rungs=len(rungs),
    )
    ensure(
        all(
            a.club_speed_mps < b.club_speed_mps and a.deviation_norm < b.deviation_norm
            for a, b in zip(frontier, frontier[1:], strict=False)
        ),
        "front must be strictly increasing in speed and deviation",
    )
    return front


@dataclass(frozen=True, slots=True)
class RollbackConfig:
    contraction_factor: float = 0.25
    delta_min: float = 0.05
    max_rollbacks: int = 3

    def __post_init__(self) -> None:
        factor = _require_finite_float(self.contraction_factor, "contraction_factor")
        require(0.0 < factor < 1.0, "contraction_factor must be in (0, 1)", factor)
        delta_min = _require_finite_float(self.delta_min, "delta_min")
        require(delta_min > 0.0, "delta_min must be > 0", delta_min)
        _require_count(self.max_rollbacks, "max_rollbacks", 1)


@dataclass(frozen=True, slots=True)
class RollbackDecision:
    rolled_back: bool
    next_theta: np.ndarray
    delta_next: float
    consecutive_rollbacks: int
    should_stop: bool
    violation_reasons: tuple[str, ...]


def evaluate_rung_rollback(
    *,
    last_accepted_theta: np.ndarray,
    candidate_theta: np.ndarray,
    candidate_outcome: C5RungOutcome,
    delta_curr: float,
    consecutive_rollbacks: int,
    config: RollbackConfig,
) -> RollbackDecision:
    """Accept the candidate, or roll back and contract the trust region."""
    last = _require_vector(last_accepted_theta, "last_accepted_theta", finite=True)
    cand = _require_vector(candidate_theta, "candidate_theta", finite=False)
    require(last.shape == cand.shape, "theta shapes must match", cand.shape)
    require(isinstance(candidate_outcome, C5RungOutcome), "outcome type")
    require(isinstance(config, RollbackConfig), "config must be RollbackConfig")
    delta = _require_finite_float(delta_curr, "delta_curr")
    require(delta >= config.delta_min, "delta_curr must be >= delta_min", delta)
    count = _require_count(consecutive_rollbacks, "consecutive_rollbacks", 0)
    reasons = set(candidate_outcome.violation_reasons())
    if not bool(np.all(np.isfinite(cand))):
        reasons.add("non_finite_theta")
    if not reasons:
        return RollbackDecision(False, cand, delta, 0, False, ())
    delta_next = max(config.delta_min, config.contraction_factor * delta)
    count += 1
    stop = delta_next <= config.delta_min or count >= config.max_rollbacks
    decision = RollbackDecision(
        True, last, delta_next, count, stop, tuple(sorted(reasons))
    )
    ensure(
        np.array_equal(decision.next_theta, np.asarray(last_accepted_theta))
        and decision.delta_next <= delta,
        "rollback must restore theta and not grow the radius",
    )
    return decision


@dataclass(frozen=True, slots=True)
class C5ClosureReceipt:
    ac1_warm_start_rollback: bool
    ac2_pareto_front: bool
    ac3_max_feasible_binding: bool
    closure_ready: bool
    max_feasible_speed_mps: float | None
    has_assumed_limit_binding: bool
    binding_sides: tuple[str, ...]
    unchecked_rom_joints: tuple[str, ...]
    decomposition_contract: str
    receipt_sha256: str


def _canonical_sha256(payload: dict[str, Any]) -> str:
    """SHA-256 of RFC-8259 JSON (sorted keys, no NaN, -0.0 folded to +0.0)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_labels(values: Sequence[str], name: str) -> tuple[str, ...]:
    labels = tuple(values)
    require(
        all(isinstance(v, str) and v.strip() for v in labels),
        f"{name} must be non-empty strings",
        labels,
    )
    return labels


def build_c5_closure_receipt(
    *,
    pareto_front: SpeedParetoFront,
    warm_start_verified: bool,
    rollback_guard_verified: bool,
    binding_sides: Sequence[str],
    unchecked_rom_joints: Sequence[str],
    decomposition_contract: str,
) -> C5ClosureReceipt:
    """Map #14561's three acceptance items onto a hashed receipt.

    AC3 holds when a max-feasible speed exists and either the firm 125 mph
    top was reached or the binding sides that capped the ladder are named.
    """
    require(
        decomposition_contract == DECOMPOSITION_CONTRACT,
        "decomposition_contract must be the #14497 ZTCF-drift/ZVCF-control lock",
        decomposition_contract,
    )
    require(isinstance(pareto_front, SpeedParetoFront), "pareto_front type")
    require(
        isinstance(warm_start_verified, bool)
        and isinstance(rollback_guard_verified, bool),
        "verification flags must be bool",
    )
    sides = _require_labels(binding_sides, "binding_sides")
    unchecked = _require_labels(unchecked_rom_joints, "unchecked_rom_joints")
    top = pareto_front.max_feasible_speed_mps
    ac1 = warm_start_verified and rollback_guard_verified
    ac2 = bool(pareto_front.frontier)
    ac3 = top is not None and (bool(sides) or top >= FIRM_TOP_SPEED_MPS - 1e-9)
    assumed = any(r.assumed_limit_binding for r in pareto_front.frontier)
    payload: dict[str, Any] = {
        "issue": 14561,
        "ac1_warm_start_rollback": ac1,
        "ac2_pareto_front": ac2,
        "ac3_max_feasible_binding": ac3,
        "max_feasible_speed_mps": None if top is None else top + 0.0,
        "frontier_rungs": [r.rung_index for r in pareto_front.frontier],
        "dominated_count": pareto_front.dominated_count,
        "rejected_infeasible_count": pareto_front.rejected_infeasible_count,
        "has_assumed_limit_binding": assumed,
        "binding_sides": list(sides),
        "unchecked_rom_joints": list(unchecked),
        "decomposition_contract": decomposition_contract,
    }
    return C5ClosureReceipt(
        ac1_warm_start_rollback=ac1,
        ac2_pareto_front=ac2,
        ac3_max_feasible_binding=ac3,
        closure_ready=ac1 and ac2 and ac3,
        max_feasible_speed_mps=top,
        has_assumed_limit_binding=assumed,
        binding_sides=sides,
        unchecked_rom_joints=unchecked,
        decomposition_contract=decomposition_contract,
        receipt_sha256=_canonical_sha256(payload),
    )
