"""Shared null-space body strategies and joint observability (#15787).

Null-space columns are local proposal directions only — not global feasibility
proofs (see :mod:`nullspace_proposals`, CO-05 #10609). This module keeps that
consent: a rank-deficient shared Jacobian is refused by default, and every
reported residual is an independently computable quantity rather than a value
the construction forces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.club_only.nullspace_proposals import (
    NullSpaceAnalysis,
    analyze_grip_jacobian_nullspace,
)
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK
from src.shared.python.optimization.admission import PREREGISTERED_TOLERANCES

#: Trunk DOFs are exactly the coordinates ``V2_TRUNK`` declares, so WP4's
#: coupled-trunk torque ceiling and WP6's strategy weights agree (#15787).
_TRUNK_PREFIXES = tuple(
    sorted({f"{c.split('_', 1)[0]}_" for c in V2_TRUNK.coordinates})
)
_ARM = ("arm", "shoulder", "elbow", "wrist", "forearm", "hand", "ulnar", "radial")
#: Whole-swing joint RMS budget this WP's perturbations must stay inside.
_AMPLITUDE_BUDGET_RAD = float(PREREGISTERED_TOLERANCES["replay_joint_rms_rad"])
#: Float64 slack for projector agreement and unit-norm magnitudes.
_BASIS_TOL = 1.0e-9


@runtime_checkable
class CandidateGateEvaluator(Protocol):
    """Evaluates tracking, dynamics, and replay gates for a candidate."""

    def evaluate(
        self,
        q_cand: NDArray[np.float64],
        dq: NDArray[np.float64],
        strategy: str,
    ) -> tuple[bool, tuple[str, ...]]:
        """Return ``(passed, reasons)`` for tracking, dynamics, and replay."""


def is_trunk_coordinate(name: str) -> bool:
    """True when ``name`` is a ``V2_TRUNK`` coordinate (shared WP4/WP6 rule)."""
    return str(name).lower().startswith(_TRUNK_PREFIXES)


def _arr(
    val: object, name: str, ndim: int, n_cols: int | None = None
) -> NDArray[np.float64]:
    """Convert to finite float64 ndarray and check shape."""
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim != ndim or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite {ndim}-D")
    if n_cols is not None and arr.shape[1] != n_cols:
        raise ValueError(f"{name} cols {arr.shape[1]} != {n_cols}")
    return arr.copy()


def independent_null_projector_diag(
    j_shared: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return ``diag(I - J+ @ J)`` from the pseudo-inverse row projector.

    Computed without the SVD ``vh`` slicing that builds the strategy basis, so
    comparing it against ``diag(B @ B.T)`` is evidence rather than a tautology.
    """
    j = np.asarray(j_shared, dtype=np.float64)
    if j.ndim != 2 or j.size == 0 or not np.all(np.isfinite(j)):
        raise ValueError("j_shared must be a finite non-empty 2-D array")
    return 1.0 - np.diag(np.linalg.pinv(j) @ j)


@dataclass(frozen=True)
class SharedJacobianSpec:
    """Stacked club, grip, and active foot-contact Jacobian specification."""

    j_club: NDArray[np.float64]
    j_grip: NDArray[np.float64]
    j_foot: NDArray[np.float64]
    joint_names: tuple[str, ...]
    singular_tol: float = 1.0e-8

    def __post_init__(self) -> None:
        """Validate finite 2-D Jacobian blocks, joint names, and tolerance."""
        jc = _arr(self.j_club, "j_club", 2)
        nq = int(jc.shape[1])
        jg, jf = _arr(self.j_grip, "j_grip", 2, nq), _arr(self.j_foot, "j_foot", 2, nq)
        names = tuple(str(n) for n in self.joint_names)
        if nq < 1 or jc.shape[0] + jg.shape[0] + jf.shape[0] < 1:
            raise ValueError("stacked shared Jacobian must be non-empty")
        if len(names) != nq or any(not n for n in names) or len(set(names)) != nq:
            raise ValueError("joint_names must have nq unique non-empty names")
        if not np.isfinite(self.singular_tol) or self.singular_tol <= 0.0:
            raise ValueError("singular_tol must be finite and > 0")
        pairs = (("j_club", jc), ("j_grip", jg), ("j_foot", jf), ("joint_names", names))
        for key, val in pairs:
            object.__setattr__(self, key, val)

    def stacked(self) -> NDArray[np.float64]:
        """Return ``J_shared = np.vstack([J_club, J_grip, J_foot])``."""
        return np.vstack([self.j_club, self.j_grip, self.j_foot])

    def trunk_indices(self) -> tuple[int, ...]:
        """Indices of the ``V2_TRUNK`` coordinates in ``joint_names``."""
        return tuple(
            i for i, n in enumerate(self.joint_names) if is_trunk_coordinate(n)
        )


@dataclass(frozen=True)
class JointObservabilityEntry:
    """Per-joint observability split between row space and null space."""

    joint_name: str
    joint_index: int
    observability_score: float
    row_space_norm: float
    null_space_norm: float

    def __post_init__(self) -> None:
        """Validate observability score in [0, 1] and finite norms."""
        lim = 1.0 + _BASIS_TOL
        norms_ok = (
            0.0 <= self.row_space_norm <= lim and 0.0 <= self.null_space_norm <= lim
        )
        if (
            not self.joint_name
            or self.joint_index < 0
            or not (0.0 - _BASIS_TOL <= self.observability_score <= 1.0)
            or not norms_ok
        ):
            raise ValueError("invalid joint observability entry")


@dataclass(frozen=True)
class JointObservabilityReport:
    """Observability report across all joints of a stacked shared Jacobian."""

    rank: int
    null_dim: int
    n_joints: int
    singular_values: NDArray[np.float64]
    entries: tuple[JointObservabilityEntry, ...]
    null_projector_diag: NDArray[np.float64]
    basis_projection_deviation: float


@dataclass(frozen=True)
class StrategyCandidate:
    """One gated null-space body strategy perturbation."""

    candidate_id: str
    strategy: str
    amplitude: float
    delta_q: NDArray[np.float64]
    q_candidate: NDArray[np.float64]
    constraint_residual_norm: float
    passed: bool
    rejection_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate candidate gate state and residual norm."""
        res = self.constraint_residual_norm
        if not np.isfinite(res) or res < 0.0:
            raise ValueError("constraint_residual_norm must be finite and >= 0")
        if res > 1.0 + _BASIS_TOL:
            raise ValueError("constraint_residual_norm is a relative measure <= 1")
        if (self.passed and self.rejection_reasons) or (
            not self.passed and not self.rejection_reasons
        ):
            raise ValueError("passed flag must match emptiness of rejection_reasons")


@dataclass(frozen=True)
class StrategyEnvelope:
    """Bounded joint envelope computed strictly over passing candidates."""

    strategy: str
    passing_count: int
    rejected_count: int
    min_q: NDArray[np.float64] | None
    max_q: NDArray[np.float64] | None
    min_delta_q: NDArray[np.float64] | None
    max_delta_q: NDArray[np.float64] | None

    def __post_init__(self) -> None:
        """Validate consistency between passing_count and envelope bounds."""
        arrays = (self.min_q, self.max_q, self.min_delta_q, self.max_delta_q)
        if self.passing_count == 0 and any(a is not None for a in arrays):
            raise ValueError("bounds must be None when passing_count == 0")
        if self.passing_count > 0 and any(a is None for a in arrays):
            raise ValueError("bounds required when passing_count > 0")


@dataclass(frozen=True)
class NullspaceStrategyReport:
    """Complete shared null-space strategy & observability report."""

    observability: JointObservabilityReport
    envelopes: dict[str, StrategyEnvelope]
    candidates: tuple[StrategyCandidate, ...]
    passing_candidates: tuple[StrategyCandidate, ...]
    rejected_candidates: tuple[StrategyCandidate, ...]
    constraint_tol: float
    is_singular: bool = False


@dataclass(frozen=True)
class StrategyConfig:
    """Validated tuning knobs for strategy generation and qualification."""

    amplitudes: tuple[float, ...] = (-0.02, 0.02)
    constraint_tol: float = 1.0e-8
    allow_singular: bool = False
    amplitude_budget_rad: float = _AMPLITUDE_BUDGET_RAD

    def __post_init__(self) -> None:
        """Reject amplitudes or tolerances outside the recorded contract.

        Raises ``ValueError`` for an empty or non-finite amplitude list, for a
        ``constraint_tol`` outside ``(0, 1]`` (it scales a relative residual),
        for a budget above the preregistered replay figure, and for any
        amplitude that exceeds the budget it is meant to bound.
        """
        if not np.isfinite(self.constraint_tol) or not 0.0 < self.constraint_tol <= 1.0:
            raise ValueError("constraint_tol is a relative measure in (0, 1]")
        if (
            not np.isfinite(self.amplitude_budget_rad)
            or not 0.0 < self.amplitude_budget_rad <= _AMPLITUDE_BUDGET_RAD
        ):
            raise ValueError(
                "amplitude_budget_rad must be in (0, "
                f"{_AMPLITUDE_BUDGET_RAD:.6g}] (the preregistered replay budget)"
            )
        amps = tuple(float(a) for a in self.amplitudes)
        if not amps or any(not np.isfinite(a) for a in amps):
            raise ValueError("amplitudes must be non-empty and finite")
        over = [a for a in amps if abs(a) > self.amplitude_budget_rad + _BASIS_TOL]
        if over:
            raise ValueError(
                f"amplitudes {over} exceed the replay budget "
                f"{self.amplitude_budget_rad:.6g} rad"
            )
        if not isinstance(self.allow_singular, bool):
            raise ValueError("allow_singular must be a bool")
        object.__setattr__(self, "amplitudes", amps)


def _obs_from_analysis(
    names: tuple[str, ...],
    analysis: NullSpaceAnalysis,
    j_shared: NDArray[np.float64],
    *,
    basis_tol: float = _BASIS_TOL,
) -> JointObservabilityReport:
    """Compute auditable per-joint observability entries from an SVD analysis."""
    basis = analysis.basis
    n_null = int(basis.shape[1])
    p_null_diag = independent_null_projector_diag(j_shared)
    svd_diag = (
        np.einsum("ij,ij->i", basis, basis) if n_null else np.zeros(len(names), float)
    )
    deviation = float(np.max(np.abs(svd_diag - p_null_diag)))
    if deviation > basis_tol:
        raise ValueError(
            "null-space basis disagrees with the pseudo-inverse projector "
            f"(max |diag(B B.T) - diag(I - J+ J)| = {deviation:.3g} > {basis_tol:g})"
        )
    entries: list[JointObservabilityEntry] = []
    for idx, name in enumerate(names):
        # Agreement above already bounds this within ``basis_tol`` of a projector
        # diagonal, so this only absorbs float noise — it cannot hide a broken
        # basis, which the deviation check raises on.
        n_sq = min(1.0, max(0.0, float(svd_diag[idx])))
        r_sq = 1.0 - n_sq
        rn, nn = float(np.sqrt(r_sq)), float(np.sqrt(n_sq))
        entries.append(JointObservabilityEntry(name, idx, r_sq, rn, nn))
    return JointObservabilityReport(
        analysis.rank,
        n_null,
        len(names),
        analysis.singular_values,
        tuple(entries),
        p_null_diag,
        deviation,
    )


def compute_joint_observability(
    j_club: NDArray[np.floating],
    j_grip: NDArray[np.floating],
    j_foot: NDArray[np.floating],
    joint_names: Sequence[str],
    *,
    singular_tol: float = 1.0e-8,
    allow_singular: bool = False,
) -> JointObservabilityReport:
    """Compute per-joint SVD row-space observability and null-space fraction."""
    jc, jg, jf = (
        np.asarray(j_club, float),
        np.asarray(j_grip, float),
        np.asarray(j_foot, float),
    )
    spec = SharedJacobianSpec(jc, jg, jf, tuple(joint_names), singular_tol)
    analysis = analyze_grip_jacobian_nullspace(
        spec.stacked(), singular_tol=singular_tol
    )
    if analysis.is_singular and not allow_singular:
        raise ValueError(
            "rank-deficient shared Jacobian; local observability refused "
            "(null-space columns are not a global feasibility proof)"
        )
    return _obs_from_analysis(spec.joint_names, analysis, spec.stacked())


def _infer_weights(
    names: tuple[str, ...], trunk_idx: Sequence[int]
) -> dict[str, NDArray[np.float64]]:
    """Build default DOF weight vectors for ``torso_led`` and ``arm_wrist_led``."""
    nq = len(names)
    t = np.zeros(nq)
    for i in trunk_idx:
        t[int(i)] = 1.0
    a = np.array([float(any(k in n.lower() for k in _ARM)) for n in names])
    if float(np.sum(t)) == 0.0:
        raise ValueError(
            "no V2_TRUNK coordinate in joint_names; refusing a positional "
            "torso_led guess that would label arbitrary blocks as the trunk"
        )
    if float(np.sum(a)) == 0.0:
        raise ValueError(
            "no arm/wrist coordinate in joint_names; arm_wrist_led is empty"
        )
    return {"torso_led": t, "arm_wrist_led": a}


def _unit(name: str, vec: NDArray[np.float64], nq: int) -> NDArray[np.float64]:
    """Validate a length-``nq`` direction and return it as a unit vector."""
    v = _arr(vec, name, 1)
    if v.size != nq:
        raise ValueError(f"{name} length {v.size} != {nq}")
    norm = float(np.linalg.norm(v))
    if norm <= _BASIS_TOL:
        raise ValueError(f"{name} must be non-zero")
    return v / norm


def shared_constraint_residual(
    j_shared: NDArray[np.float64],
    dq: NDArray[np.float64],
    *,
    j_norm: float | None = None,
) -> float:
    """Return ``‖J·dq‖ / (‖J‖₂ · ‖dq‖)``, the relative row-space leak of ``dq``.

    Scale-free, so ``constraint_tol`` carries the same meaning for any
    Jacobian units, and zero only when ``dq`` lies in ``ker(J)``.
    """
    q_norm = float(np.linalg.norm(np.asarray(dq, dtype=np.float64)))
    if q_norm <= 0.0:
        return 0.0
    sn = (
        float(np.linalg.norm(np.asarray(j_shared, dtype=np.float64), 2))
        if j_norm is None
        else float(j_norm)
    )
    if sn <= 0.0:
        raise ValueError("j_shared must be non-zero to audit a constraint residual")
    leak = float(np.linalg.norm(np.asarray(j_shared, dtype=np.float64) @ dq))
    return leak / (sn * q_norm)


def _weighted_dir(
    basis: NDArray[np.float64], w: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Compute unit direction in ``ker(J_shared)`` maximizing weighted energy."""
    _u, s_vals, vh = np.linalg.svd(w[:, None] * basis, full_matrices=False)
    if s_vals.size == 0 or float(s_vals[0]) <= 1.0e-12:
        return None
    d = np.asarray(basis @ vh[0, :], dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm <= 1.0e-12:
        return None
    d /= norm
    lead = int(np.argmax(np.abs(w * d)))
    return -d if (w * d)[lead] < 0.0 else d


def _scale_bounds(
    q_nom: NDArray[np.float64],
    delta_q: NDArray[np.float64],
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
) -> NDArray[np.float64]:
    """Uniformly scale ``delta_q`` to keep ``q_nom + delta_q`` within bounds."""
    if bounds is None:
        return delta_q
    s = 1.0
    for q0, dq, lo, hi in zip(q_nom, delta_q, bounds[0], bounds[1], strict=True):
        if dq > 1.0e-15:
            s = min(s, max(0.0, float((hi - q0) / dq)))
        elif dq < -1.0e-15:
            s = min(s, max(0.0, float((lo - q0) / dq)))
    return s * delta_q


def _build_envelope(
    strategy: str, cands: Sequence[StrategyCandidate]
) -> StrategyEnvelope:
    """Aggregate min/max joint bounds strictly across passing candidates."""
    ok = [c for c in cands if c.passed]
    rej = len(cands) - len(ok)
    if not ok:
        return StrategyEnvelope(strategy, 0, rej, None, None, None, None)
    qs, dqs = np.vstack([c.q_candidate for c in ok]), np.vstack([c.delta_q for c in ok])
    return StrategyEnvelope(
        strategy, len(ok), rej, qs.min(0), qs.max(0), dqs.min(0), dqs.max(0)
    )


def _qualify_strategy(
    strategy: str,
    direction: NDArray[np.float64] | None,
    q_nom: NDArray[np.float64],
    j_shared: NDArray[np.float64],
    j_norm: float,
    gate: CandidateGateEvaluator,
    cfg: StrategyConfig,
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
) -> list[StrategyCandidate]:
    """Generate and gate all amplitude candidates for a single strategy."""
    cands: list[StrategyCandidate] = []
    for idx, amp in enumerate(cfg.amplitudes):
        if direction is None:
            dq, qc, res, passed = np.zeros_like(q_nom), q_nom.copy(), 0.0, False
            reasons: tuple[str, ...] = ("strategy_fully_constrained_in_nullspace",)
        else:
            dq = _scale_bounds(q_nom, amp * direction, bounds)
            qc = q_nom + dq
            res = shared_constraint_residual(j_shared, dq, j_norm=j_norm)
            gate_ok, gate_reasons = gate.evaluate(qc, dq, strategy)
            rlist = list(gate_reasons)
            if res > cfg.constraint_tol:
                rlist.append("shared_constraint_tolerance_exceeded")
            if not gate_ok and not rlist:
                rlist.append("gate_rejected")
            passed, reasons = bool(gate_ok) and not rlist, tuple(rlist)
        cid = f"{strategy}:{idx}"
        cands.append(
            StrategyCandidate(cid, strategy, amp, dq, qc, res, passed, reasons)
        )
    return cands


def generate_and_qualify_nullspace_strategies(
    *,
    spec: SharedJacobianSpec,
    q_nominal: NDArray[np.floating],
    gate_evaluator: CandidateGateEvaluator,
    config: StrategyConfig | None = None,
    strategy_weights: Mapping[str, Sequence[float]] | None = None,
    strategy_directions: Mapping[str, Sequence[float]] | None = None,
    q_bounds: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
) -> NullspaceStrategyReport:
    """Compute ``ker(J_shared)``, generate gated body strategies, and report.

    ``strategy_directions`` lets a caller seed a strategy from an externally
    produced direction; such a direction is audited against ``ker(J_shared)``
    by :func:`shared_constraint_residual` instead of being trusted, so the
    ``shared_constraint_tolerance_exceeded`` gate is live, not decorative.
    """
    cfg = StrategyConfig() if config is None else config
    nq = len(spec.joint_names)
    q_nom = _arr(q_nominal, "q_nominal", 1)
    if q_nom.size != nq:
        raise ValueError(f"q_nominal length {q_nom.size} != {nq}")
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    if q_bounds is not None:
        lo, hi = _arr(q_bounds[0], "q_lo", 1), _arr(q_bounds[1], "q_hi", 1)
        shape_ok = lo.shape == q_nom.shape and hi.shape == q_nom.shape
        if not shape_ok or np.any(lo > hi) or np.any(q_nom < lo) or np.any(q_nom > hi):
            raise ValueError("q_bounds invalid or does not contain q_nominal")
        bounds = (lo, hi)
    j_shared = spec.stacked()
    analysis = analyze_grip_jacobian_nullspace(j_shared, singular_tol=spec.singular_tol)
    if analysis.is_singular and not cfg.allow_singular:
        raise ValueError(
            "rank-deficient shared Jacobian; local strategies refused "
            "(null-space columns are not a global feasibility proof)"
        )
    if analysis.basis.shape[1] < 1:
        raise ValueError("empty null-space basis; no underdetermined body DOFs")
    obs = _obs_from_analysis(spec.joint_names, analysis, j_shared)
    wmap = _infer_weights(spec.joint_names, spec.trunk_indices())
    if strategy_weights is not None:
        wmap = {
            str(k): _arr(v, f"weights[{k}]", 1) for k, v in strategy_weights.items()
        }
    seeded = {
        str(k): _unit(f"direction[{k}]", np.asarray(v, float), nq)
        for k, v in (strategy_directions or {}).items()
    }
    unknown = sorted(set(seeded) - set(wmap))
    if unknown:
        raise ValueError(f"strategy_directions names unknown strategies {unknown}")
    all_cands: list[StrategyCandidate] = []
    envs: dict[str, StrategyEnvelope] = {}
    gate = gate_evaluator
    j_norm = float(np.linalg.norm(j_shared, 2))
    for strat, w in wmap.items():
        if w.shape != (nq,) or np.any(w < 0.0):
            raise ValueError(f"invalid strategy weights for {strat!r}")
        d = seeded[strat] if strat in seeded else _weighted_dir(analysis.basis, w)
        sc = _qualify_strategy(strat, d, q_nom, j_shared, j_norm, gate, cfg, bounds)
        all_cands.extend(sc)
        envs[strat] = _build_envelope(strat, sc)
    ok = tuple(c for c in all_cands if c.passed)
    bad = tuple(c for c in all_cands if not c.passed)
    return NullspaceStrategyReport(
        obs,
        envs,
        tuple(all_cands),
        ok,
        bad,
        cfg.constraint_tol,
        bool(analysis.is_singular),
    )
