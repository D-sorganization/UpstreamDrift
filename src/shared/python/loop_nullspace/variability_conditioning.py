"""Sample-covariance conditioning and multi-swing aggregation (NSX-97 / #12726).

Pure numerical seam for the MOSAIC variability consumer: PSD shrinkage
conditioning, rank-robust UCM/TNC SVD fallbacks, Huygens-Steiner batch
pooling.  Guards are explicit ``if ... raise`` chains (``python -O``-active);
inputs are traversed iteratively and never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError

MAX_ABS_COORD_F64: float = 1.0e150
MAX_CONTAINER_DEPTH: int = 16
CLOSURE_RTOL: float = 1.0e-12


class VariabilityConditioningError(ContractViolationError, ValueError):
    """Base fail-closed DbC error of the #12726 conditioning seam."""

    def __init__(self, msg: str, val: object = None, *, ctype: str = "dbc") -> None:
        super().__init__(ctype, msg, val)


class CyclicOrInvalidInputError(VariabilityConditioningError):
    """Non-numeric, bool, cyclic, over-deep, non-finite or overflow input (PRE-01)."""


class SwingEnsembleAlignmentError(VariabilityConditioningError):
    """Frame, units or ensemble geometry mismatch: counts, shapes, phases (PRE-02)."""


class CovarianceConditioningError(VariabilityConditioningError):
    """Covariance not symmetric/PSD-able or conditioning knobs infeasible (PRE-03)."""


@dataclass(frozen=True, slots=True)
class ConditionedCovarianceResult:
    """PSD-conditioned covariance ``sigma`` (n, n) with spectral diagnostics."""

    sigma: np.ndarray
    min_eig: float
    max_eig: float
    condition_number: float
    shrinkage_alpha: float
    trace_var: float
    frame_id: str = "z_up_rh"
    units: str = "SI"


@dataclass(frozen=True, slots=True)
class ConditionedUcmPartition:
    """UCM/orthogonal variance partition of a conditioned covariance (POST-01)."""

    p_ucm: np.ndarray
    p_ort: np.ndarray
    effective_rank: int
    d_ucm: int
    d_ort: int
    v_ucm: float
    v_ort: float
    v_tot: float
    v_ucm_per_dof: float | None
    v_ort_per_dof: float | None
    v_tot_per_dof: float
    delta_v: float | None
    fallback_mode: str


@dataclass(frozen=True, slots=True)
class MultiSwingAggregationSummary:
    """Pooled multi-swing scatter and phase-weighted TNC aggregate (POST-02)."""

    n_swings: int
    n_phases: int
    n_dof: int
    pooled_mean: np.ndarray
    pooled_cov: np.ndarray
    within_scatter: np.ndarray
    between_scatter: np.ndarray
    tnc_tolerance: float
    tnc_noise: float
    tnc_covariation: float
    tnc_delta_r: float
    frame_id: str = "z_up_rh"
    units: str = "SI"


# fmt: off
def _leaf_float(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CyclicOrInvalidInputError(f"{label}: {type(value).__name__} is not real numeric data")
        raise CyclicOrInvalidInputError(f"{label}: {type(value).__name__} is not real numeric data")
    try:
        out = float(value)
    except OverflowError as exc:
        raise CyclicOrInvalidInputError(f"{label}: integer overflows float64") from exc
    if not np.isfinite(out) or abs(out) > MAX_ABS_COORD_F64:
        raise CyclicOrInvalidInputError(f"{label}: non-finite or beyond magnitude budget")
    return out


def _clean_numeric(value: Any, label: str) -> np.ndarray:
    """Coerce nested numeric data to a fresh finite float64 array (PRE-01).

    Sequences, mappings and object arrays are walked with an explicit LIFO
    stack of ``(node, depth, ancestor-ids)`` frames; cycles or depth > 16 raise.
    """
    if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
        arr = np.array(value, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(arr)) or bool(np.any(np.abs(arr) > MAX_ABS_COORD_F64)):
            raise CyclicOrInvalidInputError(f"{label}: non-finite or oversized entries")
        return arr
    root: list[Any] = []
    stack: list[tuple[Any, int, frozenset[int], list[Any]]] = [(value, 0, frozenset(), root)]
    while stack:
        node, depth, anc, out = stack.pop()
        if isinstance(node, np.ndarray) and node.dtype.kind != "O":
            raise CyclicOrInvalidInputError(f"{label}: ndarray dtype {node.dtype} rejected")
        if not isinstance(node, (list, tuple, dict, np.ndarray)):
            out.append(_leaf_float(node, label))
            continue
        if id(node) in anc or depth > MAX_CONTAINER_DEPTH:
            raise CyclicOrInvalidInputError(f"{label}: cyclic or over-deep container")
        branch: list[Any] = []
        out.append(branch)
        if isinstance(node, dict):
            kids = list(node.values())
        elif isinstance(node, np.ndarray) and node.ndim == 0:
            kids = [node.item()]
        else:
            kids = list(node)
        anc = anc | {id(node)}
        for kid in reversed(kids):
            stack.append((kid, depth + 1, anc, branch))
    try:
        return np.asarray(root, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CyclicOrInvalidInputError(f"{label}: ragged or non-numeric structure") from exc


def _pos_float(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CyclicOrInvalidInputError(f"{label} must be a real number")
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise CovarianceConditioningError(f"{label} must be finite and > 0, got {value!r}")
    return out


def _psd(sym: np.ndarray, psd_tol: float) -> np.ndarray:
    asym = float(np.max(np.abs(sym - sym.T)))
    if asym > 1.0e-10 * max(1.0, float(np.max(np.abs(sym)))):
        raise CovarianceConditioningError(f"covariance not symmetric (asymmetry {asym:g})")
    vals, vecs = np.linalg.eigh(0.5 * (sym + sym.T))
    if float(vals[0]) < -psd_tol:
        raise CovarianceConditioningError(f"covariance indefinite (lambda_min {float(vals[0]):g})")
    out = (vecs * np.where(vals > 0.0, vals, 0.0)) @ vecs.T
    return 0.5 * (out + out.T)


def condition_sample_covariance(
    samples_or_cov: Any, *, is_covariance: bool = False, shrinkage: float = 0.0,
    kappa_max: float = 1.0e10, psd_tol: float = 1.0e-12,
    frame_id: str = "z_up_rh", units: str = "SI",
) -> ConditionedCovarianceResult:
    """Condition ``(M, n)`` samples or an ``(n, n)`` covariance to PSD + kappa.

    DBC-12726-C-PRE-02/03 chain: hygiene scan, frame/geometry gates, symmetry
    check, eigenvalue clipping, trace-preserving shrinkage
    ``(1-a) S + a tr(S)/n I``, condition-number ceiling; ``sigma`` is read-only.
    """
    if frame_id != "z_up_rh" or units != "SI":
        raise SwingEnsembleAlignmentError(f"frame/units must be z_up_rh/SI, got {frame_id}/{units}")
    if not isinstance(is_covariance, bool):
        raise CyclicOrInvalidInputError("is_covariance must be a bool")
    if isinstance(shrinkage, (bool, np.bool_)) or not isinstance(shrinkage, (int, float, np.integer, np.floating)):
        raise CyclicOrInvalidInputError("shrinkage must be a real number")
    alpha = float(shrinkage)
    psd_tol = _pos_float(psd_tol, "psd_tol")
    kappa_max = _pos_float(kappa_max, "kappa_max")
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0 or kappa_max < 1.0:
        raise CovarianceConditioningError("need 0 <= shrinkage <= 1 and kappa_max >= 1")
    raw = _clean_numeric(samples_or_cov, "samples_or_cov")
    if raw.ndim != 2 or min(raw.shape) < 1:
        raise SwingEnsembleAlignmentError("samples_or_cov must be a non-empty 2-D matrix")
    if is_covariance and raw.shape[0] != raw.shape[1]:
        raise SwingEnsembleAlignmentError("covariance must be square (n, n)")
    if not is_covariance and raw.shape[0] < 2:
        raise SwingEnsembleAlignmentError("need >= 2 samples for a covariance")
    cov = raw if is_covariance else np.atleast_2d(np.cov(raw, rowvar=False, ddof=1))
    psd = _psd(cov, psd_tol)
    n = int(psd.shape[0])
    trace_var = float(np.trace(psd))
    sigma = (1.0 - alpha) * psd + (alpha * trace_var / n) * np.eye(n)
    sigma = 0.5 * (sigma + sigma.T) + 0.0
    eigs = np.linalg.eigvalsh(sigma)
    lo, hi = float(eigs[0]), float(eigs[-1])
    kappa = hi / max(lo, 1.0e-15) if hi > 0.0 else 0.0
    if hi > 0.0 and kappa > kappa_max:
        raise CovarianceConditioningError(f"condition number {kappa:.3e} exceeds {kappa_max:.3e}")
    sigma.flags.writeable = False
    return ConditionedCovarianceResult(
        sigma, lo, hi, kappa, alpha, trace_var, frame_id, units)


def partition_conditioned_ucm(
    jacobian: Any, conditioned_cov: ConditionedCovarianceResult, *,
    abs_tol: float = 1.0e-12, rel_tol: float = 1.0e-12,
) -> ConditionedUcmPartition:
    """Split the conditioned covariance about ``ker(jacobian)`` via SVD.

    Cutoff ``max(abs_tol, rel_tol * sigma_max)`` sets the effective rank and
    fallback mode: ZERO_RANK_FALLBACK (r=0), FULL_RANK_ZERO_NULLITY (r=n),
    NOMINAL_REDUNDANT (r=m<n) or RANK_DEFICIENT_TRUNCATED.  POST-01 invariants
    (projector symmetry/idempotency/orthogonality/unity, trace closure,
    per-DOF conservation) are enforced; ``delta_v`` is None on empty pools.
    """
    if not isinstance(conditioned_cov, ConditionedCovarianceResult):
        raise CyclicOrInvalidInputError("conditioned_cov must be a ConditionedCovarianceResult")
    jac = _clean_numeric(jacobian, "jacobian")
    if jac.ndim != 2 or min(jac.shape) < 1:
        raise SwingEnsembleAlignmentError("jacobian must be a non-empty 2-D matrix")
    m, n = int(jac.shape[0]), int(jac.shape[1])
    sigma = conditioned_cov.sigma
    if sigma.shape != (n, n):
        raise SwingEnsembleAlignmentError(f"jacobian columns {n} differ from sigma {sigma.shape}")
    abs_tol = _pos_float(abs_tol, "abs_tol")
    rel_tol = _pos_float(rel_tol, "rel_tol")
    _, svals, vt = np.linalg.svd(jac, full_matrices=True)
    smax = float(svals[0]) if svals.size else 0.0
    r = int(np.count_nonzero(svals > max(abs_tol, rel_tol * smax)))
    q = vt[:r, :].T @ vt[:r, :]
    p_ort = 0.5 * (q + q.T) + 0.0
    p_ucm = np.eye(n) - p_ort
    p_ucm.flags.writeable = False
    p_ort.flags.writeable = False
    resid = max(float(np.max(np.abs(t))) for t in (p_ucm - p_ucm.T, p_ort - p_ort.T,
                p_ucm @ p_ucm - p_ucm, p_ort @ p_ort - p_ort, p_ucm @ p_ort,
                p_ucm + p_ort - np.eye(n)))
    if resid > CLOSURE_RTOL:
        raise CovarianceConditioningError(f"projector algebra violated ({resid:.1e})")
    mode = ("ZERO_RANK_FALLBACK" if r == 0 else "FULL_RANK_ZERO_NULLITY" if r == n
            else "NOMINAL_REDUNDANT" if r == m else "RANK_DEFICIENT_TRUNCATED")
    d_ucm, d_ort = n - r, r
    v_ucm = float(np.trace(p_ucm @ sigma @ p_ucm))
    v_ort = float(np.trace(p_ort @ sigma @ p_ort))
    v_tot = float(np.trace(sigma))
    if abs((v_ucm + v_ort) - v_tot) > CLOSURE_RTOL * max(1.0, v_tot):
        raise CovarianceConditioningError("UCM trace partition fails to close")
    v_tot_per_dof = v_tot / n
    v_ucm_per_dof = v_ucm / d_ucm if d_ucm else None
    v_ort_per_dof = v_ort / d_ort if d_ort else None
    delta_v: float | None = None
    if v_ucm_per_dof is not None and v_ort_per_dof is not None:
        if abs(d_ucm * v_ucm_per_dof + d_ort * v_ort_per_dof - n * v_tot_per_dof) > CLOSURE_RTOL * max(1.0, v_tot):
            raise CovarianceConditioningError("per-DOF variance conservation violated")
        delta_v = (v_ucm_per_dof - v_ort_per_dof) / v_tot_per_dof if v_tot_per_dof else 0.0
    return ConditionedUcmPartition(
        p_ucm, p_ort, r, d_ucm, d_ort, v_ucm, v_ort, v_tot,
        v_ucm_per_dof, v_ort_per_dof, v_tot_per_dof, delta_v, mode)


def aggregate_multiswing_variability(
    swing_batches: Any, phase_tnc_rows: Any, *, phase_weights: Any | None = None,
    phase_index: int = -1, frame_id: str = "z_up_rh", units: str = "SI",
) -> MultiSwingAggregationSummary:
    """Pool ``(M_b, T, n)`` swing batches and phase-weight ``(T, 4)`` TNC rows.

    Enforces a common ``(T, n)`` geometry, ``sum(M_b) >= 2`` and per-phase
    ``T + N + C = dR`` closure (DBC-12726-C-POST-02); pooled scatter obeys
    Huygens-Steiner ``(M-1) Sigma = W_in + W_out`` and arrays are read-only.
    """
    if frame_id != "z_up_rh" or units != "SI":
        raise SwingEnsembleAlignmentError(f"frame/units must be z_up_rh/SI, got {frame_id}/{units}")
    if isinstance(phase_index, (bool, np.bool_)) or not isinstance(phase_index, (int, np.integer)):
        raise CyclicOrInvalidInputError("phase_index must be a non-bool integer")
    target = int(phase_index)
    if not isinstance(swing_batches, (list, tuple)):
        raise CyclicOrInvalidInputError("swing_batches must be a sequence of batches")
    if len(swing_batches) < 1:
        raise SwingEnsembleAlignmentError("swing_batches is empty")
    cleaned: list[np.ndarray] = []
    shape = (-1, -1)
    for idx, batch in enumerate(swing_batches):
        arr = _clean_numeric(batch, f"swing_batches[{idx}]")
        if arr.ndim != 3 or min(arr.shape) < 1:
            raise SwingEnsembleAlignmentError(f"swing_batches[{idx}] must be (M_b, T, n)")
        if idx and arr.shape[1:] != shape:
            raise SwingEnsembleAlignmentError(f"swing_batches[{idx}] ragged against {shape}")
        shape = (int(arr.shape[1]), int(arr.shape[2]))
        cleaned.append(arr)
    n_swings = sum(int(a.shape[0]) for a in cleaned)
    n_phases, n_dof = shape
    if n_swings < 2:
        raise SwingEnsembleAlignmentError("need >= 2 pooled swings for a covariance")
    target = target + n_phases if target < 0 else target
    if not 0 <= target < n_phases:
        raise SwingEnsembleAlignmentError(f"phase_index {phase_index} outside T={n_phases}")
    tnc = _clean_numeric(phase_tnc_rows, "phase_tnc_rows")
    if tnc.ndim != 2 or tnc.shape != (n_phases, 4):
        raise SwingEnsembleAlignmentError(f"phase_tnc_rows must be ({n_phases}, 4)")
    if bool(np.any(np.abs((tnc[:, 0] + tnc[:, 1] + tnc[:, 2]) - tnc[:, 3]) > CLOSURE_RTOL * np.maximum(1.0, np.abs(tnc[:, 3])))):
        raise SwingEnsembleAlignmentError("phase TNC rows are not additive within tolerance")
    if phase_weights is None:
        weights: np.ndarray = np.full(n_phases, 1.0 / n_phases)
    else:
        w = _clean_numeric(phase_weights, "phase_weights")
        if w.ndim != 1 or w.shape[0] != n_phases or np.any(w < 0.0) or not float(np.sum(w)) > 0.0:
            raise SwingEnsembleAlignmentError("phase_weights need length T, >= 0, sum > 0")
        weights = w / float(np.sum(w))
    pooled = np.vstack([a[:, target, :] for a in cleaned])
    pooled_cov = np.atleast_2d(np.cov(pooled, rowvar=False, ddof=1))
    mu = pooled.mean(axis=0)
    within = np.zeros_like(pooled_cov)
    between = np.zeros_like(pooled_cov)
    for batch in cleaned:
        samples = batch[:, target, :]
        m_b = int(samples.shape[0])
        centre = samples.mean(axis=0) - mu
        if m_b > 1:  # a lone sample adds no within-scatter, no NaN covariance
            within += (m_b - 1) * np.atleast_2d(np.cov(samples, rowvar=False, ddof=1))
        between += m_b * np.outer(centre, centre)
    pooled_mean = np.mean(np.concatenate(cleaned, axis=0), axis=0)
    agg = weights @ tnc
    arrays = tuple(a + 0.0 for a in (pooled_mean, pooled_cov, within, between))
    for a in arrays:
        a.flags.writeable = False
    return MultiSwingAggregationSummary(
        n_swings, n_phases, n_dof, arrays[0], arrays[1], arrays[2], arrays[3],
        float(agg[0]), float(agg[1]), float(agg[2]), float(agg[3]), frame_id, units)
# fmt: on
