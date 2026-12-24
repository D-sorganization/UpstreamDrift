"""Reduced-k ZVCF null-space basis, QP optimizer, and benchmark harness (#13624)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError
from . import zvcf_v2
from .constrained_ztcf_zvcf import constraint_operators


class ZvcfNullspaceContractError(ContractViolationError, ValueError):
    """Contract violation in ZVCF null-space basis or optimization."""

    def __init__(self, message: str, value: object = None) -> None:
        super().__init__("zvcf-nullspace", message, value)


class ZvcfInfeasibleBoundsError(ZvcfNullspaceContractError):
    """Box torque bounds admit no ZVCF-consistent torque in the null space."""


class ZvcfSolverConvergenceError(ZvcfNullspaceContractError):
    """The active-set QP exhausted its iteration budget or failed its KKT postconditions."""


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceBasis:
    """Orthonormal right-nullspace basis of ``A = H(q) B(q)``."""

    a_op: np.ndarray
    null_basis: np.ndarray
    singular_values: np.ndarray
    rank: int
    nullity: int


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceProblem:
    """Pointwise ZVCF null-space QP specification (``zvcf/2``, ``z_up_rh``)."""

    m_mat: np.ndarray
    b_mat: np.ndarray
    j_c: np.ndarray
    a_zvcf: np.ndarray
    tau_particular: np.ndarray
    weight_mat: np.ndarray
    tau_prior: np.ndarray
    tau_min: np.ndarray
    tau_max: np.ndarray
    rcond: float = 1e-11
    frame_id: str = "z_up_rh"
    decomposition_id: str = "zvcf/2"


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceResult:
    """Optimal ZVCF-consistent torque and null-space coordinates."""

    tau_opt: np.ndarray
    null_coords: np.ndarray
    nullity: int
    objective_value: float
    zvcf_residual_inf: float
    is_box_active: bool


@dataclass(frozen=True, slots=True)
class ZvcfSolverBenchmarkReport:
    """Parity report: reduced-k vs full-nu KKT QP.

    The ``*_kkt_linear_ops`` fields are a ``(nd + nc) ** 3`` cost-model proxy
    summed over active-set iterations, not a measured operation count.
    """

    dim_full: int
    dim_nullspace: int
    max_tau_diff_inf: float
    objective_diff_abs: float
    nullspace_zvcf_residual_inf: float
    full_zvcf_residual_inf: float
    nullspace_kkt_linear_ops: int
    full_kkt_linear_ops: int
    median_nullspace_time_s: float
    median_full_time_s: float
    full_cold_start_objective_gap: float


_Err = ZvcfNullspaceContractError


def _f64(val: object, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    try:
        arr = np.array(
            zvcf_v2.real_array(val, name, shape), dtype=np.float64, copy=True
        )
    except (zvcf_v2.ZvcfNonFiniteInputError, zvcf_v2.ZvcfShapeMismatchError) as exc:
        raise _Err(str(exc)) from exc
    arr.flags.writeable = False
    return arr


def _spd(mat: np.ndarray, name: str) -> None:
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
        raise _Err(f"{name} must be nonempty square")
    scale = float(np.max(np.abs(mat))) if mat.size else 0.0
    if float(np.max(np.abs(mat - mat.T))) > 1e-12 * scale:
        raise _Err(f"{name} must be symmetric within 1e-12 relative to its norm")
    sym = 0.5 * (mat + mat.T)
    try:
        np.linalg.cholesky(sym)
    except np.linalg.LinAlgError as exc:
        raise _Err(f"{name} must be positive definite") from exc
    if float(np.linalg.cond(sym)) > 1e12:
        raise _Err(f"{name} condition number exceeds 1e12")


def _mag(*arrs: object) -> float:
    """Largest absolute component across ``arrs`` (0.0 when all empty)."""
    scale = 0.0
    for a in arrs:
        arr = np.asarray(a, dtype=np.float64)
        if arr.size:
            scale = max(scale, float(np.max(np.abs(arr))))
    return scale


def _eq_tol(
    rel: float, a_op: np.ndarray, sides: tuple[np.ndarray, ...], *taus: np.ndarray
) -> float:
    """Equality tolerance: ``rel`` of the two sides, floored at roundoff.

    A zero target makes both sides pure roundoff, so a purely relative test
    would reject valid solutions; the floor is the rounding error of ``A tau``.
    """
    norm = float(np.linalg.norm(a_op, np.inf)) if a_op.size else 0.0
    floor = 64.0 * float(np.finfo(np.float64).eps) * norm * _mag(*taus)
    return max(rel * _mag(*sides), floor)


def compute_zvcf_nullspace_basis(
    *, m_mat: np.ndarray, b_mat: np.ndarray, j_c: np.ndarray, rcond: float = 1e-11
) -> ZvcfNullspaceBasis:
    """Compute ``A = H B`` via KKT projector and its orthonormal SVD null basis."""
    if isinstance(rcond, (bool, np.bool_, str, bytes, np.ndarray)):
        raise _Err("rcond must be a finite float in (0, 1)")
    try:
        rcond_f = float(rcond)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _Err("rcond must be a finite float in (0, 1)") from exc
    if not np.isfinite(rcond_f) or not 0.0 < rcond_f < 1.0:
        raise _Err("rcond must be a finite float in (0, 1)")
    m = _f64(m_mat, "m_mat")
    _spd(m, "m_mat")
    nv = m.shape[0]
    b = _f64(b_mat, "b_mat")
    if b.ndim != 2 or b.shape[0] != nv or b.shape[1] < 1:
        raise _Err(f"b_mat must have shape ({nv}, nu>=1)")
    nu, j = b.shape[1], _f64(j_c, "j_c")
    if j.ndim != 2 or j.shape[1] != nv or j.shape[0] > nv:
        raise _Err(f"j_c must have shape (m<={nv}, {nv})")
    a_op = constraint_operators(m, j)[0] @ b
    _, s, vt = np.linalg.svd(a_op, full_matrices=True)
    # Relative to s_max alone: a bare floor (e.g. max(1.0, s_max)) mis-ranks
    # operators whose singular values are all far below 1.
    rank = int(np.sum(s > rcond_f * float(s[0]))) if s.size else 0
    n_mat = vt[rank:].T.copy() if rank < nu else np.zeros((nu, 0))
    for arr in (a_op, n_mat, s):
        arr.flags.writeable = False
    return ZvcfNullspaceBasis(a_op, n_mat, s, rank, nu - rank)


def _cyclic_feasible(
    n: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    z0: np.ndarray,
    scale: float,
    *,
    stall_limit: int | None = None,
) -> np.ndarray | None:
    nu, k = n.shape
    nsq = np.sum(n * n, axis=1)
    z, incs = z0.copy(), np.zeros((nu, k))
    ref, stale = np.inf, 0
    for _ in range(800):
        for i in range(nu):
            if nsq[i] > 1e-24:
                prev = z + incs[i]
                val = float(n[i] @ prev)
                z = prev + ((float(np.clip(val, lb[i], ub[i])) - val) / nsq[i]) * n[i]
                incs[i] = prev - z
        nz = n @ z
        viol = float(np.max(np.maximum(lb - nz, nz - ub)))
        if viol <= 1e-11 * max(scale, _mag(nz)):
            return z
        if stall_limit is not None:
            # Bail to the exact LP once the violation stops improving;
            # burning all 800 sweeps on a stalled narrow box is pure cost
            # (t33 profiling: ~39 s of 44 s, against a 60 s test timeout).
            if viol < 0.99 * ref:
                ref, stale = viol, 0
            else:
                stale += 1
                if stale >= stall_limit:
                    return None
    return None


def _lp_feasible(
    n: np.ndarray, lb: np.ndarray, ub: np.ndarray, scale: float
) -> np.ndarray | None:
    """Phase-1 LP feasibility point for ``lb <= n z <= ub`` (HiGHS).

    Cyclic projections converge only linearly and stall on narrow boxes,
    falsely reporting infeasibility. The LP decides feasibility in
    variables centred on the projected box midpoint and scaled by the
    remaining box distance, so narrow boxes stay well conditioned; its point
    is then polished by the cyclic sweeps. Returns ``None`` only when the LP
    reports the box empty.
    """
    from scipy.optimize import linprog

    centre = n.T @ (0.5 * (lb + ub))
    mid = n @ centre
    # The floor keeps roundoff from being magnified when the box has no width.
    s = max(_mag(lb - mid, ub - mid), 1e-9 * scale) or 1.0
    res = linprog(
        np.zeros(n.shape[1]),
        A_ub=np.vstack([n, -n]),
        b_ub=np.concatenate([ub - mid, mid - lb]) / s,
        bounds=(None, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if res.status == 2:
        return None
    if res.status != 0 or res.x is None:
        raise ZvcfSolverConvergenceError(f"Feasibility LP failed: {res.message}")
    return centre + s * np.asarray(res.x, dtype=np.float64)


def _find_z(
    n: np.ndarray, lb: np.ndarray, ub: np.ndarray, z0: np.ndarray
) -> np.ndarray:
    nu, k = n.shape
    nsq = np.sum(n * n, axis=1)
    bound_tol = 1e-12 * _mag(lb, ub, z0)
    if np.any((nsq <= 1e-24) & ((lb > bound_tol) | (ub < -bound_tol))):
        raise ZvcfInfeasibleBoundsError("Fixed actuator row violates bounds")
    # A zero-width box at the particular torque has lb = ub = 0, so the start
    # point must anchor the scale or roundoff in ``nz`` is never acceptable.
    scale = _mag(lb, ub, z0)
    z = _cyclic_feasible(n, lb, ub, z0, scale, stall_limit=40)
    if z is not None:
        return z
    z_lp = _lp_feasible(n, lb, ub, scale)
    if z_lp is None:
        raise ZvcfInfeasibleBoundsError("No ZVCF-consistent torque satisfies bounds")
    z = _cyclic_feasible(n, lb, ub, z_lp, scale)
    if z is not None:
        return z
    nz = n @ z_lp
    if float(np.max(np.maximum(lb - nz, nz - ub))) <= 1e-11 * max(scale, _mag(nz)):
        return z_lp
    raise ZvcfInfeasibleBoundsError("No ZVCF-consistent torque satisfies bounds")


def _box_qp(
    q: np.ndarray,
    g: np.ndarray,
    a_eq: np.ndarray,
    c: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    x0: np.ndarray,
    *,
    max_iter: int | None = None,
    scale: float = 0.0,
) -> tuple[np.ndarray, int]:
    lb, ub = bounds
    a_in, b_in = np.vstack([-c, c]), np.concatenate([-lb, ub])
    nd, neq, m = q.shape[0], a_eq.shape[0], a_in.shape[0]
    x, ops = x0.copy(), 0
    w: list[int] = []
    seen: set[tuple[tuple[int, ...], bytes]] = set()
    for _ in range(max(40, 3 * m) if max_iter is None else max_iter):
        a_w = a_in[w] if w else np.zeros((0, nd))
        a_c = np.vstack([a_eq, a_w]) if neq + len(w) else np.zeros((0, nd))
        nc = a_c.shape[0]
        kkt = np.block([[q, a_c.T], [a_c, np.zeros((nc, nc))]])
        rhs = np.concatenate([-(q @ x + g), np.zeros(nc)])
        if kkt.shape[0] and np.linalg.matrix_rank(kkt) < kkt.shape[0]:
            raise ZvcfSolverConvergenceError("KKT system is rank deficient")
        try:
            sol = np.linalg.solve(kkt, rhs) if kkt.shape[0] else np.zeros(0)
        except np.linalg.LinAlgError as exc:
            raise ZvcfSolverConvergenceError("KKT system is singular") from exc
        ops += int((nd + nc) ** 3)
        d, mu = sol[:nd], sol[nd + neq :]
        if float(np.max(np.abs(d))) <= 1e-12 * max(scale, _mag(x, x0, lb, ub)):
            if not w or float(np.min(mu)) >= -1e-10 * _mag(g, q @ x):
                _check_kkt(q, g, a_eq, a_c, (a_in, b_in), (x, x0), sol[nd:], scale)
                return x, ops
            w.pop(int(np.argmin(mu)))
            continue
        ad = a_in @ d
        mask = (ad > 1e-13 * _mag(ad)) & ~np.isin(np.arange(m), w)
        alpha, blk = 1.0, -1
        if np.any(mask):
            denom = np.where(mask, ad, 1.0)
            steps = np.where(mask, np.maximum(0.0, (b_in - a_in @ x) / denom), np.inf)
            cand = int(np.argmin(steps))
            if float(steps[cand]) < 1.0:
                alpha, blk = float(steps[cand]), cand
        x = x + alpha * d
        added = False
        if blk >= 0:
            if np.linalg.matrix_rank(np.vstack([a_c, a_in[blk : blk + 1]])) > nc:
                w.append(blk)
                added = True
        if blk < 0 or added:
            seen.discard((tuple(w), x.tobytes()))
            continue
        # Degenerate stall: the blocking constraint is linearly dependent
        # on the working set, so it cannot be added and alpha == 0 repeats
        # forever (exact-head review at 70df613d). The iterate may already
        # be the optimum -- accept it only through the same KKT gate used
        # at stationarity; otherwise drop the least-favourable working
        # constraint (smallest multiplier) to break the cycle.
        try:
            _check_kkt(q, g, a_eq, a_c, (a_in, b_in), (x, x0), sol[nd:], scale)
            return x, ops
        except ZvcfSolverConvergenceError:
            pass
        state = (tuple(w), x.tobytes())
        if state in seen or not w:
            raise ZvcfSolverConvergenceError(
                "Active-set QP stalled on a dependent blocking constraint"
            )
        seen.add(state)
        w.pop(int(np.argmin(mu)))
    raise ZvcfSolverConvergenceError("Active-set QP exhausted its iteration budget")


def _check_kkt(
    q: np.ndarray,
    g: np.ndarray,
    a_eq: np.ndarray,
    a_c: np.ndarray,
    ineq: tuple[np.ndarray, np.ndarray],
    iterate: tuple[np.ndarray, np.ndarray],
    lam: np.ndarray,
    scale: float = 0.0,
) -> None:
    """Fail closed unless ``x`` is box-feasible, equality-preserving and stationary."""
    a_in, b_in = ineq
    x, x0 = iterate
    if float(np.max(a_in @ x - b_in)) > 1e-9 * max(scale, _mag(b_in, a_in @ x)):
        raise ZvcfSolverConvergenceError("Active-set result violates the box")
    if a_eq.shape[0] and float(np.max(np.abs(a_eq @ (x - x0)))) > _eq_tol(
        1e-9, a_eq, (a_eq @ x, a_eq @ x0), x, x0
    ):
        raise ZvcfSolverConvergenceError("Active-set result left the equality set")
    stationarity = float(np.max(np.abs(q @ x + g + a_c.T @ lam), initial=0.0))
    if stationarity > 1e-8 * _mag(g, q @ x, a_c.T @ lam):
        raise ZvcfSolverConvergenceError(f"KKT stationarity residual {stationarity}")


def _pinned_coords(
    basis: ZvcfNullspaceBasis, a_zvcf: np.ndarray, tp: np.ndarray, pin: np.ndarray
) -> np.ndarray | None:
    """Project the single torque of a fully pinned box onto the null space.

    Feasibility is a projection, not an iterative search, so the outcome does
    not depend on the null basis LAPACK returned. Returns ``None`` when the
    projection misses the pin; raises if the pin violates the ZVCF equality.
    """
    recon = basis.a_op @ pin
    if float(np.max(np.abs(recon - a_zvcf))) > _eq_tol(
        1e-10, basis.a_op, (recon, a_zvcf), pin, tp
    ):
        raise ZvcfInfeasibleBoundsError("Pinned torque violates the ZVCF equality")
    n = basis.null_basis
    z = n.T @ (pin - tp)
    if float(np.max(np.abs(tp + n @ z - pin))) <= 1e-11 * _mag(pin, tp):
        return z
    return None


def _opt_ops(p: ZvcfNullspaceProblem) -> tuple[Any, ...]:
    if p.frame_id != "z_up_rh" or p.decomposition_id != "zvcf/2":
        raise _Err(
            f"Invalid frame/decomposition: {p.frame_id!r}, {p.decomposition_id!r}"
        )
    basis = compute_zvcf_nullspace_basis(
        m_mat=p.m_mat, b_mat=p.b_mat, j_c=p.j_c, rcond=p.rcond
    )
    nv, nu = basis.a_op.shape
    a_zvcf = _f64(p.a_zvcf, "a_zvcf", (nv,))
    w = _f64(p.weight_mat, "weight_mat", (nu, nu))
    _spd(w, "weight_mat")
    keys = ("tau_particular", "tau_prior", "tau_min", "tau_max")
    tp, tpr, tmin, tmax = (_f64(getattr(p, k), k, (nu,)) for k in keys)
    if not np.all(tmin <= tmax):
        raise _Err("tau_min must be <= tau_max elementwise")
    recon = basis.a_op @ tp
    if float(np.max(np.abs(recon - a_zvcf))) > _eq_tol(
        1e-10, basis.a_op, (recon, a_zvcf), tp
    ):
        raise _Err("tau_particular does not reconstruct a_zvcf within 1e-10 relative")
    k = basis.nullity
    if k == 0:
        btol = 1e-12 * _mag(tp, tmin, tmax)
        if np.any(tp < tmin - btol) or np.any(tp > tmax + btol):
            raise ZvcfInfeasibleBoundsError("Zero-nullity bounds violated")
        tau_opt, z_opt, active, ops = np.array(tp, copy=True), np.zeros(0), False, 0
    else:
        n = basis.null_basis
        qr = n.T @ w @ n
        qz, gz = 0.5 * (qr + qr.T), n.T @ w @ (tp - tpr)
        z_u, ops = -np.linalg.solve(qz, gz), int(k**3)
        tu = tp + n @ z_u
        utol = 1e-12 * _mag(tu, tmin, tmax)
        if np.all(tu >= tmin - utol) and np.all(tu <= tmax + utol):
            z_opt, active = z_u, False
        else:
            z_pin = (
                _pinned_coords(basis, a_zvcf, tp, tmin)
                if np.array_equal(tmin, tmax)
                else None
            )
            if z_pin is not None:
                z_opt, active = z_pin, True
            else:
                lb, ub = tmin - tp, tmax - tp
                z0 = _find_z(n, lb, ub, z_u)
                z_opt, a_ops = _box_qp(
                    qz, gz, np.zeros((0, k)), n, (lb, ub), z0, scale=_mag(z_u)
                )
                ops, active = ops + a_ops, True
        tau_opt = np.array(tp + n @ z_opt, copy=True)
    df = tau_opt - tpr
    obj = float(0.5 * (df @ w @ df))
    a_tau = basis.a_op @ tau_opt
    res = float(np.max(np.abs(a_tau - a_zvcf)))
    if not np.isfinite(tau_opt).all() or res > _eq_tol(
        1e-11, basis.a_op, (a_tau, a_zvcf), tau_opt, tp, tpr
    ):
        raise _Err("Postcondition failed: ZVCF relative residual exceeded 1e-11")
    box_tol = 1e-9 * _mag(tau_opt, tmin, tmax)
    if np.any(tau_opt < tmin - box_tol) or np.any(tau_opt > tmax + box_tol):
        raise _Err("Postcondition failed: tau_opt violates the torque box")
    tau_opt.flags.writeable, z_opt.flags.writeable = False, False
    out = ZvcfNullspaceResult(tau_opt, z_opt, k, obj, res, active)
    return out, ops, basis, a_zvcf, w, tpr, tmin, tmax


def optimize_zvcf_nullspace(problem: ZvcfNullspaceProblem) -> ZvcfNullspaceResult:
    """Solve the reduced-k ZVCF null-space QP with box bounds."""
    res: ZvcfNullspaceResult = _opt_ops(problem)[0]
    return res


def benchmark_nullspace_vs_full_solver(
    problem: ZvcfNullspaceProblem, *, n_repeats: int = 5
) -> ZvcfSolverBenchmarkReport:
    """Compare reduced-k null-space QP against full-nu KKT QP."""
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise _Err("n_repeats must be an integer >= 1")
    nt, ft, n_ops, f_ops = [], [], 0, 0
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        n_res, n_ops, basis, a_zvcf, w, tpr, tmin, tmax = _opt_ops(problem)
        nt.append(time.perf_counter() - t0)
        nu, r = w.shape[0], basis.rank
        _, sv, vt = np.linalg.svd(basis.a_op, full_matrices=False)
        a_eq = np.diag(sv[:r]) @ vt[:r] if r > 0 else np.zeros((0, nu))
        t1 = time.perf_counter()
        x0 = _cold_start(problem, basis, tmin, tmax)
        tau_f, f_ops = _box_qp(w, -w @ tpr, a_eq, np.eye(nu), (tmin, tmax), x0)
        ft.append(time.perf_counter() - t1)
    obj = lambda t: float(0.5 * ((t - tpr) @ w @ (t - tpr)))  # noqa: E731
    obj_f = obj(tau_f)
    d_tau = float(np.max(np.abs(n_res.tau_opt - tau_f)))
    d_obj = abs(n_res.objective_value - obj_f)
    a_f = basis.a_op @ tau_f
    res_f = float(np.max(np.abs(a_f - a_zvcf)))
    f_box_tol = 1e-9 * _mag(tau_f, tmin, tmax)
    if (
        res_f > _eq_tol(1e-11, basis.a_op, (a_f, a_zvcf), tau_f, tpr)
        or np.any(tau_f < tmin - f_box_tol)
        or np.any(tau_f > tmax + f_box_tol)
    ):
        raise _Err("Full-nu reference left the ZVCF equality set or the torque box")
    obj_tol = 1e-9 * _mag(np.array([n_res.objective_value, obj_f]))
    if obj_f > n_res.objective_value + obj_tol:
        raise _Err("Full-nu reference is worse than the reduced-k optimum")
    m_n, m_f = float(np.median(nt)), float(np.median(ft))
    args = (nu, n_res.nullity, d_tau, d_obj, n_res.zvcf_residual_inf, res_f)
    return ZvcfSolverBenchmarkReport(*args, n_ops, f_ops, m_n, m_f, obj(x0) - obj_f)


def _cold_start(
    problem: ZvcfNullspaceProblem,
    basis: ZvcfNullspaceBasis,
    tmin: np.ndarray,
    tmax: np.ndarray,
) -> np.ndarray:
    """Feasible projection of the box centre: independent of the reduced-k answer."""
    tp = _f64(problem.tau_particular, "tau_particular", tmin.shape)
    n = basis.null_basis
    if basis.nullity == 0:
        return np.array(tp, copy=True)
    centre = n.T @ (0.5 * (tmin + tmax) - tp)
    return np.asarray(
        tp + n @ _find_z(n, tmin - tp, tmax - tp, centre), dtype=np.float64
    )
