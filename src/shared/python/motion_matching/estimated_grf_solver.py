"""Clarabel solve of the estimated ground-reaction wrench problem (#18083, WP7b).

Each foot wrench ``(F, tau)`` (SI, ``z_up_rh``) about its origin ``p`` minimizes
``0.5 * sum ||w - w_ref||^2`` with ``sum (F, tau + p x F) = W_target``,
``||(Fx, Fy)|| <= mu Fz``, the centre of pressure ``(-tau_y, tau_x) / Fz`` inside
the convex support polygon (linear in the wrench, so ``Fz = 0`` is regular) and
``|tau_z| <= tau_z_max``. Swing feet carry nothing; infeasibility gives NaN forces.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib
import math
from numbers import Real
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.shared.python.loop_nullspace import solvers
from src.shared.python.motion_matching.estimated_grf_problem import (
    ConicProblemBundle,
    ConicResidualReport,
    evaluate_problem_residuals,
)

CEILING = 1e-6  # N, m, N·m, and relative dynamics residual
_SOLVER_TOL, _FZ_EPS_N = 1e-9, 1e-6  # below _FZ_EPS_N a foot has no CoP


class SolverUnavailable(RuntimeError):
    """Clarabel cannot be imported."""

    code = "SOLVER_UNAVAILABLE"


class EstimatedGRFPayloadError(ValueError):
    """Invalid problem data, identified by ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


class EstimatedGRFSolveStatus(str, Enum):
    OPTIMAL = "optimal"
    ALMOST_SOLVED = "almost_solved"
    PRIMAL_INFEASIBLE = "primal_infeasible"
    DUAL_INFEASIBLE = "dual_infeasible"
    MAX_ITERATIONS = "max_iterations"
    NUMERICAL_ERROR = "numerical_error"


_Status = EstimatedGRFSolveStatus
_SOLVED = (_Status.OPTIMAL, _Status.ALMOST_SOLVED)
_RAW_STATUS = {
    "Solved": _Status.OPTIMAL,
    "AlmostSolved": _Status.ALMOST_SOLVED,
    "PrimalInfeasible": _Status.PRIMAL_INFEASIBLE,
    "AlmostPrimalInfeasible": _Status.PRIMAL_INFEASIBLE,
    "DualInfeasible": _Status.DUAL_INFEASIBLE,
    "AlmostDualInfeasible": _Status.DUAL_INFEASIBLE,
    "MaxIterations": _Status.MAX_ITERATIONS,
}


def _array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Read-only finite float64 copy of ``value``; ``-1`` matches any length."""
    raw = np.asarray(value, dtype=object)
    if raw.ndim != len(shape) or any(
        want not in (-1, have) for want, have in zip(shape, raw.shape, strict=True)
    ):
        raise EstimatedGRFPayloadError("BAD_SHAPE", f"{name} must have shape {shape}")
    out = np.empty(raw.shape, dtype=np.float64)
    for index, item in np.ndenumerate(raw):
        if isinstance(item, (bool, np.bool_)):
            raise EstimatedGRFPayloadError("BOOL_NOT_NUMERIC", f"{name} holds a bool")
        if not isinstance(item, Real):
            raise EstimatedGRFPayloadError("NOT_NUMERIC", f"{name} is not numeric")
        try:
            out[index] = float(item)
        except OverflowError:
            out[index] = math.inf
    if not np.all(np.isfinite(out)):
        raise EstimatedGRFPayloadError("NON_FINITE_VALUE", f"{name} must be finite")
    out.flags.writeable = False
    return out


def _non_negative(value: Any, name: str) -> float:
    out = float(_array(value, name, ()))
    if out < 0.0:
        raise EstimatedGRFPayloadError("INVALID_PHYSICAL_BOUND", f"{name} < 0")
    return out


def _halfspaces(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit outward normals ``a`` and offsets ``b`` with ``a @ xy <= b`` inside."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals, np.sum(normals * polygon, axis=1)


@dataclass(frozen=True, slots=True)
class FootContactSpec:
    """One foot; the polygon is strictly convex, counter-clockwise, about origin."""

    foot_id: str
    contact_origin_m: np.ndarray
    support_polygon_xy_m: np.ndarray
    friction_mu: float
    tau_z_max_nm: float
    in_contact: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.in_contact, bool):
            raise EstimatedGRFPayloadError("NOT_BOOL", "in_contact must be a bool")
        origin = _array(self.contact_origin_m, "contact_origin_m", (3,))
        polygon = _array(self.support_polygon_xy_m, "support_polygon_xy_m", (-1, 2))
        convex = len(polygon) >= 3
        if convex:
            with np.errstate(invalid="ignore", divide="ignore"):
                normals, offsets = _halfspaces(polygon)
                gaps = polygon @ normals.T - offsets
            # Each edge has its two endpoints on it and every other vertex inside.
            convex = bool(np.all(np.sum(gaps < -1e-12, axis=0) == len(polygon) - 2))
        if not convex:
            raise EstimatedGRFPayloadError(
                "DEGENERATE_SUPPORT_POLYGON", "need a strictly convex CCW polygon"
            )
        object.__setattr__(self, "contact_origin_m", origin)
        object.__setattr__(self, "support_polygon_xy_m", polygon)
        for name in ("friction_mu", "tau_z_max_nm"):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class EstimatedGRFProblemSpec:
    """Target net wrench about the world origin and the feet that may supply it."""

    target_wrench_6d: np.ndarray
    contacts: tuple[FootContactSpec, ...]
    reference_wrenches_6d: np.ndarray | None = None
    frame_id: str = "z_up_rh"
    units: str = "SI"

    def __post_init__(self) -> None:
        contacts = tuple(self.contacts)
        if not contacts or not all(isinstance(c, FootContactSpec) for c in contacts):
            raise EstimatedGRFPayloadError("BAD_CONTACTS", "need FootContactSpec items")
        if (self.frame_id, self.units) != ("z_up_rh", "SI"):
            raise EstimatedGRFPayloadError("BAD_CONVENTION", "need z_up_rh and SI")
        reference = self.reference_wrenches_6d
        if reference is None:
            reference = np.zeros((len(contacts), 6))
        for name, value, shape in (
            ("target_wrench_6d", self.target_wrench_6d, (6,)),
            ("reference_wrenches_6d", reference, (len(contacts), 6)),
        ):
            object.__setattr__(self, name, _array(value, name, shape))
        object.__setattr__(self, "contacts", contacts)


@dataclass(frozen=True, slots=True)
class EstimatedGRFDiagnostics:
    raw_solver_status: str
    dynamics_residual_scaled: float
    max_friction_cone_violation_n: float
    max_cop_violation_m: float
    max_torsion_violation_nm: float
    infeasibility_reason: str


@dataclass(frozen=True, slots=True)
class EstimatedGRFSolveResult:
    status: EstimatedGRFSolveStatus
    feasible: bool
    contact_wrenches_6d: np.ndarray
    net_wrench_6d: np.ndarray
    cop_xy_m: np.ndarray
    cop_valid: np.ndarray
    diagnostics: EstimatedGRFDiagnostics


def _net_matrix(origin: np.ndarray) -> np.ndarray:
    """Map a foot wrench to its contribution about the world origin."""
    matrix = np.eye(6)
    matrix[3:, :3] = np.cross(np.eye(3), origin)
    return matrix


def _foot_rows(foot: FootContactSpec) -> tuple[np.ndarray, np.ndarray]:
    """Rows ``A w + s = b``: CoP edges and torsion (s >= 0), then friction cone."""
    normals, offsets = _halfspaces(foot.support_polygon_xy_m)
    rows = np.zeros((len(offsets) + 5, 6))
    rows[:-5, 2] = -offsets
    rows[:-5, 3] = normals[:, 1]
    rows[:-5, 4] = -normals[:, 0]
    rows[-5, 5], rows[-4, 5] = 1.0, -1.0
    rows[-3, 2], rows[-2, 0], rows[-1, 1] = -foot.friction_mu, -1.0, -1.0
    bound = np.zeros(len(rows))
    bound[-5:-3] = foot.tau_z_max_nm
    return rows, bound


def _assemble(
    problem: EstimatedGRFProblemSpec, clarabel: Any
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    feet = problem.contacts
    blocks = [np.hstack([_net_matrix(foot.contact_origin_m) for foot in feet])]
    bounds = [problem.target_wrench_6d]
    cones: list[Any] = [clarabel.ZeroConeT(6)]
    for index, foot in enumerate(feet):
        if foot.in_contact:
            rows, bound = _foot_rows(foot)
            cones += [
                clarabel.NonnegativeConeT(len(rows) - 3),
                clarabel.SecondOrderConeT(3),
            ]
        else:
            rows, bound = np.eye(6), np.zeros(6)
            cones.append(clarabel.ZeroConeT(6))
        block = np.zeros((len(rows), 6 * len(feet)))
        block[:, 6 * index : 6 * index + 6] = rows
        blocks.append(block)
        bounds.append(bound)
    return np.vstack(blocks), np.concatenate(bounds), cones


def _evaluate(
    problem: EstimatedGRFProblemSpec, wrenches: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Recompute net wrench, CoP and the four violations from the wrenches."""
    net = np.zeros(6)
    cop = np.full((len(problem.contacts), 2), np.nan)
    cone = sole = torsion = 0.0
    for index, (foot, wrench) in enumerate(
        zip(problem.contacts, wrenches, strict=True)
    ):
        net += _net_matrix(foot.contact_origin_m) @ wrench
        fx, fy, fz, tx, ty, tz = wrench
        if not foot.in_contact:
            cone = max(cone, float(np.max(np.abs(wrench))))
            continue
        cone = max(cone, math.hypot(fx, fy) - foot.friction_mu * fz, -fz)
        torsion = max(torsion, abs(tz) - foot.tau_z_max_nm)
        normals, offsets = _halfspaces(foot.support_polygon_xy_m)
        excess = float(np.max(normals @ (-ty, tx) - offsets * fz))
        if fz > _FZ_EPS_N:
            cop[index] = -ty / fz, tx / fz
            sole = max(sole, excess / fz)
        else:  # no CoP; the moment form (N·m) must still hold
            sole = max(sole, excess)
    scale = max(1.0, float(np.linalg.norm(problem.target_wrench_6d)))
    dynamics = float(np.linalg.norm(net - problem.target_wrench_6d)) / scale
    return net, cop, ~np.isnan(cop[:, 0]), (dynamics, cone, sole, torsion)


def _frozen(array: np.ndarray) -> np.ndarray:
    out = np.array(array)
    out.flags.writeable = False
    return out


def solve_estimated_grf(problem: EstimatedGRFProblemSpec) -> EstimatedGRFSolveResult:
    """Solve one frame; NaN unless every violation is within ``CEILING``."""
    try:
        clarabel = importlib.import_module("clarabel")
    except ImportError as exc:
        raise SolverUnavailable("estimated GRF needs clarabel>=0.11") from exc
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = _SOLVER_TOL
    a_mat, bound, cones = _assemble(problem, clarabel)
    size = a_mat.shape[1]
    reference = np.asarray(problem.reference_wrenches_6d).ravel()
    raw = clarabel.DefaultSolver(
        sp.identity(size, format="csc"),
        -reference,
        sp.csc_matrix(a_mat),
        bound,
        cones,
        settings,
    ).solve()
    name = str(raw.status)
    status = _RAW_STATUS.get(name, _Status.NUMERICAL_ERROR)
    wrenches = np.asarray(raw.x, dtype=np.float64).reshape(-1, 6)
    reason = "" if status in _SOLVED else f"Clarabel reported {name}"
    if status in _SOLVED:
        net, cop, valid, worst = _evaluate(problem, wrenches)
        if not max(worst) <= CEILING:
            status = _Status.NUMERICAL_ERROR
            reason = f"solution violates the {CEILING} ceiling: {worst}"
    if status not in _SOLVED:
        wrenches = np.full(wrenches.shape, np.nan)
        net, cop = np.full(6, np.nan), np.full((len(wrenches), 2), np.nan)
        valid, worst = np.zeros(len(wrenches), dtype=bool), (math.nan,) * 4
    diagnostics = EstimatedGRFDiagnostics(name, *worst, reason)
    return EstimatedGRFSolveResult(
        status,
        status in _SOLVED,
        _frozen(wrenches),
        _frozen(net),
        _frozen(cop),
        _frozen(valid),
        diagnostics,
    )


def verify_solve_result(
    problem: EstimatedGRFProblemSpec,
    result: EstimatedGRFSolveResult,
) -> bool:
    """Recompute feasible records from forces; re-solve infeasible ones."""
    if result.feasible != (result.status in _SOLVED):
        return False
    wrenches = result.contact_wrenches_6d
    if wrenches.shape != (len(problem.contacts), 6):
        return False
    if not result.feasible:
        blank = (wrenches, result.net_wrench_6d, result.cop_xy_m)
        return (
            all(bool(np.isnan(values).all()) for values in blank)
            and not result.cop_valid.any()
            and not solve_estimated_grf(problem).feasible
        )
    net, cop, valid, worst = _evaluate(problem, wrenches)
    return (
        max(worst) <= CEILING
        and np.allclose(result.net_wrench_6d, net, rtol=1e-9, atol=CEILING)
        and np.allclose(result.cop_xy_m, cop, rtol=1e-9, atol=CEILING, equal_nan=True)
        and np.array_equal(result.cop_valid, valid)
    )


@dataclass(frozen=True, slots=True)
class WholeBodyGRFResult:
    """Audited WP7a point in bundle slice order, withheld on any failed solve."""

    status: EstimatedGRFSolveStatus
    iterations: int
    x: np.ndarray | None = None
    residuals: ConicResidualReport | None = None
    max_cop_violation_m: float | None = None
    reason: str = ""
    dual_ray: np.ndarray | None = None

    @property
    def feasible(self) -> bool:
        """Only an independently checked optimal solution carries forces."""
        return self.status is _Status.OPTIMAL and self.x is not None


def _cop_distance(bundle: ConicProblemBundle, point: np.ndarray) -> float:
    """Distance in metres outside a loaded rectangular support patch."""
    violation = 0.0
    forces = point[bundle.slices.f_grf].reshape(-1, 6)
    for block, (_, _, fz, tx, ty, _) in zip(bundle.soc_blocks, forces, strict=True):
        if fz > _FZ_EPS_N:
            patch = block.contact
            dx = max(0.0, abs(ty) / fz - patch.half_length_x_m)
            dy = max(0.0, abs(tx) / fz - patch.half_width_y_m)
            violation = max(violation, math.hypot(dx, dy))
    return float(violation)


def solve_whole_body_grf(
    bundle: ConicProblemBundle, *, required_root_qdd: np.ndarray | None = None
) -> WholeBodyGRFResult:
    """Solve a WP7a bundle without applying its estimated forces to any plant.

    The first six accelerations are soft targets unless a finite, prescribed
    SI vector is supplied. A failed solve returns no primal vector. Missing
    Clarabel raises SolverUnavailable even when the problem has no contacts.
    """
    if not isinstance(bundle, ConicProblemBundle):
        raise TypeError("Expected an assembled ConicProblemBundle")
    matrix, rhs = bundle.a_eq, bundle.b_eq
    root = None
    if required_root_qdd is not None:
        root = _array(required_root_qdd, "required_root_qdd", (6,))
        matrix = np.vstack((matrix, np.eye(6, bundle.n_vars)))
        rhs = np.concatenate((rhs, root))
    objective = solvers.QuadraticObjective(q=bundle.c_linear, P=bundle.p_hessian)
    cones = [solvers.SOCBlock(b.g_soc, np.zeros(3)) for b in bundle.soc_blocks]
    try:
        solved = solvers.solve_socp(
            objective,
            matrix,
            rhs,
            bundle.g_lin,
            np.zeros(len(bundle.g_lin)),
            cones,
            settings=solvers.ConicSettings(tol=_SOLVER_TOL),
        )
    except ImportError as exc:
        raise SolverUnavailable("estimated GRF needs clarabel>=0.11") from exc
    if solved.status is not solvers.SolveStatus.OPTIMAL:
        status = {
            solvers.SolveStatus.INFEASIBLE: _Status.PRIMAL_INFEASIBLE,
            solvers.SolveStatus.UNBOUNDED: _Status.DUAL_INFEASIBLE,
        }.get(solved.status, _Status.NUMERICAL_ERROR)
        reason = solved.reason or f"Clarabel reported {solved.status.value}"
        return WholeBodyGRFResult(
            status, solved.iterations, reason=reason, dual_ray=solved.dual_ray
        )

    point = solved.x
    if point is None or point.shape != (bundle.n_vars,) or not np.isfinite(point).all():
        return WholeBodyGRFResult(
            _Status.NUMERICAL_ERROR,
            solved.iterations,
            reason="Missing or invalid primal point",
        )
    report = evaluate_problem_residuals(bundle, point)
    cop_m = _cop_distance(bundle, point)
    root_error = 0.0 if root is None else float(np.max(np.abs(point[:6] - root)))
    worst = max(
        report.scaled_force_residual,
        report.scaled_moment_residual,
        report.friction_cone_violation,
        report.cop_violation,
        report.torsional_violation,
        report.weld_residual_inf,
        cop_m,
        root_error,
    )
    if not report.is_feasible or not worst <= CEILING:
        return WholeBodyGRFResult(
            _Status.NUMERICAL_ERROR,
            solved.iterations,
            residuals=report,
            max_cop_violation_m=cop_m,
            reason=f"Independent constraint audit failed (max violation {worst}, root error {root_error})",
        )
    return WholeBodyGRFResult(
        _Status.OPTIMAL, solved.iterations, _frozen(point), report, cop_m
    )
