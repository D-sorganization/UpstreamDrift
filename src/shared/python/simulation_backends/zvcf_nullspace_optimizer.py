"""ZVCF null-space basis, reduced-``k`` allocation optimizer and benchmark (#13624).

Slice 4 of the ZTCF/ZVCF epic. For one configuration, ``A = H B`` is the
``zvcf/2`` control operator built by the KKT projector of
:mod:`.constrained_ztcf_zvcf` (#12641); its orthonormal null-space basis ``N``
turns the box-constrained torque allocation into a ``k``-dimensional search that
cannot leave ``{tau : A tau = a_ZVCF}``. A harness then compares the reduced
solve with the full-``n_u`` equality-constrained solve.

Pointwise only: one configuration's operators and one target acceleration, no
horizon integration, no I/O and no ``print``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.core.contracts import ContractViolationError
from src.shared.python.loop_nullspace.constrained_dynamics import _PINV_RTOL

from .constrained_ztcf_zvcf import constraint_operators
from .zvcf_v2 import CounterfactualId, ZvcfContractError

__all__ = [
    "ZvcfInfeasibleBoundsError",
    "ZvcfNullspaceBasis",
    "ZvcfNullspaceContractError",
    "ZvcfNullspaceProblem",
    "ZvcfNullspaceResult",
    "ZvcfSolverBenchmarkReport",
    "benchmark_nullspace_vs_full_solver",
    "compute_zvcf_nullspace_basis",
    "optimize_zvcf_nullspace",
]

_FRAME_ID = "z_up_rh"
_COND_LIMIT = 1e12
_FEAS_TOL = 1e-12
_EQN_TOL = 1e-9
_DIRECTION_TOL = 1e-14
_DYKSTRA_MAX_ITER = 2000
_PARITY_TAU = 1e-10
_PARITY_OBJECTIVE = 1e-11


class ZvcfNullspaceContractError(ContractViolationError, ValueError):
    """A Slice-4 null-space request violates its Design-by-Contract clauses."""

    def __init__(self, message: str) -> None:
        super().__init__("Nullspace", message)


class ZvcfInfeasibleBoundsError(ZvcfNullspaceContractError):
    """The torque box holds no allocation that reaches the requested ``a_ZVCF``."""


def _freeze(holder: Any, name: str) -> None:
    """Store ``holder.name`` as a finite read-only ``float64`` copy."""
    array = np.array(getattr(holder, name), dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ZvcfNullspaceContractError(f"{name} must be finite")
    array.flags.writeable = False
    object.__setattr__(holder, name, array)


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceBasis:
    """Orthonormal null-space basis of ``A = H B`` at one configuration."""

    a_op: np.ndarray
    null_basis: np.ndarray
    singular_values: np.ndarray
    rank: int
    nullity: int

    def __post_init__(self) -> None:
        for name in ("a_op", "null_basis", "singular_values"):
            _freeze(self, name)


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceProblem:
    """One fixed-state allocation problem; every array is in SI units."""

    m_mat: Any
    b_mat: Any
    j_c: Any
    a_zvcf: Any
    tau_particular: Any
    weight_mat: Any
    tau_prior: Any
    tau_min: Any
    tau_max: Any
    rcond: float = 1e-11
    frame_id: str = _FRAME_ID
    decomposition_id: str = CounterfactualId.ZVCF_V2.value


@dataclass(frozen=True, slots=True)
class ZvcfNullspaceResult:
    """Optimal allocation, its null coordinates and the reported residuals."""

    tau_opt: np.ndarray
    null_coords: np.ndarray
    nullity: int
    objective_value: float
    zvcf_residual_inf: float
    is_box_active: bool

    def __post_init__(self) -> None:
        for name in ("tau_opt", "null_coords"):
            _freeze(self, name)


@dataclass(frozen=True, slots=True)
class ZvcfSolverBenchmarkReport:
    """Parity and telemetry of the reduced-``k`` solve against the full solve."""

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


@dataclass(frozen=True, slots=True)
class _ValidatedProblem:
    """Slice-4 inputs after PRE-01 (hygiene) and PRE-02/PRE-03 (physics)."""

    mass: np.ndarray
    actuation: np.ndarray
    jacobian: np.ndarray
    a_zvcf: np.ndarray
    particular: np.ndarray
    weight: np.ndarray
    prior: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rcond: float


@dataclass(frozen=True, slots=True)
class _BoxSolution:
    """One box-QP solve: its coordinates, its active face and its step count."""

    coords: np.ndarray
    working: list[tuple[int, float, float]]
    iterations: int


def _real_f64(name: str, value: Any) -> np.ndarray:
    """Return ``value`` as a finite float array, rejecting bools before coercion."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ZvcfNullspaceContractError(f"{name} is not array-like") from exc
    if raw.dtype.kind == "O":
        for item in raw.flat:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, float, np.integer, np.floating)
            ):
                raise ZvcfNullspaceContractError(f"{name} requires real numbers")
    elif raw.dtype.kind == "b":
        raise ZvcfNullspaceContractError(f"{name} rejects boolean values")
    elif raw.dtype.kind not in "iuf":
        raise ZvcfNullspaceContractError(f"{name} requires real numbers")
    array = raw.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ZvcfNullspaceContractError(f"{name} must be finite (no NaN or Inf)")
    return array


def _require_shape(name: str, array: np.ndarray, dims: tuple[int | None, ...]) -> None:
    """Require ``array`` to have exactly ``dims``, where ``None`` is a free axis."""
    if array.ndim != len(dims):
        raise ZvcfNullspaceContractError(
            f"{name} must have {len(dims)} dimensions, got {array.ndim}"
        )
    for axis, (wanted, got) in enumerate(zip(dims, array.shape, strict=True)):
        if wanted is not None and wanted != got:
            raise ZvcfNullspaceContractError(
                f"{name} axis {axis} must be {wanted}, got {got}"
            )


def _require_spd(name: str, matrix: np.ndarray) -> None:
    """Require ``matrix`` symmetric, Cholesky-positive and well conditioned."""
    scale = max(1.0, float(np.max(np.abs(matrix))))
    if float(np.max(np.abs(matrix - matrix.T))) > 1e-12 * scale:
        raise ZvcfNullspaceContractError(f"{name} must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ZvcfNullspaceContractError(f"{name} must be positive definite") from exc
    condition = float(np.linalg.cond(matrix))
    if not np.isfinite(condition) or condition > _COND_LIMIT:
        raise ZvcfNullspaceContractError(
            f"{name} 2-norm condition {condition:.3e} exceeds {_COND_LIMIT:g}"
        )


def _require_rcond(value: Any) -> float:
    """Return a finite positive SVD truncation, rejecting bools and non-reals."""
    if isinstance(value, (bool, np.bool_)):
        raise ZvcfNullspaceContractError("rcond must be a real number")
    try:
        rcond = float(value)
    except (TypeError, ValueError) as exc:
        raise ZvcfNullspaceContractError("rcond must be a real number") from exc
    if not np.isfinite(rcond) or rcond <= 0.0:
        raise ZvcfNullspaceContractError("rcond must be finite and positive")
    return rcond


def _require_factors(
    mass: np.ndarray, actuation: np.ndarray, jacobian: np.ndarray
) -> None:
    """Require ``M`` SPD ``(nv, nv)``, ``B`` ``(nv, nu)`` and ``J`` ``(m, nv)``."""
    if mass.ndim != 2 or mass.shape[0] != mass.shape[1] or mass.shape[0] < 1:
        raise ZvcfNullspaceContractError("m_mat must be a nonempty square matrix")
    _require_spd("m_mat", mass)
    _require_shape("b_mat", actuation, (mass.shape[0], None))
    if actuation.shape[1] < 1:
        raise ZvcfNullspaceContractError("b_mat needs at least one actuator")
    _require_shape("j_c", jacobian, (None, mass.shape[0]))
    if jacobian.shape[0] > mass.shape[0]:
        raise ZvcfNullspaceContractError("j_c cannot have more rows than m_mat")


def _nullspace_basis(
    mass: np.ndarray, actuation: np.ndarray, jacobian: np.ndarray, rcond: float
) -> ZvcfNullspaceBasis:
    """Build the basis of :func:`compute_zvcf_nullspace_basis` from checked data."""
    try:
        h_proj, _ = constraint_operators(mass, jacobian)
    except ZvcfContractError as exc:
        raise ZvcfNullspaceContractError(str(exc)) from exc
    a_op = np.asarray(h_proj @ actuation, dtype=np.float64)
    try:
        _left, spectrum, right = np.linalg.svd(a_op, full_matrices=True)
    except np.linalg.LinAlgError as exc:
        raise ZvcfNullspaceContractError("A = H B did not decompose") from exc
    sigma_max = float(spectrum[0]) if spectrum.size else 0.0
    rank = int(np.count_nonzero(spectrum > rcond * max(1.0, sigma_max)))
    n_act = actuation.shape[1]
    null_basis = np.array(right[rank:].T, dtype=np.float64)
    scale = max(1.0, float(np.linalg.norm(a_op, np.inf)))
    if float(np.max(np.abs(a_op @ null_basis), initial=0.0)) > 1e-12 * scale:
        raise ZvcfNullspaceContractError("A N does not vanish")
    orthonormal_defect = np.abs(null_basis.T @ null_basis - np.eye(n_act - rank))
    if float(np.max(orthonormal_defect, initial=0.0)) > 1e-12:
        raise ZvcfNullspaceContractError("null-space basis is not orthonormal")
    return ZvcfNullspaceBasis(
        a_op=a_op,
        null_basis=null_basis,
        singular_values=spectrum,
        rank=rank,
        nullity=n_act - rank,
    )


def compute_zvcf_nullspace_basis(
    *, m_mat: Any, b_mat: Any, j_c: Any, rcond: float = 1e-11
) -> ZvcfNullspaceBasis:
    """Orthonormal ``N`` with ``A N = 0`` for ``A = H B`` at one configuration.

    Preconditions (``ZvcfNullspaceContractError``): ``m_mat`` symmetric positive
    definite ``(nv, nv)``; ``b_mat`` ``(nv, nu)`` with ``nu >= 1``; ``j_c``
    ``(m, nv)`` with ``0 <= m <= nv``; ``rcond`` finite and positive.  The SVD
    truncation is ``rcond * max(1, sigma_max)``.  Postcondition: ``N`` has
    orthonormal columns, ``A N`` vanishes to rounding, and ``N`` is ``(nu, 0)``
    when ``A`` has full column rank.
    """
    mass = _real_f64("m_mat", m_mat)
    actuation = _real_f64("b_mat", b_mat)
    jacobian = _real_f64("j_c", j_c)
    _require_factors(mass, actuation, jacobian)
    return _nullspace_basis(mass, actuation, jacobian, _require_rcond(rcond))


def _validated_problem(problem: ZvcfNullspaceProblem) -> _ValidatedProblem:
    """Check PRE-01..PRE-03 and return the checked inputs."""
    if not isinstance(problem, ZvcfNullspaceProblem):
        raise ZvcfNullspaceContractError("problem must be a ZvcfNullspaceProblem")
    if problem.frame_id != _FRAME_ID:
        raise ZvcfNullspaceContractError(
            f"frame_id must be {_FRAME_ID!r}, got {problem.frame_id!r}"
        )
    tag = CounterfactualId.ZVCF_V2.value
    if problem.decomposition_id != tag:
        raise ZvcfNullspaceContractError(
            f"decomposition_id must be {tag!r}, got {problem.decomposition_id!r}"
        )
    mass = _real_f64("m_mat", problem.m_mat)
    actuation = _real_f64("b_mat", problem.b_mat)
    jacobian = _real_f64("j_c", problem.j_c)
    _require_factors(mass, actuation, jacobian)
    n_act = actuation.shape[1]
    a_zvcf = _real_f64("a_zvcf", problem.a_zvcf)
    _require_shape("a_zvcf", a_zvcf, (mass.shape[0],))
    particular = _real_f64("tau_particular", problem.tau_particular)
    _require_shape("tau_particular", particular, (n_act,))
    weight = _real_f64("weight_mat", problem.weight_mat)
    _require_shape("weight_mat", weight, (n_act, n_act))
    _require_spd("weight_mat", weight)
    prior = _real_f64("tau_prior", problem.tau_prior)
    _require_shape("tau_prior", prior, (n_act,))
    lower = _real_f64("tau_min", problem.tau_min)
    _require_shape("tau_min", lower, (n_act,))
    upper = _real_f64("tau_max", problem.tau_max)
    _require_shape("tau_max", upper, (n_act,))
    if bool(np.any(lower > upper)):
        raise ZvcfNullspaceContractError("tau_min must not exceed tau_max")
    return _ValidatedProblem(
        mass=mass,
        actuation=actuation,
        jacobian=jacobian,
        a_zvcf=a_zvcf,
        particular=particular,
        weight=weight,
        prior=prior,
        lower=lower,
        upper=upper,
        rcond=_require_rcond(problem.rcond),
    )


def _scale_of(*vectors: np.ndarray) -> float:
    """Return ``1 + max|x|`` over every supplied vector, for relative tolerances."""
    return 1.0 + max(float(np.max(np.abs(v))) if v.size else 0.0 for v in vectors)


def _independent_rows(
    lhs: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select a maximal independent subset of the equality rows, in order."""
    keep: list[int] = []
    for index in range(lhs.shape[0]):
        candidate = [*keep, index]
        singular = np.linalg.svd(lhs[candidate], compute_uv=False)
        scale = max(1.0, float(singular.max()) if singular.size else 1.0)
        if int(np.count_nonzero(singular > 1e-13 * scale)) == len(candidate):
            keep = candidate
    return lhs[keep], rhs[keep]


def _project_to_equalities(
    point: np.ndarray, lhs: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Orthogonal projection of ``point`` onto ``{x : lhs x = rhs}``."""
    if lhs.shape[0] == 0:
        return np.array(point, copy=True)
    gram = lhs @ lhs.T
    inverse = np.linalg.pinv(0.5 * (gram + gram.T), rcond=_PINV_RTOL, hermitian=True)
    return point - lhs.T @ (inverse @ (lhs @ point - rhs))


def _pin_bounds(
    point: np.ndarray, pins: list[tuple[int, float]], lhs: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``point`` onto the equalities plus the pinned box faces."""
    rows = [lhs] if lhs.shape[0] else []
    values = [rhs] if lhs.shape[0] else []
    for index, bound in pins:
        row = np.zeros(point.size)
        row[index] = 1.0
        rows.append(row[None, :])
        values.append(np.array([bound]))
    if not rows:
        return np.array(point, copy=True), np.zeros((0, point.size)), np.zeros(0)
    stacked = np.vstack(rows)
    target = np.concatenate(values)
    return _project_to_equalities(point, stacked, target), stacked, target


def _feasible_point(
    *,
    offset: np.ndarray,
    basis: np.ndarray,
    affine_lhs: np.ndarray,
    affine_rhs: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    start: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Return ``z`` with ``offset + basis z`` on the affine set and in the box.

    Dykstra's alternating projections locate the candidate box face, then an
    exact projection lands on it.  Raises ``ZvcfInfeasibleBoundsError`` when the
    pinned system is inconsistent, i.e. the intersection is empty.
    """
    n_act = lower.size
    point = offset + basis @ start
    box_correction = np.zeros(n_act)
    affine_correction = np.zeros(n_act)
    tolerance = 1e-13 * scale
    for _ in range(_DYKSTRA_MAX_ITER):
        shifted = point + box_correction
        on_affine = _project_to_equalities(shifted, affine_lhs, affine_rhs)
        box_correction = shifted - on_affine
        shifted = on_affine + affine_correction
        in_box = np.clip(shifted, lower, upper)
        affine_correction = shifted - in_box
        point = in_box
        if float(np.max(np.abs(in_box - on_affine))) <= tolerance:
            break
    message = (
        "tau_min <= tau_particular + N z <= tau_max has no allocation that "
        "reaches a_ZVCF"
    )
    pins: list[tuple[int, float]] = []
    for _ in range(n_act + 1):
        on_face, stacked, target = _pin_bounds(point, pins, affine_lhs, affine_rhs)
        if float(np.max(np.abs(stacked @ on_face - target), initial=0.0)) > _EQN_TOL:
            raise ZvcfInfeasibleBoundsError(message)
        shortfall = np.maximum(lower - on_face, on_face - upper)
        worst = int(np.argmax(shortfall))
        if float(shortfall[worst]) <= _FEAS_TOL * scale:
            return np.asarray(basis.T @ (on_face - offset), dtype=np.float64)
        bound = float(
            upper[worst] if on_face[worst] > upper[worst] else lower[worst]
        )
        if (worst, bound) in pins:
            break
        pins.append((worst, bound))
    raise ZvcfInfeasibleBoundsError(message)


def _equality_qp(
    quadratic: np.ndarray,
    linear: np.ndarray,
    equality_lhs: np.ndarray,
    equality_rhs: np.ndarray,
    working: list[tuple[int, float, float]],
    offset: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the equality-constrained QP over the current working set.

    Returns the free coordinates and the multipliers of the working rows only
    (all of which must be non-negative at the optimum).
    """
    size = quadratic.shape[0]
    rows = [equality_lhs] if equality_lhs.shape[0] else []
    values = [equality_rhs] if equality_lhs.shape[0] else []
    for index, side, bound in working:
        rows.append((side * basis[index])[None, :])
        values.append(np.array([side * (bound - offset[index])]))
    fixed_count = len(rows)
    system = np.zeros((size + fixed_count, size + fixed_count))
    system[:size, :size] = quadratic
    target = np.concatenate([-linear, *values])
    if fixed_count:
        block = np.vstack(rows)
        system[:size, size:] = block.T
        system[size:, :size] = block
    try:
        solution = np.linalg.solve(system, target)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(system, target, rcond=None)[0]
    return solution[:size], solution[size + equality_lhs.shape[0] :]


def _step_to(
    start: np.ndarray,
    target: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    fixed: set[int],
) -> tuple[np.ndarray, tuple[int, float, float] | None]:
    """Move from ``start`` toward ``target``, stopping at the first box face."""
    direction = target - start
    if not bool(np.any(direction)):
        return np.array(target, copy=True), None
    travel = basis @ direction
    current = offset + basis @ start
    step = 1.0
    blocker: tuple[int, float, float] | None = None
    for index in range(lower.size):
        if index in fixed:
            continue
        move = travel[index]
        if move > _DIRECTION_TOL:
            ratio = (upper[index] - current[index]) / move
        elif move < -_DIRECTION_TOL:
            ratio = (lower[index] - current[index]) / move
        else:
            continue
        if ratio < step:
            step = ratio
            side = 1.0 if move > 0.0 else -1.0
            bound = float(upper[index] if move > 0.0 else lower[index])
            blocker = (index, side, bound)
    step = min(max(step, 0.0), 1.0)
    moved = start + step * direction
    if blocker is not None and step >= 1.0 - 1e-15:
        blocker = None
    return moved, blocker


def _active_set(
    *,
    quadratic: np.ndarray,
    linear: np.ndarray,
    equality_lhs: np.ndarray,
    equality_rhs: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    start: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, list[tuple[int, float, float]], int]:
    """Primal active-set solve of the box QP on the affine set (N&W 16.3)."""
    working: list[tuple[int, float, float]] = []
    point = np.array(start, copy=True)
    limit = 12 + 6 * lower.size
    for iteration in range(1, limit + 1):
        candidate, multipliers = _equality_qp(
            quadratic, linear, equality_lhs, equality_rhs, working, offset, basis
        )
        tau = offset + basis @ candidate
        excess = np.maximum(lower - tau, tau - upper)
        worst = int(np.argmax(excess))
        if float(excess[worst]) <= _FEAS_TOL * scale:
            margin = -1e-9 * scale
            if multipliers.size == 0 or float(multipliers.min()) >= margin:
                return candidate, working, iteration
            working.pop(int(np.argmin(multipliers)))
            continue
        point, blocker = _step_to(
            point, candidate, offset, basis, lower, upper, {i for i, _s, _b in working}
        )
        if blocker is None:
            return candidate, working, iteration
        if blocker in working:
            break
        working.append(blocker)
    raise ZvcfNullspaceContractError(
        "the box active set did not converge on this allocation problem"
    )


def _solve_box_qp(
    *,
    quadratic: np.ndarray,
    linear: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
    affine_lhs: np.ndarray,
    affine_rhs: np.ndarray,
    equality_lhs: np.ndarray,
    equality_rhs: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    scale: float,
) -> _BoxSolution:
    """Minimise ``1/2 z'Qz + c'z`` over ``{offset + basis z}`` inside the box."""
    unique, _ = _equality_qp(
        quadratic, linear, equality_lhs, equality_rhs, [], offset, basis
    )
    inside = offset + basis @ unique
    tolerance = _FEAS_TOL * scale
    if bool(np.all(inside >= lower - tolerance) and np.all(inside <= upper + tolerance)):
        return _BoxSolution(coords=unique, working=[], iterations=0)
    start = _feasible_point(
        offset=offset,
        basis=basis,
        affine_lhs=affine_lhs,
        affine_rhs=affine_rhs,
        lower=lower,
        upper=upper,
        start=unique,
        scale=scale,
    )
    coords, working, iterations = _active_set(
        quadratic=quadratic,
        linear=linear,
        equality_lhs=equality_lhs,
        equality_rhs=equality_rhs,
        offset=offset,
        basis=basis,
        lower=lower,
        upper=upper,
        start=start,
        scale=scale,
    )
    return _BoxSolution(coords=coords, working=working, iterations=iterations)


def _build_result(
    *,
    tau_opt: np.ndarray,
    null_coords: np.ndarray,
    a_op: np.ndarray,
    a_zvcf: np.ndarray,
    weight: np.ndarray,
    prior: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    scale: float,
) -> ZvcfNullspaceResult:
    """Check POST-01 (closure, bounds, optimality inputs) and freeze the result."""
    deviation = tau_opt - prior
    residual = float(np.max(np.abs(a_op @ tau_opt - a_zvcf), initial=0.0))
    excess = float(np.max(np.maximum(lower - tau_opt, tau_opt - upper)))
    if excess > _FEAS_TOL * scale:
        raise ZvcfNullspaceContractError("tau_opt left the torque box")
    if residual > 1e-11 * scale:
        raise ZvcfNullspaceContractError(f"tau_opt misses a_ZVCF by {residual:.3e}")
    face = 1e-9 * scale
    active = bool(
        np.any(np.abs(tau_opt - lower) <= face) or np.any(np.abs(tau_opt - upper) <= face)
    )
    return ZvcfNullspaceResult(
        tau_opt=tau_opt,
        null_coords=null_coords,
        nullity=int(null_coords.size),
        objective_value=0.5 * float(deviation @ weight @ deviation),
        zvcf_residual_inf=residual,
        is_box_active=active,
    )


def optimize_zvcf_nullspace(problem: ZvcfNullspaceProblem) -> ZvcfNullspaceResult:
    """Minimise the weighted torque deviation over the ZVCF null space.

    Preconditions (``ZvcfNullspaceContractError``): every field of ``problem``
    passes PRE-01..PRE-03 -- real finite data, fixed shapes, ``z_up_rh`` frame,
    ``zvcf/2`` tag, SPD ``M`` and ``W`` (``kappa_2 <= 1e12``), ``tau_min <=
    tau_max`` and ``||H B tau_particular - a_ZVCF||_inf <= 1e-10``.
    Postconditions: ``tau_opt`` is read-only and finite, reaches ``a_ZVCF`` to
    ``1e-11`` and stays inside the box to ``1e-12``; ``null_coords`` has length
    ``nullity``.  Raises ``ZvcfInfeasibleBoundsError`` when the box polytope
    misses the affine ZVCF set, and never mutates the caller's arrays.
    """
    data = _validated_problem(problem)
    basis = _nullspace_basis(data.mass, data.actuation, data.jacobian, data.rcond)
    scale = _scale_of(
        data.particular, data.prior, data.lower, data.upper, data.a_zvcf
    )
    residual = float(np.max(np.abs(basis.a_op @ data.particular - data.a_zvcf)))
    if residual > 1e-10 * scale:
        raise ZvcfNullspaceContractError(
            "tau_particular does not reach a_ZVCF through H B "
            f"(residual {residual:.3e})"
        )
    null_basis = basis.null_basis
    quadratic = null_basis.T @ data.weight @ null_basis
    linear = null_basis.T @ (data.weight @ (data.particular - data.prior))
    affine_lhs, affine_rhs = _independent_rows(basis.a_op, data.a_zvcf)
    solution = _solve_box_qp(
        quadratic=0.5 * (quadratic + quadratic.T),
        linear=linear,
        offset=data.particular,
        basis=null_basis,
        affine_lhs=affine_lhs,
        affine_rhs=affine_rhs,
        equality_lhs=np.zeros((0, basis.nullity)),
        equality_rhs=np.zeros(0),
        lower=data.lower,
        upper=data.upper,
        scale=scale,
    )
    return _build_result(
        tau_opt=data.particular + null_basis @ solution.coords,
        null_coords=solution.coords,
        a_op=basis.a_op,
        a_zvcf=data.a_zvcf,
        weight=data.weight,
        prior=data.prior,
        lower=data.lower,
        upper=data.upper,
        scale=scale,
    )


def _linear_ops(dimension: int, solution: _BoxSolution) -> int:
    """Deterministic FLOP proxy: one dense cube plus the active-set steps."""
    return int(dimension) ** 3 + int(solution.iterations)


def benchmark_nullspace_vs_full_solver(
    problem: ZvcfNullspaceProblem, *, n_repeats: int = 5
) -> ZvcfSolverBenchmarkReport:
    """Compare the reduced-``k`` solve with the full-``n_u`` KKT solve.

    Preconditions: ``problem`` passes PRE-01..PRE-03 and the SVD leaves a strict
    reduction ``k < n_u`` (``ZvcfNullspaceContractError``); ``n_repeats`` is a
    positive integer.  Both solvers minimise the same weighted objective over
    ``{A tau = a_ZVCF}`` intersected with the box.  Postconditions: the optima
    agree to ``1e-10`` in torque and ``1e-11`` in objective, both reach
    ``a_ZVCF`` to ``1e-12``, ``dim_nullspace == k < dim_full == n_u``, and the
    reported timings are positive.
    """
    if isinstance(n_repeats, (bool, np.bool_)) or not isinstance(
        n_repeats, (int, np.integer)
    ):
        raise ZvcfNullspaceContractError("n_repeats must be an integer")
    repeats = int(n_repeats)
    if repeats < 1:
        raise ZvcfNullspaceContractError("n_repeats must be at least one")
    data = _validated_problem(problem)
    basis = _nullspace_basis(data.mass, data.actuation, data.jacobian, data.rcond)
    n_act = data.actuation.shape[1]
    nullity = basis.nullity
    if nullity >= n_act:
        raise ZvcfNullspaceContractError(
            "the benchmark needs a strict dimension reduction (nullity < n_u)"
        )
    scale = _scale_of(
        data.particular, data.prior, data.lower, data.upper, data.a_zvcf
    )
    affine_lhs, affine_rhs = _independent_rows(basis.a_op, data.a_zvcf)
    null_basis = basis.null_basis
    reduced_quadratic = null_basis.T @ data.weight @ null_basis
    reduced_linear = null_basis.T @ (data.weight @ (data.particular - data.prior))
    identity = np.eye(n_act)
    zeros = np.zeros(n_act)
    reduced_times: list[float] = []
    full_times: list[float] = []
    reduced = _BoxSolution(np.zeros(0), [], 0)
    full = _BoxSolution(np.zeros(0), [], 0)
    for _ in range(repeats):
        started = time.perf_counter_ns()
        reduced = _solve_box_qp(
            quadratic=0.5 * (reduced_quadratic + reduced_quadratic.T),
            linear=reduced_linear,
            offset=data.particular,
            basis=null_basis,
            affine_lhs=affine_lhs,
            affine_rhs=affine_rhs,
            equality_lhs=np.zeros((0, nullity)),
            equality_rhs=np.zeros(0),
            lower=data.lower,
            upper=data.upper,
            scale=scale,
        )
        reduced_times.append((time.perf_counter_ns() - started) / 1e9)
        started = time.perf_counter_ns()
        full = _solve_box_qp(
            quadratic=data.weight,
            linear=-(data.weight @ data.prior),
            offset=zeros,
            basis=identity,
            affine_lhs=affine_lhs,
            affine_rhs=affine_rhs,
            equality_lhs=affine_lhs,
            equality_rhs=affine_rhs,
            lower=data.lower,
            upper=data.upper,
            scale=scale,
        )
        full_times.append((time.perf_counter_ns() - started) / 1e9)
    tau_null = data.particular + null_basis @ reduced.coords
    tau_full = full.coords
    null_report = _build_result(
        tau_opt=tau_null,
        null_coords=reduced.coords,
        a_op=basis.a_op,
        a_zvcf=data.a_zvcf,
        weight=data.weight,
        prior=data.prior,
        lower=data.lower,
        upper=data.upper,
        scale=scale,
    )
    full_report = _build_result(
        tau_opt=tau_full,
        null_coords=np.zeros(0),
        a_op=basis.a_op,
        a_zvcf=data.a_zvcf,
        weight=data.weight,
        prior=data.prior,
        lower=data.lower,
        upper=data.upper,
        scale=scale,
    )
    tau_diff = float(np.max(np.abs(tau_null - tau_full)))
    objective_diff = abs(
        null_report.objective_value - full_report.objective_value
    )
    if tau_diff > _PARITY_TAU:
        raise ZvcfNullspaceContractError(
            f"reduced and full solves disagree in torque by {tau_diff:.3e}"
        )
    if objective_diff > _PARITY_OBJECTIVE:
        raise ZvcfNullspaceContractError(
            f"reduced and full objectives disagree by {objective_diff:.3e}"
        )
    return ZvcfSolverBenchmarkReport(
        dim_full=n_act,
        dim_nullspace=nullity,
        max_tau_diff_inf=tau_diff,
        objective_diff_abs=objective_diff,
        nullspace_zvcf_residual_inf=null_report.zvcf_residual_inf,
        full_zvcf_residual_inf=full_report.zvcf_residual_inf,
        nullspace_kkt_linear_ops=_linear_ops(nullity, reduced),
        full_kkt_linear_ops=_linear_ops(n_act + affine_lhs.shape[0], full),
        median_nullspace_time_s=float(np.median(reduced_times)),
        median_full_time_s=float(np.median(full_times)),
    )
