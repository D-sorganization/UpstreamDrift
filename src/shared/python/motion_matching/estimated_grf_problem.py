"""Assemble and audit the estimated-GRF conic problem, no solve (#18082)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.core.constants import STANDARD_GRAVITY

_SYMMETRY_RTOL = 1e-10
_WRENCH = 6


class ConicProblemError(ValueError):
    """Base error carrying a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


class ConicPayloadError(ConicProblemError): ...


class ConicShapeError(ConicProblemError): ...


class ConicSourceError(ConicProblemError): ...


class ConicModelError(ConicProblemError): ...


@dataclass(frozen=True, slots=True)
class ContactPatchSpec:
    contact_id: str
    mu_friction: float
    mu_torsional_m: float
    half_length_x_m: float
    half_width_y_m: float


@dataclass(frozen=True, slots=True)
class WholeBodyDynamicsState:
    """``bias_vector`` is ``C qdot + g``; ``weld_jdot_v`` is ``Jdot_w qdot``."""

    grf_source: str
    frame_id: str
    units: str
    total_mass_kg: float
    ref_length_m: float
    mass_matrix: np.ndarray
    bias_vector: np.ndarray
    actuation_selector: np.ndarray
    contacts: tuple[ContactPatchSpec, ...]
    contact_jacobian: np.ndarray
    weld_jacobian: np.ndarray
    weld_jdot_v: np.ndarray
    qdd_ref: np.ndarray
    tau_ref: np.ndarray


@dataclass(frozen=True, slots=True)
class ConicAssemblyWeights:
    root_qdd_weight: float
    joint_qdd_weight: float
    tau_weight: float
    grf_reg_weight: float
    weld_reg_weight: float


@dataclass(frozen=True, slots=True)
class VariableSlices:
    qdd: slice
    tau_act: slice
    f_grf: slice
    lambda_weld: slice


@dataclass(frozen=True, slots=True)
class SOCBlock:
    """``s = -g_soc x = [mu fz, fx, fy]`` must lie in the cone Q^3."""

    contact: ContactPatchSpec
    g_soc: np.ndarray


@dataclass(frozen=True, slots=True)
class ConicProblemBundle:
    """``min 1/2 x'Px + c'x`` s.t. ``A_eq x = b_eq``, ``G x <= 0``, SOC blocks."""

    n_vars: int
    n_dof: int
    total_mass_kg: float
    ref_length_m: float
    slices: VariableSlices
    p_hessian: np.ndarray
    c_linear: np.ndarray
    a_eq: np.ndarray
    b_eq: np.ndarray
    g_lin: np.ndarray
    soc_blocks: tuple[SOCBlock, ...]
    a_eq_rank: int  # equals a_eq.shape[0] when the equalities are well posed


@dataclass(frozen=True, slots=True)
class ConicResidualReport:
    scaled_force_residual: float
    scaled_moment_residual: float
    dynamics_residual_inf: float
    weld_residual_inf: float
    friction_cone_violation: float
    cop_violation: float
    torsional_violation: float
    is_feasible: bool


def _array(value: Any, name: str, shape: tuple[int | None, ...]) -> np.ndarray:
    """Return a fresh finite float64 copy of ``value`` with the given shape."""
    try:
        items = np.asarray(value, None if isinstance(value, np.ndarray) else object)
        flat = list(items.flat) if items.dtype == object else []
        if items.dtype == np.bool_ or any(
            isinstance(v, (bool, np.bool_)) for v in flat
        ):
            raise ConicPayloadError("BOOL_NOT_NUMERIC", f"{name} contains bool")
        if items.dtype.kind not in "iufO" or any(isinstance(v, str) for v in flat):
            raise ConicPayloadError("NOT_NUMERIC", f"{name} must be real numbers")
        out = np.array(items, dtype=np.float64)
    except OverflowError as exc:
        raise ConicPayloadError("NON_FINITE_VALUE", f"{name} overflows") from exc
    except ConicProblemError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConicPayloadError("NOT_NUMERIC", f"{name} is not numeric") from exc
    if not np.all(np.isfinite(out)):
        raise ConicPayloadError("NON_FINITE_VALUE", f"{name} must be finite")
    if out.ndim != len(shape) or any(
        want is not None and got != want
        for got, want in zip(out.shape, shape, strict=True)
    ):
        raise ConicShapeError("SHAPE_MISMATCH", f"{name}: {out.shape} != {shape}")
    return out


def _scalar(value: Any, name: str) -> float:
    return float(_array(value, name, ()))


def _frozen(array: np.ndarray) -> np.ndarray:
    out = np.array(array, dtype=np.float64)
    out.flags.writeable = False
    return out


def _check_contacts(contacts: Any) -> None:
    if not isinstance(contacts, tuple) or not all(
        isinstance(c, ContactPatchSpec) for c in contacts
    ):
        raise ConicPayloadError("INVALID_CONTACTS", "contacts must be a patch tuple")
    ids = [c.contact_id for c in contacts]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ConicPayloadError("INVALID_CONTACTS", "contact ids must be unique")
    for c in contacts:
        if _scalar(c.mu_friction, "mu_friction") <= 0.0:
            raise ConicModelError("INVALID_FRICTION", "mu_friction must be > 0")
        if _scalar(c.mu_torsional_m, "mu_torsional_m") < 0.0:
            raise ConicModelError("INVALID_FRICTION", "mu_torsional_m must be >= 0")
        extents = (c.half_length_x_m, c.half_width_y_m)
        if min(_scalar(v, "half extent") for v in extents) <= 0.0:
            raise ConicModelError("INVALID_SUPPORT_POLYGON", "half extents must be > 0")


def _inequalities(
    contacts: tuple[ContactPatchSpec, ...], start: int, n_vars: int
) -> tuple[np.ndarray, tuple[SOCBlock, ...]]:
    """Build the CoP/normal/torsion rows and one friction cone per contact."""
    rows: list[np.ndarray] = []
    blocks: list[SOCBlock] = []
    for i, c in enumerate(contacts):
        fx, fy, fz, tx, ty, tz = range(start + _WRENCH * i, start + _WRENCH * (i + 1))
        for column, sign, bound in (
            (None, 0.0, 1.0),
            (ty, -1.0, c.half_length_x_m),
            (ty, 1.0, c.half_length_x_m),
            (tx, 1.0, c.half_width_y_m),
            (tx, -1.0, c.half_width_y_m),
            (tz, 1.0, c.mu_torsional_m),
            (tz, -1.0, c.mu_torsional_m),
        ):
            row = np.zeros(n_vars)
            row[fz] = -bound
            if column is not None:
                row[column] = sign
            rows.append(row)
        g_soc = np.zeros((3, n_vars))
        g_soc[0, fz] = -c.mu_friction
        g_soc[1, fx] = g_soc[2, fy] = -1.0
        blocks.append(SOCBlock(c, _frozen(g_soc)))
    g_lin = np.array(rows) if rows else np.zeros((0, n_vars))
    return g_lin, tuple(blocks)


def assemble_estimated_grf_problem(
    state: WholeBodyDynamicsState, weights: ConicAssemblyWeights
) -> ConicProblemBundle:
    """Assemble read-only matrices; raise ``ConicProblemError`` if invalid."""
    if state.grf_source != "estimated":
        raise ConicSourceError("INVALID_GRF_SOURCE", "grf_source must be estimated")
    if state.frame_id != "z_up_rh" or state.units != "SI":
        raise ConicSourceError("INVALID_CONVENTION", "require z_up_rh and SI")
    total_mass = _scalar(state.total_mass_kg, "total_mass_kg")
    ref_length = _scalar(state.ref_length_m, "ref_length_m")
    if total_mass <= 0.0 or ref_length <= 0.0:
        raise ConicModelError("NON_POSITIVE_MASS", "mass and length must be > 0")
    _check_contacts(state.contacts)

    mass = _array(state.mass_matrix, "mass_matrix", (None, None))
    nv = mass.shape[0]
    if nv < _WRENCH or mass.shape[1] != nv:
        raise ConicShapeError("SHAPE_MISMATCH", "mass_matrix must be square, nv >= 6")
    scale = np.max(np.abs(mass))
    if np.max(np.abs(mass - mass.T)) > _SYMMETRY_RTOL * scale:
        raise ConicModelError("MASS_MATRIX_NOT_SPD", "mass_matrix is not symmetric")
    try:
        np.linalg.cholesky(mass)
    except np.linalg.LinAlgError as exc:
        raise ConicModelError("MASS_MATRIX_NOT_SPD", "not positive definite") from exc

    selector = _array(state.actuation_selector, "actuation_selector", (nv, None))
    na, nf = selector.shape[1], _WRENCH * len(state.contacts)
    if np.any(selector[:_WRENCH]):
        raise ConicModelError("ROOT_ACTUATED", "floating root must be unactuated")
    j_c = _array(state.contact_jacobian, "contact_jacobian", (nf, nv))
    j_w = _array(state.weld_jacobian, "weld_jacobian", (None, nv))
    nw = j_w.shape[0]
    weld_rhs = -_array(state.weld_jdot_v, "weld_jdot_v", (nw,))
    bias = _array(state.bias_vector, "bias_vector", (nv,))
    qdd_ref = _array(state.qdd_ref, "qdd_ref", (nv,))
    tau_ref = _array(state.tau_ref, "tau_ref", (na,))

    names = ConicAssemblyWeights.__dataclass_fields__
    w = {name: _scalar(getattr(weights, name), name) for name in names}
    if min(w.values()) < 0.0:
        raise ConicModelError("NEGATIVE_WEIGHT", "weights must be >= 0")

    n_vars = nv + na + nf + nw
    ends = np.cumsum([0, nv, na, nf, nw]).tolist()
    slices = VariableSlices(*(slice(ends[i], ends[i + 1]) for i in range(4)))
    squared = [w["root_qdd_weight"] ** 2, w["joint_qdd_weight"] ** 2]
    squared.append(w["tau_weight"] ** 2)
    diagonal = np.repeat(
        squared + [w["grf_reg_weight"], w["weld_reg_weight"]],
        [_WRENCH, nv - _WRENCH, na, nf, nw],
    )
    target = np.concatenate([qdd_ref, tau_ref, np.zeros(nf + nw)])
    p_hessian = np.diag(diagonal)
    dynamics = np.hstack([mass, -selector, -j_c.T, -j_w.T])
    weld = np.hstack([j_w, np.zeros((nw, n_vars - nv))])
    a_eq = np.vstack([dynamics, weld])
    g_lin, blocks = _inequalities(state.contacts, slices.f_grf.start, n_vars)
    return ConicProblemBundle(
        n_vars=n_vars,
        n_dof=nv,
        total_mass_kg=total_mass,
        ref_length_m=ref_length,
        slices=slices,
        p_hessian=_frozen(p_hessian),
        c_linear=_frozen(-diagonal * target),
        a_eq=_frozen(a_eq),
        b_eq=_frozen(np.concatenate([-bias, weld_rhs])),
        g_lin=_frozen(g_lin),
        soc_blocks=blocks,
        a_eq_rank=int(np.linalg.matrix_rank(a_eq)),
    )


def evaluate_problem_residuals(
    bundle: ConicProblemBundle, x: np.ndarray, *, tol: float = 1e-9
) -> ConicResidualReport:
    """Audit ``x``; feasibility uses ``tol`` relative to body weight / gravity."""
    point = _array(x, "x", (bundle.n_vars,))
    rtol = _scalar(tol, "tol")
    if rtol <= 0.0:
        raise ConicModelError("INVALID_TOLERANCE", "tol must be > 0")
    residual = bundle.a_eq @ point - bundle.b_eq
    dynamics, weld = residual[: bundle.n_dof], residual[bundle.n_dof :]
    weight = bundle.total_mass_kg * STANDARD_GRAVITY
    friction = cop = torsion = 0.0
    wrenches = point[bundle.slices.f_grf].reshape(-1, _WRENCH)
    for block, wrench in zip(bundle.soc_blocks, wrenches, strict=True):
        c = block.contact
        fx, fy, fz, tx, ty, tz = (float(v) for v in wrench)
        shear = float(np.hypot(fx, fy))
        friction = max(friction, shear - c.mu_friction * fz, -fz)
        cop = max(
            cop, abs(ty) - c.half_length_x_m * fz, abs(tx) - c.half_width_y_m * fz
        )
        torsion = max(torsion, abs(tz) - c.mu_torsional_m * fz)
    dynamics_inf = float(np.max(np.abs(dynamics)))
    weld_inf = float(np.max(np.abs(weld), initial=0.0))
    feasible = (
        dynamics_inf <= rtol * weight
        and weld_inf <= rtol * STANDARD_GRAVITY
        and friction <= rtol * weight
        and max(cop, torsion) <= rtol * weight * bundle.ref_length_m
    )
    return ConicResidualReport(
        scaled_force_residual=float(np.linalg.norm(dynamics[:3]) / weight),
        scaled_moment_residual=float(
            np.linalg.norm(dynamics[3:6]) / (weight * bundle.ref_length_m)
        ),
        dynamics_residual_inf=dynamics_inf,
        weld_residual_inf=weld_inf,
        friction_cone_violation=friction,
        cop_violation=cop,
        torsional_violation=torsion,
        is_feasible=feasible,
    )


def verify_residual_report(
    bundle: ConicProblemBundle,
    x: np.ndarray,
    report: ConicResidualReport,
    *,
    tol: float = 1e-9,
) -> None:
    """Recompute the verdict from ``x`` and reject any report that differs."""
    if report != evaluate_problem_residuals(bundle, x, tol=tol):
        raise ConicModelError("FORGED_REPORT", "report does not match recomputation")
