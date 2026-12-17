"""Contact-consistent hierarchical whole-body control (epic #15008, #15012).

``wbc_controller`` recovered torque from an equality imposed on every row of
``M a + h = S^T tau + J_c^T lambda``, so a contact forced the actuated torques
to zero, and its hierarchical mode kept only the last level. This module states
the contact-consistent problem directly::

    a = P_c (B tau - h) - M^-1 J_c^T Lambda_c Jdot_v,   J_c a + Jdot_v = 0

``P_c`` and the KKT multiplier come from
:func:`src.shared.python.loop_nullspace.constrained_dynamics.constrained_acceleration`,
the single projector implementation. The ``zvcf/2`` control term
``a_zvcf = H B tau`` (``H = M^-1 P_c``) is reported apart from the zero-torque
term ``a_ztcf``, and their sum is the realised acceleration.

Torque is the decision variable at every level: level ``k`` solves
``J_k H B tau = a_des,k - Jdot_k v - J_k a_ztcf`` in the null space of the levels
above it, so a supported crouch with zero desired acceleration still returns
non-zero torque. Design by Contract: every guard is an explicit ``if``/``raise``
before coercion (``python -O`` safe); no ``assert`` or ``print`` lives here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.contracts import check_finite
from src.shared.python.loop_nullspace.constrained_dynamics import (
    constrained_acceleration,
    kkt_projector,
)

Array = NDArray[np.float64]

__all__ = [
    "ContactDynamicsOperators",
    "TaskSpec",
    "UnilateralContactViolationError",
    "WbcContractError",
    "WbcPlantState",
    "WbcSolution",
    "build_contact_dynamics_operators",
    "solve_contact_hierarchical_wbc",
]

_FRAME_ID = "z_up_rh"
_UNITS = "SI"
_UNILATERAL_EPS_N = 1e-12
_MAX_CONDITION = 1e10


class WbcContractError(ValueError):
    """A plant, task or solver precondition/postcondition did not hold."""


class UnilateralContactViolationError(WbcContractError):
    """A unilateral normal reaction pulled off (``lambda_i < -eps_n``)."""


def _readonly(value: object, name: str, shape: tuple[int, ...] | None = None) -> Array:
    """Copy ``value`` to a read-only ``float64`` array after hygiene guards.

    Rejects ``bool``/``np.bool_`` (``TypeError``: silent 0/1 coercion), then a
    shape mismatch or non-finite value (``WbcContractError``).
    """
    raw = np.asarray(value)
    if raw.dtype == np.dtype(bool):
        raise TypeError(f"{name} must be numeric, not bool")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if shape is not None and arr.shape != shape:
        raise WbcContractError(f"{name} must have shape {shape}, got {arr.shape}")
    if not check_finite(arr):
        raise WbcContractError(f"{name} must be finite")
    arr.setflags(write=False)
    return arr


def _validated_plant_fields(
    mass: object,
    bias: object,
    actuation: object,
    qvel: object,
    jac: object,
    jdot: object,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Coerce and cross-check the six plant arrays (plant preconditions)."""
    mass_a = _readonly(mass, "mass_matrix")
    if mass_a.ndim != 2 or mass_a.shape[0] != mass_a.shape[1]:
        raise WbcContractError(f"mass_matrix must be square, got {mass_a.shape}")
    n_v = mass_a.shape[0]
    if n_v < 1:
        raise WbcContractError("mass_matrix must have at least one row")
    bias_a = _readonly(bias, "bias_forces", (n_v,))
    actuation_a = _readonly(actuation, "actuation_matrix")
    if actuation_a.ndim != 2 or actuation_a.shape[0] != n_v:
        raise WbcContractError(
            f"actuation_matrix must be ({n_v}, n_u), got {actuation_a.shape}"
        )
    n_u = actuation_a.shape[1]
    if not 1 <= n_u <= n_v:
        raise WbcContractError(f"need 1 <= n_u <= n_v, got n_u={n_u}, n_v={n_v}")
    qvel_a = _readonly(qvel, "qvel", (n_v,))
    jac_a = _readonly(jac, "contact_jacobian")
    if jac_a.ndim != 2 or jac_a.shape[1] != n_v:
        raise WbcContractError(
            f"contact_jacobian must be (n_c, {n_v}), got {jac_a.shape}"
        )
    jdot_a = _readonly(jdot, "contact_jdot_qvel", (jac_a.shape[0],))
    if float(np.abs(mass_a - mass_a.T).max()) > 1e-12:
        raise WbcContractError("mass_matrix must be symmetric within 1e-12")
    try:
        np.linalg.cholesky(mass_a)
    except np.linalg.LinAlgError as exc:
        raise WbcContractError("mass_matrix must be positive definite") from exc
    if float(np.linalg.cond(mass_a)) > _MAX_CONDITION:
        raise WbcContractError("mass_matrix condition number exceeds 1e10")
    if np.linalg.matrix_rank(actuation_a) != n_u:
        raise WbcContractError(f"actuation_matrix must have full column rank {n_u}")
    return mass_a, bias_a, actuation_a, qvel_a, jac_a, jdot_a


@dataclass(frozen=True, slots=True)
class WbcPlantState:
    """One instant of ``M a + h = B tau + J_c^T lambda``, ``J_c a + Jdot_v = 0``.

    Arrays are copied to read-only ``float64``; ``bias_forces`` is the full
    generalized bias ``h`` (gravity and velocity terms together).
    """

    mass_matrix: Array
    bias_forces: Array
    actuation_matrix: Array
    qvel: Array
    contact_jacobian: Array
    contact_jdot_qvel: Array
    unilateral_normal_indices: tuple[int, ...] = ()
    frame_id: str = _FRAME_ID
    units: str = _UNITS

    def __post_init__(self) -> None:
        if self.frame_id != _FRAME_ID:
            raise WbcContractError(
                f"frame_id must be {_FRAME_ID!r}, got {self.frame_id!r}"
            )
        if self.units != _UNITS:
            raise WbcContractError(f"units must be {_UNITS!r}, got {self.units!r}")
        fields = _validated_plant_fields(
            self.mass_matrix,
            self.bias_forces,
            self.actuation_matrix,
            self.qvel,
            self.contact_jacobian,
            self.contact_jdot_qvel,
        )
        for name, value in zip(
            (
                "mass_matrix",
                "bias_forces",
                "actuation_matrix",
                "qvel",
                "contact_jacobian",
                "contact_jdot_qvel",
            ),
            fields,
            strict=True,
        ):
            object.__setattr__(self, name, value)
        n_c = fields[4].shape[0]
        indices = tuple(int(index) for index in self.unilateral_normal_indices)
        if any(index < 0 or index >= n_c for index in indices):
            raise WbcContractError(
                f"unilateral_normal_indices must lie in [0, {n_c}), got {indices}"
            )
        object.__setattr__(self, "unilateral_normal_indices", indices)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """One priority level: ``J_k a + Jdot_k v = desired_acc`` (first is highest)."""

    name: str
    jacobian: Array
    desired_acc: Array
    jdot_qvel: Array

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise WbcContractError("TaskSpec.name must be a non-empty string")
        jac = _readonly(self.jacobian, f"{self.name}.jacobian")
        if jac.ndim != 2:
            raise WbcContractError(f"{self.name}.jacobian must be 2-D, got {jac.shape}")
        rows = jac.shape[0]
        object.__setattr__(self, "jacobian", jac)
        object.__setattr__(
            self,
            "desired_acc",
            _readonly(self.desired_acc, f"{self.name}.desired_acc", (rows,)),
        )
        object.__setattr__(
            self,
            "jdot_qvel",
            _readonly(self.jdot_qvel, f"{self.name}.jdot_qvel", (rows,)),
        )


@dataclass(frozen=True, slots=True)
class ContactDynamicsOperators:
    """Maps of one plant state: ``W^+``, ``P_c``, ``H = M^-1 P_c``, ``a_ztcf``, ``H B``.

    ``a = mobility_h (B tau - h)`` minus the ``Lambda_c Jdot_v`` drift term, so
    ``a_ztcf`` is the zero-torque acceleration and ``control_gain_g0 = H B``.
    """

    delassus_pinv: Array
    projector_pc: Array
    mobility_h: Array
    a_ztcf: Array
    control_gain_g0: Array


@dataclass(frozen=True, slots=True)
class WbcSolution:
    """Read-only solution of one contact-consistent hierarchical solve."""

    joint_torques: Array
    contact_forces: Array
    qacc: Array
    a_ztcf: Array
    a_zvcf: Array
    eom_residual: Array
    nullspace_projectors: tuple[Array, ...]
    contact_feasible: bool


def _require_rcond(rcond: float) -> None:
    if not (np.isfinite(rcond) and 0.0 < rcond <= 1e-3):
        raise WbcContractError(f"rcond must be finite in (0, 1e-3], got {rcond!r}")


def build_contact_dynamics_operators(
    plant: WbcPlantState, *, rcond: float = 1e-10
) -> ContactDynamicsOperators:
    """Build ``(W^+, P_c, H, a_ztcf, H B)`` for ``plant``.

    ``rcond`` is the truncated-SVD cut-off of the reported Delassus inverse; the
    projector is the single KKT implementation and uses its own ``1e-12`` pinv.
    Raises ``WbcContractError`` unless ``0 < rcond <= 1e-3``.
    """
    _require_rcond(rcond)
    mass, jac = plant.mass_matrix, plant.contact_jacobian
    minv = np.linalg.inv(mass)
    delassus_pinv = np.linalg.pinv(jac @ minv @ jac.T, rcond=rcond, hermitian=True)
    mobility_h = kkt_projector(mass, jac)
    a_ztcf = constrained_acceleration(
        mass,
        plant.bias_forces,
        np.zeros(mass.shape[0], dtype=np.float64),
        jac,
        plant.contact_jdot_qvel,
    )[0]
    return ContactDynamicsOperators(
        delassus_pinv=_readonly(delassus_pinv, "delassus_pinv"),
        projector_pc=_readonly(
            np.eye(mass.shape[0]) - jac.T @ delassus_pinv @ jac @ minv, "pc"
        ),
        mobility_h=_readonly(mobility_h, "mobility_h"),
        a_ztcf=_readonly(a_ztcf, "a_ztcf"),
        control_gain_g0=_readonly(mobility_h @ plant.actuation_matrix, "control_gain"),
    )


def _step_task_level(
    operators: ContactDynamicsOperators,
    level: TaskSpec,
    tau: Array,
    nullspace: Array,
    rcond: float,
) -> tuple[Array, Array]:
    """Append one priority level in the null space of the levels above it."""
    gain = level.jacobian @ operators.control_gain_g0
    target = level.desired_acc - level.jdot_qvel - level.jacobian @ operators.a_ztcf
    projected = gain @ nullspace
    pinv_projected = np.linalg.pinv(projected, rcond=rcond)
    tau_next = tau + nullspace @ (pinv_projected @ (target - gain @ tau))
    nullspace_next = nullspace @ (
        np.eye(nullspace.shape[0]) - pinv_projected @ projected
    )
    return tau_next, nullspace_next


def _check_postconditions(plant: WbcPlantState, qacc: Array, residual: Array) -> None:
    """Fail closed when the realised acceleration violates the contract."""
    if not check_finite(residual):
        raise WbcContractError("equation-of-motion residual must be finite")
    scale = max(1.0, float(np.abs(plant.bias_forces).max()))
    if float(np.abs(residual).max()) > 1e-10 * scale:
        raise WbcContractError(
            f"EOM residual {np.abs(residual).max():.3e} exceeds 1e-10 * max(1, |h|)"
        )
    closure = plant.contact_jacobian @ qacc + plant.contact_jdot_qvel
    if float(np.abs(closure).max()) > 1e-11:
        raise WbcContractError(
            f"contact closure residual {np.abs(closure).max():.3e} exceeds 1e-11"
        )


def _unilateral_violations(
    solution: Array, indices: tuple[int, ...]
) -> tuple[float, ...]:
    """Normal reactions below ``-eps_n`` on the declared unilateral rows."""
    return tuple(
        float(solution[index])
        for index in indices
        if float(solution[index]) < -_UNILATERAL_EPS_N
    )


def solve_contact_hierarchical_wbc(
    plant: WbcPlantState,
    tasks: tuple[TaskSpec, ...],
    *,
    tau_null_prior: Array | None = None,
    rcond: float = 1e-10,
    require_unilateral_feasibility: bool = True,
) -> WbcSolution:
    """Solve the contact-consistent hierarchical problem for ``tasks``.

    ``tasks`` is priority order. Preconditions (``WbcContractError``): at least
    one task, every task Jacobian has ``n_v`` columns, ``tau_null_prior`` is
    ``(n_u,)`` finite, and ``rcond`` lies in ``(0, 1e-3]``.

    Postconditions: all outputs are finite read-only arrays;
    ``|M qacc + h - B tau - J_c^T lambda|_inf <= 1e-10 max(1, |h|_inf)``;
    ``J_c qacc + Jdot_v = 0``; ``a_ztcf + a_zvcf == qacc``.

    Raises:
        UnilateralContactViolationError: a declared unilateral normal reaction
            is tensile and ``require_unilateral_feasibility`` is True.
    """
    _require_rcond(rcond)
    levels = tuple(tasks)
    if not levels:
        raise WbcContractError("at least one TaskSpec is required")
    n_v = plant.mass_matrix.shape[0]
    n_u = plant.actuation_matrix.shape[1]
    for level in levels:
        if level.jacobian.shape[1] != n_v:
            raise WbcContractError(
                f"task {level.name!r} has {level.jacobian.shape[1]} Jacobian columns, "
                f"plant has {n_v}"
            )
    operators = build_contact_dynamics_operators(plant, rcond=rcond)
    tau = (
        np.zeros(n_u, dtype=np.float64)
        if tau_null_prior is None
        else _readonly(tau_null_prior, "tau_null_prior", (n_u,))
    )
    nullspace = np.eye(n_u)
    projectors: list[Array] = []
    for level in levels:
        tau, nullspace = _step_task_level(operators, level, tau, nullspace, rcond)
        projectors.append(_readonly(nullspace, f"{level.name}.nullspace"))
    a_zvcf = operators.control_gain_g0 @ tau
    qacc = operators.a_ztcf + a_zvcf
    contact_forces = constrained_acceleration(
        plant.mass_matrix,
        plant.bias_forces,
        plant.actuation_matrix @ tau,
        plant.contact_jacobian,
        plant.contact_jdot_qvel,
    )[1]
    residual = (
        plant.mass_matrix @ qacc
        + plant.bias_forces
        - plant.actuation_matrix @ tau
        - plant.contact_jacobian.T @ contact_forces
    )
    _check_postconditions(plant, qacc, residual)
    violations = _unilateral_violations(contact_forces, plant.unilateral_normal_indices)
    if require_unilateral_feasibility and violations:
        raise UnilateralContactViolationError(
            f"tensile unilateral normal reaction(s) {violations} N exceed "
            f"-{_UNILATERAL_EPS_N:g} N"
        )
    return WbcSolution(
        joint_torques=_readonly(tau, "joint_torques"),
        contact_forces=_readonly(contact_forces, "contact_forces"),
        qacc=_readonly(qacc, "qacc"),
        a_ztcf=_readonly(operators.a_ztcf, "a_ztcf"),
        a_zvcf=_readonly(a_zvcf, "a_zvcf"),
        eom_residual=_readonly(residual, "eom_residual"),
        nullspace_projectors=tuple(projectors),
        contact_feasible=not violations,
    )
