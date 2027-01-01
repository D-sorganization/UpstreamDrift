"""Pinocchio closed-loop ``zvcf/2`` adapter and analytic 4-bar oracle (#16152 P2).

``zvcf/2 = M^-1 P_c B tau`` (ADR-0062); the curvature ``-G Jdot(q, v) v`` stays in
``ztcf/1``. The KKT split is delegated to the P1 ``decompose_affine_constrained``.
IEEE-754 float64, SI, Z-up standard gravity ``GRAVITY_M_S2``, ``nq == nv``. Pure
NumPy: never imports ``pinocchio``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    AffineOperators,
    decompose_affine_constrained,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    AffineDecompositionResult,
    ZvcfCapabilitySpec,
    ZvcfContractError,
    real_array,
)

GRAVITY_Z_UP = (0.0, 0.0, -float(GRAVITY_M_S2))  # m/s^2, right-handed, Z up
FOUR_BAR_MASSES = (2.0, 1.5, 1.0)  # kg, crank / coupler / rocker
FOUR_BAR_LENGTHS = (0.5, 0.4, 0.3)  # m
FOUR_BAR_INERTIAS = (0.08, 0.04, 0.015)  # kg m^2 about each link centre


class PinocchioClosedLoopZvcfError(ZvcfContractError):
    """A closed-loop ``zvcf/2`` input or operator violates the contract."""


def _frozen(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Validate (bool, NaN and inf rejected before coercion) and copy read-only."""
    try:
        arr = np.array(real_array(value, name, shape), dtype=np.float64, copy=True)
    except ZvcfContractError as exc:
        raise PinocchioClosedLoopZvcfError(str(exc)) from exc
    arr.flags.writeable = False
    return arr


def _checked_mass(value: Any, n: int) -> np.ndarray:
    mass = _frozen(value, "mass_matrix", (n, n))
    if np.linalg.norm(mass - mass.T, np.inf) > 1e-12 * max(1.0, np.abs(mass).max()):
        raise PinocchioClosedLoopZvcfError("mass_matrix must be symmetric")
    try:
        np.linalg.cholesky(mass)
    except np.linalg.LinAlgError as exc:
        raise PinocchioClosedLoopZvcfError("mass_matrix must be SPD") from exc
    return mass


@dataclass(frozen=True)
class FourBarOracle:
    """4-bar operators; ``a_*`` from ``N (N^T M N)^-1 N^T``, ``J N = 0`` (not ``H``)."""

    mass_matrix: np.ndarray
    actuation_matrix: np.ndarray
    constraint_jacobian: np.ndarray
    jdot_v: np.ndarray
    bias_forces: np.ndarray
    static_bias_forces: np.ndarray
    gravity: np.ndarray
    a_full: np.ndarray
    a_ztcf: np.ndarray
    a_zvcf: np.ndarray
    a_zvbl: np.ndarray


def _point_terms(
    coeffs: np.ndarray, theta: np.ndarray, omega: np.ndarray, t_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Planar (x, z) point Jacobian in relative coordinates and ``Jdot v``."""
    tangent = np.stack([-np.sin(theta), np.cos(theta)])
    jac = (tangent * coeffs) @ t_mat
    radial = np.stack([np.cos(theta), np.sin(theta)])
    return jac, -(radial * coeffs) @ omega**2


def evaluate_4bar_analytic_oracle(q: Any, v: Any, tau: Any) -> FourBarOracle:
    """Pure-NumPy planar 4-bar: three revolute joints and two closure rows.

    ``FOUR_BAR_*`` links form a serial chain in the vertical x-z plane with
    relative angles ``q``; the rocker tip is pinned where it sits at ``q`` (two
    closure rows). ``B = I_3``. A consistent state needs ``J v = 0``.

    Raises:
        PinocchioClosedLoopZvcfError: On a bool, NaN, inf or a non-(3,) input.
    """
    q_arr, v_arr = _frozen(q, "q", (3,)), _frozen(v, "v", (3,))
    tau_arr = _frozen(tau, "tau", (3,))
    t_mat = np.tril(np.ones((3, 3)))
    theta, omega = t_mat @ q_arr, t_mat @ v_arr
    lengths = np.asarray(FOUR_BAR_LENGTHS)
    g_xz = np.array([GRAVITY_Z_UP[0], GRAVITY_Z_UP[2]])
    mass, bias, static = np.zeros((3, 3)), np.zeros(3), np.zeros(3)
    for i, (m_i, i_i) in enumerate(
        zip(FOUR_BAR_MASSES, FOUR_BAR_INERTIAS, strict=True)
    ):
        coeffs = np.where(np.arange(3) < i, lengths, 0.0)
        coeffs[i] = 0.5 * lengths[i]
        jac_c, jdot_c = _point_terms(coeffs, theta, omega, t_mat)
        mass += m_i * jac_c.T @ jac_c + i_i * np.outer(t_mat[i], t_mat[i])
        bias += m_i * jac_c.T @ (jdot_c - g_xz)
        static -= m_i * jac_c.T @ g_xz
    jac, jdot_v = _point_terms(lengths, theta, omega, t_mat)
    actuation = np.eye(3)
    basis = np.linalg.svd(jac)[2][-1:].T  # (3, 1) closed-loop tangent
    reduce = basis @ np.linalg.inv(basis.T @ mass @ basis) @ basis.T
    a_part = -np.linalg.pinv(jac) @ jdot_v
    a_ztcf = a_part + reduce @ (-bias - mass @ a_part)
    a_zvcf = reduce @ actuation @ tau_arr

    def ro(x: np.ndarray) -> np.ndarray:
        return _frozen(x, "oracle")

    return FourBarOracle(
        ro(0.5 * (mass + mass.T)), ro(actuation), ro(jac), ro(jdot_v), ro(bias),
        ro(static), ro(np.asarray(GRAVITY_Z_UP)), ro(a_ztcf + a_zvcf), ro(a_ztcf),
        ro(a_zvcf), ro(-reduce @ static),
    )  # fmt: skip


def compute_pinocchio_closed_loop_decomposition(
    q: Any,
    v: Any,
    tau: Any,
    *,
    operators: AffineOperators,
    bias_forces: Any,
    static_bias_forces: Any,
    jdot_v: Any,
) -> AffineDecompositionResult:
    """Validate closed-loop operators at ``(q, v)``, then split via P1.

    ``operators`` carries ``M``, ``B`` and ``J``; ``bias_forces = h(q, v)`` with passive terms (damping ``+D v``),
    ``static_bias_forces = h(q, 0)``, ``jdot_v = Jdot(q, v) v``, all at ``q``.
    Postconditions: frozen result, read-only float64 arrays.

    Raises:
        PinocchioClosedLoopZvcfError: On bool, NaN or inf entries, a shape
            mismatch, a non-SPD mass matrix or a failed P1 identity.
    """
    q_arr = _frozen(q, "q")
    if q_arr.ndim != 1 or not q_arr.size:
        raise PinocchioClosedLoopZvcfError(
            f"q must be a nonempty vector: {q_arr.shape}"
        )
    if not isinstance(operators, AffineOperators):
        raise PinocchioClosedLoopZvcfError("operators must be AffineOperators")
    n = q_arr.size
    mass = _checked_mass(operators.mass_matrix, n)
    jac = _frozen(operators.constraint_jacobian, "constraint_jacobian")
    if jac.ndim != 2 or jac.shape[1] != n:
        raise PinocchioClosedLoopZvcfError(f"constraint_jacobian must be (m, {n})")
    actuation = _frozen(operators.actuation_matrix, "actuation_matrix")
    if actuation.ndim != 2 or actuation.shape[0] != n:
        raise PinocchioClosedLoopZvcfError(f"actuation_matrix must be ({n}, nu)")
    try:
        result = decompose_affine_constrained(
            q=q_arr,
            v=_frozen(v, "v", (n,)),
            tau=_frozen(tau, "tau", (actuation.shape[1],)),
            operators=AffineOperators(mass, actuation, jac),
            bias_and_passive_forces=_frozen(bias_forces, "bias_forces", (n,)),
            static_bias_forces=_frozen(static_bias_forces, "static_bias", (n,)),
            jdot_v=_frozen(jdot_v, "jdot_v", (len(jac),)),
        )
    except ZvcfContractError as exc:  # P1 identity or our own validation
        raise PinocchioClosedLoopZvcfError(str(exc)) from exc
    fields = ("a_ztcf", "a_zvcf", "a_zvbl", "a_zvcp", "a_full", "a_curvature")
    return AffineDecompositionResult(*(_frozen(getattr(result, f), f) for f in fields))


def zvcf_capability() -> ZvcfCapabilitySpec:
    """Certify the closed-chain direct operator ``H = M^-1 P_c`` (ADR-0062 D5)."""
    # mode, supports_closed_chain, verified_force_elements, reason
    return ZvcfCapabilitySpec(
        "direct_operator", True, True, "CRBA/RNEA, damping in ztcf"
    )
