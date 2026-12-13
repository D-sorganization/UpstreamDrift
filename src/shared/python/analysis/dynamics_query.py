"""Coupled fixed-state dynamics ledger computation and analytic 2-DOF fixture (#15824).

Implements the exact 7-term coupled mass-matrix acceleration & power ledger
(Panel th_8192b541f815, SPEC.md §4, ADR-0062) under both ``frozen_reaction``
and ``resolved_contact`` contact conventions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.analysis.ledger_types import (
    ContactConvention,
    CoupledAccelerationLedger,
    HandWrenchFrame,
    PowerBalanceLedger,
    RigidifiedShaftParity,
    WrenchConvention,
    validate_finite_float,
    validate_real_matrix,
    validate_real_vector,
    validate_spd_mass_matrix,
)
from src.shared.python.core.constants import GRAVITY_M_S2
from src.shared.python.loop_nullspace.constrained_dynamics import _PINV_RTOL
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constraint_operators,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    ZvcfActiveSetMismatchError,
    ZvcfContractError,
    ZvcfShapeMismatchError,
)

Array = NDArray[np.float64]

G_STD: float = float(GRAVITY_M_S2)

__all__ = [
    "AnalyticCoupledFixture",
    "CoupledLedgerRequest",
    "G_STD",
    "compute_coupled_ledger",
]


def _optional_vector(value: Any, name: str, size: int) -> Array:
    """Return a validated 1-D vector of length ``size`` or a read-only zero vector."""
    if value is None:
        out = np.zeros(size, dtype=np.float64)
        out.flags.writeable = False
        return out
    return validate_real_vector(value, name, size)


def _solve_f64(mass: Array, rhs: Array) -> Array:
    """Solve ``mass @ x = rhs`` with explicit ``float64`` return typing."""
    return np.asarray(np.linalg.solve(mass, rhs), dtype=np.float64)


@dataclass(frozen=True)
class CoupledLedgerRequest:
    """Inputs for one fixed-state coupled acceleration and power ledger evaluation.

    ``q`` may have length ``n_q >= n_v`` (e.g. quaternion floating base); every
    other vector is validated against ``n_v`` or the actuator count inferred
    from ``B``. Optional loads default to zero and optional constraint entries
    default to an unconstrained, frozen-reaction evaluation.
    """

    q: Any
    qdot: Any
    u: Any
    M: Any
    B: Any
    c_vec: Any
    g_vec: Any
    Kx: Any
    Dx_dot: Any
    J: Any = None
    lam: Any = None
    Q_other: Any = None
    jdot_qdot: Any = None
    contact_convention: ContactConvention = ContactConvention.FROZEN_REACTION
    hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS
    time_s: float = 0.0
    active_set: tuple[int, ...] | None = None
    zero_active_set: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _LedgerInputs:
    """Validated arrays, scalars and conventions shared by every branch."""

    time_s: float
    contact_convention: ContactConvention
    hand_wrench_frame: HandWrenchFrame
    wrench_convention: WrenchConvention
    mass: Array
    qdot: Array
    b_mat: Array
    u: Array
    c_vec: Array
    g_vec: Array
    kx: Array
    dx_dot: Array
    q_other: Array
    j_mat: Array | None
    lam: Any
    jdot_qdot: Any
    active_set: tuple[int, ...] | None
    zero_active_set: tuple[int, ...] | None

    @property
    def n_v(self) -> int:
        """Velocity degrees of freedom."""
        return int(self.mass.shape[0])

    @property
    def n_con(self) -> int:
        """Constraint rows, zero when no Jacobian was supplied."""
        return 0 if self.j_mat is None else int(self.j_mat.shape[0])


@dataclass(frozen=True)
class _BaseSolves:
    """Actuator load and every signed load solved through the same mass matrix."""

    bu: Array
    a_act: Array
    a_coriolis: Array
    a_gravity: Array
    a_shaft_elastic: Array
    a_shaft_damping: Array
    a_other: Array


@dataclass(frozen=True)
class _BranchAccelerations:
    """Constraint handling plus the counterfactual acceleration combinations."""

    a_full: Array
    a_constraint: Array
    jt_lam: Array
    a_zvcf_v2: Array
    a_ztcf_v1: Array
    a_zvbl_v1: Array
    a_gravity_only: Array
    a_gravity_off: Array
    a_shaft_elastic_only: Array
    a_shaft_elastic_off: Array
    a_single: Array


def _validate_ledger_request(request: CoupledLedgerRequest) -> _LedgerInputs:
    """Validate conventions, shapes and finiteness; return typed ledger inputs."""
    if not isinstance(request.contact_convention, ContactConvention):
        raise ZvcfContractError("contact_convention must be a ContactConvention")
    if not isinstance(request.hand_wrench_frame, HandWrenchFrame):
        raise ZvcfContractError("hand_wrench_frame must be a HandWrenchFrame")
    if not isinstance(request.wrench_convention, WrenchConvention):
        raise ZvcfContractError("wrench_convention must be a WrenchConvention")

    t_val = validate_finite_float(request.time_s, "time_s")
    mass = validate_spd_mass_matrix(request.M)
    n_v = mass.shape[0]
    q_arr = validate_real_vector(request.q, "q")
    if q_arr.shape[0] < n_v:
        raise ZvcfShapeMismatchError(
            f"q length {q_arr.shape[0]} cannot be smaller than nv={n_v}"
        )
    b_mat = validate_real_matrix(request.B, "B")
    if b_mat.shape[0] != n_v:
        raise ZvcfShapeMismatchError(f"B must have {n_v} rows, got {b_mat.shape}")
    j_mat: Array | None = None
    if request.J is not None:
        j_mat = validate_real_matrix(request.J, "J", allow_empty_rows=True)
        if j_mat.shape[1] != n_v:
            raise ZvcfShapeMismatchError(f"J must have {n_v} cols, got {j_mat.shape}")

    return _LedgerInputs(
        time_s=t_val,
        contact_convention=request.contact_convention,
        hand_wrench_frame=request.hand_wrench_frame,
        wrench_convention=request.wrench_convention,
        mass=mass,
        qdot=validate_real_vector(request.qdot, "qdot", n_v),
        b_mat=b_mat,
        u=validate_real_vector(request.u, "u", b_mat.shape[1]),
        c_vec=_optional_vector(request.c_vec, "c_vec", n_v),
        g_vec=_optional_vector(request.g_vec, "g_vec", n_v),
        kx=_optional_vector(request.Kx, "Kx", n_v),
        dx_dot=_optional_vector(request.Dx_dot, "Dx_dot", n_v),
        q_other=_optional_vector(request.Q_other, "Q_other", n_v),
        j_mat=j_mat,
        lam=request.lam,
        jdot_qdot=request.jdot_qdot,
        active_set=request.active_set,
        zero_active_set=request.zero_active_set,
    )


def _solve_base_terms(inputs: _LedgerInputs) -> _BaseSolves:
    """Solve the actuator and passive loads through the identical SPD mass matrix."""
    mass = inputs.mass
    bu = inputs.b_mat @ inputs.u
    return _BaseSolves(
        bu=bu,
        a_act=_solve_f64(mass, bu),
        a_coriolis=_solve_f64(mass, -inputs.c_vec),
        a_gravity=_solve_f64(mass, -inputs.g_vec),
        a_shaft_elastic=_solve_f64(mass, -inputs.kx),
        a_shaft_damping=_solve_f64(mass, -inputs.dx_dot),
        a_other=_solve_f64(mass, inputs.q_other),
    )


def _frozen_accelerations(
    inputs: _LedgerInputs, base: _BaseSolves
) -> _BranchAccelerations:
    """Acceleration terms under the ``frozen_reaction`` contact convention."""
    n_v = inputs.n_v
    m_con = inputs.n_con
    j_mat = inputs.j_mat
    if j_mat is not None and m_con > 0 and inputs.lam is not None:
        lam_eff = validate_real_vector(inputs.lam, "lam", m_con)
        jt_lam = j_mat.T @ lam_eff
    else:
        jt_lam = np.zeros(n_v, dtype=np.float64)
    a_constraint = _solve_f64(inputs.mass, jt_lam)
    a_full = (
        base.a_act
        + base.a_coriolis
        + base.a_gravity
        + base.a_shaft_elastic
        + base.a_shaft_damping
        + a_constraint
        + base.a_other
    )
    # Canonical zvcf/2 excludes -Kx, -Dx_dot, -g, -c, constraint curvature
    a_ztcf_v1 = (
        base.a_coriolis
        + base.a_gravity
        + base.a_shaft_elastic
        + base.a_shaft_damping
        + a_constraint
        + base.a_other
    )
    return _BranchAccelerations(
        a_full=a_full,
        a_constraint=a_constraint,
        jt_lam=jt_lam,
        a_zvcf_v2=base.a_act,
        a_ztcf_v1=a_ztcf_v1,
        a_zvbl_v1=base.a_gravity + base.a_shaft_elastic + a_constraint + base.a_other,
        a_gravity_only=base.a_gravity,
        a_gravity_off=(
            base.a_act
            + base.a_coriolis
            + base.a_shaft_elastic
            + base.a_shaft_damping
            + a_constraint
            + base.a_other
        ),
        a_shaft_elastic_only=base.a_shaft_elastic,
        a_shaft_elastic_off=(
            base.a_act
            + base.a_coriolis
            + base.a_gravity
            + base.a_shaft_damping
            + a_constraint
            + base.a_other
        ),
        a_single=np.stack(
            [
                _solve_f64(inputs.mass, inputs.b_mat[:, idx] * inputs.u[idx])
                for idx in range(inputs.u.shape[0])
            ],
            axis=0,
        ),
    )


def _resolved_accelerations(
    inputs: _LedgerInputs, base: _BaseSolves
) -> _BranchAccelerations:
    """Acceleration terms under the ``resolved_contact`` contact convention."""
    if (
        inputs.active_set is not None
        and inputs.zero_active_set is not None
        and inputs.active_set != inputs.zero_active_set
    ):
        raise ZvcfActiveSetMismatchError(
            f"active constraint set changed: "
            f"{inputs.active_set} vs {inputs.zero_active_set}"
        )
    j_mat = inputs.j_mat
    if j_mat is None:
        raise ZvcfContractError("resolved contact requires a constraint Jacobian J")
    mass = inputs.mass
    m_con = inputs.n_con
    jdot_v = _optional_vector(inputs.jdot_qdot, "jdot_qdot", m_con)
    h_op, g_op = constraint_operators(mass, j_mat)
    minv = np.linalg.inv(mass)
    minv = 0.5 * (minv + minv.T)
    w_pinv = np.linalg.pinv(j_mat @ minv @ j_mat.T, rcond=_PINV_RTOL, hermitian=True)
    f_passive = (
        -inputs.c_vec - inputs.g_vec - inputs.kx - inputs.dx_dot + inputs.q_other
    )
    f_total = base.bu + f_passive
    lam_eff = -w_pinv @ (j_mat @ _solve_f64(mass, f_total) + jdot_v)
    jt_lam = j_mat.T @ lam_eff
    a_constraint = _solve_f64(mass, jt_lam)
    a_ztcf_v1 = np.asarray(h_op @ f_passive - g_op @ jdot_v, dtype=np.float64)
    return _BranchAccelerations(
        a_full=np.asarray(h_op @ f_total - g_op @ jdot_v, dtype=np.float64),
        a_constraint=a_constraint,
        jt_lam=jt_lam,
        a_zvcf_v2=np.asarray(h_op @ base.bu, dtype=np.float64),
        a_ztcf_v1=a_ztcf_v1,
        a_zvbl_v1=np.asarray(
            h_op @ (-inputs.g_vec - inputs.kx + inputs.q_other), dtype=np.float64
        ),
        a_gravity_only=np.asarray(h_op @ (-inputs.g_vec), dtype=np.float64),
        a_gravity_off=np.asarray(
            h_op @ (f_total + inputs.g_vec) - g_op @ jdot_v, dtype=np.float64
        ),
        a_shaft_elastic_only=np.asarray(h_op @ (-inputs.kx), dtype=np.float64),
        a_shaft_elastic_off=np.asarray(
            h_op @ (f_total + inputs.kx) - g_op @ jdot_v, dtype=np.float64
        ),
        a_single=np.stack(
            [
                np.asarray(
                    h_op @ (inputs.b_mat[:, idx] * inputs.u[idx]), dtype=np.float64
                )
                for idx in range(inputs.u.shape[0])
            ],
            axis=0,
        ),
    )


def _unconstrained_accelerations(
    inputs: _LedgerInputs, base: _BaseSolves
) -> _BranchAccelerations:
    """Acceleration terms when no constraint rows act at this state."""
    a_full = (
        base.a_act
        + base.a_coriolis
        + base.a_gravity
        + base.a_shaft_elastic
        + base.a_shaft_damping
        + base.a_other
    )
    n_v = inputs.n_v
    return _BranchAccelerations(
        a_full=a_full,
        a_constraint=np.zeros(n_v, dtype=np.float64),
        jt_lam=np.zeros(n_v, dtype=np.float64),
        a_zvcf_v2=base.a_act,
        a_ztcf_v1=(
            base.a_coriolis
            + base.a_gravity
            + base.a_shaft_elastic
            + base.a_shaft_damping
            + base.a_other
        ),
        a_zvbl_v1=base.a_gravity + base.a_shaft_elastic + base.a_other,
        a_gravity_only=base.a_gravity,
        a_gravity_off=a_full - base.a_gravity,
        a_shaft_elastic_only=base.a_shaft_elastic,
        a_shaft_elastic_off=a_full - base.a_shaft_elastic,
        a_single=np.stack(
            [
                _solve_f64(inputs.mass, inputs.b_mat[:, idx] * inputs.u[idx])
                for idx in range(inputs.u.shape[0])
            ],
            axis=0,
        ),
    )


def _power_balance_ledger(
    inputs: _LedgerInputs, branch: _BranchAccelerations
) -> PowerBalanceLedger:
    """Assemble the common-velocity mechanical power split [W]."""
    return PowerBalanceLedger(
        power_elastic_w=float((-inputs.kx) @ inputs.qdot),
        power_damping_w=float((-inputs.dx_dot) @ inputs.qdot),
        power_act_w=float((inputs.b_mat @ inputs.u) @ inputs.qdot),
        power_gravity_w=float((-inputs.g_vec) @ inputs.qdot),
        power_constraint_w=float(branch.jt_lam @ inputs.qdot),
        power_other_w=float(inputs.q_other @ inputs.qdot),
    )


def _assemble_ledger(
    inputs: _LedgerInputs, base: _BaseSolves, branch: _BranchAccelerations
) -> CoupledAccelerationLedger:
    """Assemble the canonical 7-term ledger from validated inputs and terms."""
    return CoupledAccelerationLedger(
        time_s=inputs.time_s,
        a_full=branch.a_full,
        a_act=base.a_act,
        a_coriolis=base.a_coriolis,
        a_gravity=base.a_gravity,
        a_shaft_elastic=base.a_shaft_elastic,
        a_shaft_damping=base.a_shaft_damping,
        a_constraint=branch.a_constraint,
        a_other=base.a_other,
        a_drift=branch.a_ztcf_v1,
        a_zvcf_v2=branch.a_zvcf_v2,
        a_ztcf_v1=branch.a_ztcf_v1,
        a_zvbl_v1=branch.a_zvbl_v1,
        power=_power_balance_ledger(inputs, branch),
        contact_convention=inputs.contact_convention,
        hand_wrench_frame=inputs.hand_wrench_frame,
        wrench_convention=inputs.wrench_convention,
        a_gravity_off=branch.a_gravity_off,
        a_gravity_only=branch.a_gravity_only,
        a_shaft_elastic_off=branch.a_shaft_elastic_off,
        a_shaft_elastic_only=branch.a_shaft_elastic_only,
        a_single_actuator_terms=branch.a_single,
    )


def compute_coupled_ledger(
    request: CoupledLedgerRequest,
) -> CoupledAccelerationLedger:
    """Compute the canonical 7-term coupled acceleration & power ledger at one state.

    Solves every signed generalized load through the identical SPD coupled mass
    matrix ``M(q)`` so shaft elastic and damping loads propagate cleanly across
    all generalized coordinates without double-counting.
    """
    inputs = _validate_ledger_request(request)
    base = _solve_base_terms(inputs)
    if inputs.contact_convention is ContactConvention.FROZEN_REACTION:
        branch = _frozen_accelerations(inputs, base)
    elif inputs.j_mat is not None and inputs.n_con > 0:
        branch = _resolved_accelerations(inputs, base)
    else:
        branch = _unconstrained_accelerations(inputs, base)
    return _assemble_ledger(inputs, base, branch)


@dataclass(frozen=True)
class AnalyticCoupledFixture:
    """2-DOF coupled planar arm + preloaded flexible shaft model in ``z_up_rh``.

    Rotation occurs about ``+Y`` in the ``X-Z`` plane with standard gravity
    ``g = [0, 0, -G_STD] m/s^2`` (Section 4.1 of issue #15824 spec).
    """

    m1: float = 3.0
    L1: float = 0.6
    lc1: float = 0.3
    Ic1: float = 0.09
    m2: float = 0.4
    L2: float = 1.0
    lc2: float = 0.5
    Ic2: float = 0.04
    ks: float = 120.0
    p0: float = 4.5
    ds: float = 1.8
    gravity_m_s2: float = G_STD
    B: Array = field(
        default_factory=lambda: np.array([[1.0, 0.25], [0.0, 1.0]], dtype=np.float64)
    )
    Q_other: Array = field(
        default_factory=lambda: np.array([0.0, -0.35], dtype=np.float64)
    )
    J: Array | None = None
    lam_frozen: Array | None = None
    default_u: Array = field(
        default_factory=lambda: np.array([18.0, -3.2], dtype=np.float64)
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "B", validate_real_matrix(self.B, "B", (2, 2)))
        object.__setattr__(
            self, "Q_other", validate_real_vector(self.Q_other, "Q_other", 2)
        )
        object.__setattr__(
            self, "default_u", validate_real_vector(self.default_u, "default_u", 2)
        )
        if self.J is not None:
            j_arr = validate_real_matrix(self.J, "J", allow_empty_rows=True)
            object.__setattr__(self, "J", j_arr)
            if self.lam_frozen is not None:
                object.__setattr__(
                    self,
                    "lam_frozen",
                    validate_real_vector(self.lam_frozen, "lam_frozen", j_arr.shape[0]),
                )

    @classmethod
    def from_oracle(cls, oracle: Mapping[str, Any]) -> AnalyticCoupledFixture:
        """Build a fixture matching the analytic oracle dict in Section 4.1."""
        b_raw = oracle.get("B")
        q_other_raw = oracle.get("Q_other")
        u_raw = oracle.get("u")
        return cls(
            L1=float(oracle.get("L1", 0.6)),
            L2=float(oracle.get("L2", 1.0)),
            m1=float(oracle.get("m1", 3.0)),
            lc1=float(oracle.get("lc1", 0.3)),
            Ic1=float(oracle.get("Ic1", 0.09)),
            m2=float(oracle.get("m2", 0.4)),
            lc2=float(oracle.get("lc2", 0.5)),
            Ic2=float(oracle.get("Ic2", 0.04)),
            ks=float(oracle.get("ks", 120.0)),
            p0=float(oracle.get("p0", 4.5)),
            ds=float(oracle.get("ds", 1.8)),
            B=(
                np.asarray(b_raw, dtype=np.float64)
                if b_raw is not None
                else np.array([[1.0, 0.25], [0.0, 1.0]], dtype=np.float64)
            ),
            Q_other=(
                np.asarray(q_other_raw, dtype=np.float64)
                if q_other_raw is not None
                else np.array([0.0, -0.35], dtype=np.float64)
            ),
            J=oracle.get("J"),
            lam_frozen=oracle.get("lam"),
            default_u=(
                np.asarray(u_raw, dtype=np.float64)
                if u_raw is not None
                else np.array([18.0, -3.2], dtype=np.float64)
            ),
        )

    @property
    def alpha(self) -> float:
        """First diagonal mass term ``M11`` at ``q2 = 0`` [kg m^2]."""
        return (
            self.Ic1
            + self.m1 * self.lc1**2
            + self.Ic2
            + self.m2 * (self.L1**2 + self.lc2**2)
        )

    @property
    def beta(self) -> float:
        """Inertial coupling coefficient between the two joints [kg m^2]."""
        return self.m2 * self.L1 * self.lc2

    @property
    def delta(self) -> float:
        """Second diagonal mass term ``M22`` (club about the shaft joint) [kg m^2]."""
        return self.Ic2 + self.m2 * self.lc2**2

    def mass_matrix(self, q: Array) -> Array:
        """Coupled SPD mass matrix ``M(q)``."""
        c2 = float(np.cos(q[1]))
        return np.array(
            [
                [self.alpha + 2.0 * self.beta * c2, self.delta + self.beta * c2],
                [self.delta + self.beta * c2, self.delta],
            ],
            dtype=np.float64,
        )

    def coriolis_vec(self, q: Array, qdot: Array) -> Array:
        """Coriolis and centrifugal generalized load ``c(q, qdot)``."""
        s2 = float(np.sin(q[1]))
        return np.array(
            [
                -self.beta * s2 * (2.0 * qdot[0] * qdot[1] + qdot[1] ** 2),
                self.beta * s2 * qdot[0] ** 2,
            ],
            dtype=np.float64,
        )

    def gravity_vec(self, q: Array, *, gravity_enabled: bool = True) -> Array:
        """Generalized gravitational load ``g(q)`` in ``z_up_rh``."""
        if not gravity_enabled:
            return np.zeros(2, dtype=np.float64)
        g = self.gravity_m_s2
        c1 = float(np.cos(q[0]))
        c12 = float(np.cos(q[0] + q[1]))
        return np.array(
            [
                (self.m1 * self.lc1 + self.m2 * self.L1) * g * c1
                + self.m2 * self.lc2 * g * c12,
                self.m2 * self.lc2 * g * c12,
            ],
            dtype=np.float64,
        )

    def shaft_elastic_vec(self, q: Array, *, elastic_enabled: bool = True) -> Array:
        """Shaft elastic restoring + static preload load ``Kx = [0, ks*q2 + p0]``."""
        if not elastic_enabled:
            return np.zeros(2, dtype=np.float64)
        return np.array([0.0, self.ks * float(q[1]) + self.p0], dtype=np.float64)

    def shaft_damping_vec(self, qdot: Array, *, damping_enabled: bool = True) -> Array:
        """Shaft structural viscous damping load ``Dx_dot = [0, ds*qdot2]``."""
        if not damping_enabled:
            return np.zeros(2, dtype=np.float64)
        return np.array([0.0, self.ds * float(qdot[1])], dtype=np.float64)

    def elastic_strain_energy_j(self, q: Array) -> float:
        """Elastic strain energy ``U(x) = 0.5*ks*x^2 + p0*x`` shifted to non-negative min."""
        x = float(q[1])
        x_eq = -self.p0 / self.ks if self.ks > 0.0 else 0.0
        dx = x - x_eq
        return 0.5 * self.ks * dx * dx

    def clubhead_position_world(
        self, q: Array, *, club_angle_offset: float = 0.0
    ) -> Array:
        """3-D clubhead position ``[x, 0, z]`` in ``z_up_rh``."""
        th1 = float(q[0])
        th12 = th1 + float(q[1]) + club_angle_offset
        x = self.L1 * np.cos(th1) + self.L2 * np.cos(th12)
        z = self.L1 * np.sin(th1) + self.L2 * np.sin(th12)
        return np.array([x, 0.0, z], dtype=np.float64)

    def clubhead_velocity_world(
        self, q: Array, qdot: Array, *, club_angle_offset: float = 0.0
    ) -> Array:
        """3-D clubhead linear velocity ``[vx, 0, vz]`` in ``z_up_rh``."""
        th1 = float(q[0])
        th12 = th1 + float(q[1]) + club_angle_offset
        w1 = float(qdot[0])
        w12 = w1 + float(qdot[1])
        vx = -self.L1 * np.sin(th1) * w1 - self.L2 * np.sin(th12) * w12
        vz = self.L1 * np.cos(th1) * w1 + self.L2 * np.cos(th12) * w12
        return np.array([vx, 0.0, vz], dtype=np.float64)

    def clubhead_deflection_m(self, q: Array) -> tuple[float, float]:
        """Return ``(lead_deflection_m, toe_droop_m)`` relative to undeformed shaft axis."""
        lead_deflection = float(self.L2 * np.sin(q[1]))
        toe_droop = 0.0
        return lead_deflection, toe_droop

    def hand_wrench_6d(
        self,
        q: Array,
        qdot: Array,
        qddot: Array,
        frame: HandWrenchFrame,
        *,
        gravity_enabled: bool = True,
        club_angle_offset: float = 0.0,
    ) -> Array:
        """Compute net 6-D grip wrench ``[fx, fy, fz, tx, ty, tz]`` on club by hands.

        Computed from exact planar Newton-Euler balance of the club segment about
        the grip joint in ``z_up_rh``, then rotated into ``frame``.
        """
        th1 = float(q[0])
        th12 = th1 + float(q[1]) + club_angle_offset
        w1 = float(qdot[0])
        w12 = w1 + float(qdot[1])
        a1 = float(qddot[0])
        a12 = a1 + float(qddot[1])

        # Grip and club CoM linear accelerations in world X-Z
        ax_g = -self.L1 * np.sin(th1) * a1 - self.L1 * np.cos(th1) * (w1**2)
        az_g = self.L1 * np.cos(th1) * a1 - self.L1 * np.sin(th1) * (w1**2)
        ax_c = ax_g - self.lc2 * np.sin(th12) * a12 - self.lc2 * np.cos(th12) * (w12**2)
        az_c = az_g + self.lc2 * np.cos(th12) * a12 - self.lc2 * np.sin(th12) * (w12**2)

        g_z = -self.gravity_m_s2 if gravity_enabled else 0.0
        fx_w = self.m2 * ax_c
        fz_w = self.m2 * (az_c - g_z)
        # Moment about grip (right-handed +Y out of X-Z plane)
        r_cx = self.lc2 * np.cos(th12)
        r_cz = self.lc2 * np.sin(th12)
        tau_y_w = (
            self.Ic2 * a12
            + self.m2 * (r_cx * az_c - r_cz * ax_c)
            - self.m2 * g_z * r_cx
        )
        f_world = np.array([fx_w, 0.0, fz_w], dtype=np.float64)
        tau_world = np.array([0.0, tau_y_w, 0.0], dtype=np.float64)

        if frame is HandWrenchFrame.WORLD_Z_UP:
            return np.concatenate([f_world, tau_world])

        rot_angle = th1 if frame is HandWrenchFrame.GRIP_LOCAL else th12
        c_r, s_r = float(np.cos(rot_angle)), float(np.sin(rot_angle))
        # World -> local rotation in X-Z plane about +Y
        rot = np.array(
            [[c_r, 0.0, s_r], [0.0, 1.0, 0.0], [-s_r, 0.0, c_r]],
            dtype=np.float64,
        )
        return np.concatenate([rot @ f_world, rot @ tau_world])

    def club_com_position_world(
        self, q: Array, *, club_angle_offset: float = 0.0
    ) -> Array:
        """3-D club centre of mass ``[x, 0, z]`` in ``z_up_rh``.

        Derived from the clubhead kinematics rather than a second copy of the trig,
        so the club axis used here cannot drift from the one the model moves.
        """
        grip = np.array(
            [self.L1 * np.cos(q[0]), 0.0, self.L1 * np.sin(q[0])], dtype=np.float64
        )
        head = self.clubhead_position_world(q, club_angle_offset=club_angle_offset)
        return grip + self.lc2 * (head - grip) / self.L2

    def rigidified_parity_at(
        self, q0: Array, *, club_angle_offset: float | None = None
    ) -> tuple[RigidifiedShaftParity, float]:
        """Measure the rigidified-shaft match at ``q0`` and return the certified lock.

        Rigidification locks ``q_shaft`` at a static ``club_angle_offset`` -- the same
        effective state the counterfactual rollout integrates -- and shares the body
        parameters, so club mass is matched by construction while the grip-referenced
        club inertia ``Ic2 + m2*||r_com||^2`` and the initial clubhead pose match only
        while the lock equals ``q0[1]``. Each side is read through the model's own mass
        matrix and clubhead kinematics, so the reported errors stay sensitive to a drift
        between the two paths instead of being the difference of two copies of one
        expression. Defaults the lock to ``q0[1]``; pass the lock a rollout actually ran
        with to certify that rollout instead.
        """
        offset = float(q0[1]) if club_angle_offset is None else float(club_angle_offset)
        q_locked = np.array([float(q0[0]), 0.0], dtype=np.float64)
        p_flex = self.clubhead_position_world(q0, club_angle_offset=0.0)
        p_rigid = self.clubhead_position_world(q_locked, club_angle_offset=offset)
        r_flex = self.club_com_position_world(q0)
        r_rigid = self.club_com_position_world(q_locked, club_angle_offset=offset)
        club_free_terms = self.Ic1 + self.m1 * self.lc1**2 + self.Ic2
        m11_flex = float(self.mass_matrix(q0)[0, 0])
        m11_rigid = float(
            self.mass_matrix(np.array([float(q0[0]), offset], dtype=np.float64))[0, 0]
        )
        mass_flex = (m11_flex - club_free_terms) / float(r_flex @ r_flex)
        mass_rigid = (m11_rigid - club_free_terms) / float(r_rigid @ r_rigid)
        i_flex = self.Ic2 + self.m2 * float(r_flex @ r_flex)
        i_rigid = self.Ic2 + self.m2 * float(r_rigid @ r_rigid)
        parity = RigidifiedShaftParity(
            mass_error_kg=abs(mass_flex - mass_rigid),
            inertia_error_kgm2=abs(i_flex - i_rigid),
            initial_pose_error_m=float(np.linalg.norm(p_flex - p_rigid)),
        )
        return parity, offset
