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

G_STD = 9.80665

__all__ = [
    "AnalyticCoupledFixture",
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


def compute_coupled_ledger(
    *,
    q: Any,
    qdot: Any,
    u: Any,
    M: Any,
    B: Any,
    c_vec: Any,
    g_vec: Any,
    Kx: Any,
    Dx_dot: Any,
    J: Any = None,
    lam: Any = None,
    Q_other: Any = None,
    jdot_qdot: Any = None,
    contact_convention: ContactConvention = ContactConvention.FROZEN_REACTION,
    hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP,
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS,
    time_s: float = 0.0,
    active_set: tuple[int, ...] | None = None,
    zero_active_set: tuple[int, ...] | None = None,
) -> CoupledAccelerationLedger:
    """Compute the canonical 7-term coupled acceleration & power ledger at one state.

    Solves every signed generalized load through the identical SPD coupled mass
    matrix ``M(q)`` so shaft elastic and damping loads propagate cleanly across
    all generalized coordinates without double-counting.
    """
    if not isinstance(contact_convention, ContactConvention):
        raise ZvcfContractError("contact_convention must be a ContactConvention")
    if not isinstance(hand_wrench_frame, HandWrenchFrame):
        raise ZvcfContractError("hand_wrench_frame must be a HandWrenchFrame")
    if not isinstance(wrench_convention, WrenchConvention):
        raise ZvcfContractError("wrench_convention must be a WrenchConvention")

    t_val = validate_finite_float(time_s, "time_s")
    mass = validate_spd_mass_matrix(M)
    n_v = mass.shape[0]

    # q may have length n_q >= n_v (e.g. quaternion floating base); validate finite 1-D.
    q_arr = validate_real_vector(q, "q")
    if q_arr.shape[0] < n_v:
        raise ZvcfShapeMismatchError(
            f"q length {q_arr.shape[0]} cannot be smaller than nv={n_v}"
        )
    qdot_arr = validate_real_vector(qdot, "qdot", n_v)
    b_mat = validate_real_matrix(B, "B")
    if b_mat.shape[0] != n_v:
        raise ZvcfShapeMismatchError(f"B must have {n_v} rows, got {b_mat.shape}")
    n_u = b_mat.shape[1]
    u_arr = validate_real_vector(u, "u", n_u)

    c_arr = _optional_vector(c_vec, "c_vec", n_v)
    g_arr = _optional_vector(g_vec, "g_vec", n_v)
    kx_arr = _optional_vector(Kx, "Kx", n_v)
    dx_arr = _optional_vector(Dx_dot, "Dx_dot", n_v)
    q_other_arr = _optional_vector(Q_other, "Q_other", n_v)

    j_mat: Array | None = None
    m_con = 0
    if J is not None:
        j_mat = validate_real_matrix(J, "J", allow_empty_rows=True)
        if j_mat.shape[1] != n_v:
            raise ZvcfShapeMismatchError(f"J must have {n_v} cols, got {j_mat.shape}")
        m_con = j_mat.shape[0]

    bu = b_mat @ u_arr
    a_act = _solve_f64(mass, bu)
    a_coriolis = _solve_f64(mass, -c_arr)
    a_gravity = _solve_f64(mass, -g_arr)
    a_shaft_elastic = _solve_f64(mass, -kx_arr)
    a_shaft_damping = _solve_f64(mass, -dx_arr)
    a_other = _solve_f64(mass, q_other_arr)

    if contact_convention is ContactConvention.FROZEN_REACTION:
        if j_mat is not None and m_con > 0 and lam is not None:
            lam_eff = validate_real_vector(lam, "lam", m_con)
            jt_lam = j_mat.T @ lam_eff
        else:
            lam_eff = np.zeros(m_con, dtype=np.float64)
            jt_lam = np.zeros(n_v, dtype=np.float64)
        a_constraint = _solve_f64(mass, jt_lam)
        a_full = (
            a_act
            + a_coriolis
            + a_gravity
            + a_shaft_elastic
            + a_shaft_damping
            + a_constraint
            + a_other
        )
        # Canonical zvcf/2 excludes -Kx, -Dx_dot, -g, -c, constraint curvature
        a_zvcf_v2 = a_act
        a_ztcf_v1 = (
            a_coriolis
            + a_gravity
            + a_shaft_elastic
            + a_shaft_damping
            + a_constraint
            + a_other
        )
        a_drift = a_ztcf_v1
        a_zvbl_v1 = a_gravity + a_shaft_elastic + a_constraint + a_other
        a_gravity_only = a_gravity
        a_gravity_off = (
            a_act
            + a_coriolis
            + a_shaft_elastic
            + a_shaft_damping
            + a_constraint
            + a_other
        )
        a_shaft_elastic_only = a_shaft_elastic
        a_shaft_elastic_off = (
            a_act + a_coriolis + a_gravity + a_shaft_damping + a_constraint + a_other
        )
        a_single = np.stack(
            [_solve_f64(mass, b_mat[:, idx] * u_arr[idx]) for idx in range(n_u)],
            axis=0,
        )
    else:
        if (
            active_set is not None
            and zero_active_set is not None
            and active_set != zero_active_set
        ):
            raise ZvcfActiveSetMismatchError(
                f"active constraint set changed: {active_set} vs {zero_active_set}"
            )
        if j_mat is not None and m_con > 0:
            jdot_v = _optional_vector(jdot_qdot, "jdot_qdot", m_con)
            h_op, g_op = constraint_operators(mass, j_mat)
            minv = np.linalg.inv(mass)
            minv = 0.5 * (minv + minv.T)
            w_pinv = np.linalg.pinv(
                j_mat @ minv @ j_mat.T, rcond=_PINV_RTOL, hermitian=True
            )
            f_passive = -c_arr - g_arr - kx_arr - dx_arr + q_other_arr
            f_total = bu + f_passive
            lam_eff = -w_pinv @ (j_mat @ _solve_f64(mass, f_total) + jdot_v)
            jt_lam = j_mat.T @ lam_eff
            a_constraint = _solve_f64(mass, jt_lam)
            a_full = np.asarray(h_op @ f_total - g_op @ jdot_v, dtype=np.float64)
            a_zvcf_v2 = np.asarray(h_op @ bu, dtype=np.float64)
            a_ztcf_v1 = np.asarray(h_op @ f_passive - g_op @ jdot_v, dtype=np.float64)
            a_drift = a_ztcf_v1
            a_zvbl_v1 = np.asarray(
                h_op @ (-g_arr - kx_arr + q_other_arr), dtype=np.float64
            )
            a_gravity_only = np.asarray(h_op @ (-g_arr), dtype=np.float64)
            a_gravity_off = np.asarray(
                h_op @ (f_total + g_arr) - g_op @ jdot_v, dtype=np.float64
            )
            a_shaft_elastic_only = np.asarray(h_op @ (-kx_arr), dtype=np.float64)
            a_shaft_elastic_off = np.asarray(
                h_op @ (f_total + kx_arr) - g_op @ jdot_v, dtype=np.float64
            )
            a_single = np.stack(
                [
                    np.asarray(h_op @ (b_mat[:, idx] * u_arr[idx]), dtype=np.float64)
                    for idx in range(n_u)
                ],
                axis=0,
            )
        else:
            jt_lam = np.zeros(n_v, dtype=np.float64)
            a_constraint = np.zeros(n_v, dtype=np.float64)
            a_full = (
                a_act
                + a_coriolis
                + a_gravity
                + a_shaft_elastic
                + a_shaft_damping
                + a_other
            )
            a_zvcf_v2 = a_act
            a_ztcf_v1 = (
                a_coriolis + a_gravity + a_shaft_elastic + a_shaft_damping + a_other
            )
            a_drift = a_ztcf_v1
            a_zvbl_v1 = a_gravity + a_shaft_elastic + a_other
            a_gravity_only = a_gravity
            a_gravity_off = a_full - a_gravity
            a_shaft_elastic_only = a_shaft_elastic
            a_shaft_elastic_off = a_full - a_shaft_elastic
            a_single = np.stack(
                [_solve_f64(mass, b_mat[:, idx] * u_arr[idx]) for idx in range(n_u)],
                axis=0,
            )

    power = PowerBalanceLedger(
        power_elastic_w=float((-kx_arr) @ qdot_arr),
        power_damping_w=float((-dx_arr) @ qdot_arr),
        power_act_w=float(bu @ qdot_arr),
        power_gravity_w=float((-g_arr) @ qdot_arr),
        power_constraint_w=float(jt_lam @ qdot_arr),
        power_other_w=float(q_other_arr @ qdot_arr),
    )

    return CoupledAccelerationLedger(
        time_s=t_val,
        a_full=a_full,
        a_act=a_act,
        a_coriolis=a_coriolis,
        a_gravity=a_gravity,
        a_shaft_elastic=a_shaft_elastic,
        a_shaft_damping=a_shaft_damping,
        a_constraint=a_constraint,
        a_other=a_other,
        a_drift=a_drift,
        a_zvcf_v2=a_zvcf_v2,
        a_ztcf_v1=a_ztcf_v1,
        a_zvbl_v1=a_zvbl_v1,
        power=power,
        contact_convention=contact_convention,
        hand_wrench_frame=hand_wrench_frame,
        wrench_convention=wrench_convention,
        a_gravity_off=a_gravity_off,
        a_gravity_only=a_gravity_only,
        a_shaft_elastic_off=a_shaft_elastic_off,
        a_shaft_elastic_only=a_shaft_elastic_only,
        a_single_actuator_terms=a_single,
    )


@dataclass(frozen=True)
class AnalyticCoupledFixture:
    """2-DOF coupled planar arm + preloaded flexible shaft model in ``z_up_rh``.

    Rotation occurs about ``+Y`` in the ``X-Z`` plane with standard gravity
    ``g = [0, 0, -9.80665] m/s^2`` (Section 4.1 of issue #15824 spec).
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
        return (
            self.Ic1
            + self.m1 * self.lc1**2
            + self.Ic2
            + self.m2 * (self.L1**2 + self.lc2**2)
        )

    @property
    def beta(self) -> float:
        return self.m2 * self.L1 * self.lc2

    @property
    def delta(self) -> float:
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

    def rigidified_parity_at(self, q0: Array) -> tuple[RigidifiedShaftParity, float]:
        """Compute matched rigidified club offset and parity errors at ``q0``.

        Locking ``q_shaft = 0`` while applying static geometric offset
        ``club_angle_offset = q0[1]`` preserves total club mass ``m2``,
        composite inertia ``Ic2 + m2 * lc2^2`` about the grip, and the initial
        clubhead pose ``p_head(t0)`` to machine precision (< 1e-12).
        """
        offset = float(q0[1])
        q_rigid0 = np.array([float(q0[0]), 0.0], dtype=np.float64)
        p_flex = self.clubhead_position_world(q0, club_angle_offset=0.0)
        p_rigid = self.clubhead_position_world(q_rigid0, club_angle_offset=offset)
        i_flex = self.Ic2 + self.m2 * self.lc2**2
        i_rigid = self.Ic2 + self.m2 * self.lc2**2
        parity = RigidifiedShaftParity(
            mass_error_kg=abs(self.m2 - self.m2),
            inertia_error_kgm2=abs(i_flex - i_rigid),
            initial_pose_error_m=float(np.linalg.norm(p_flex - p_rigid)),
        )
        return parity, offset
