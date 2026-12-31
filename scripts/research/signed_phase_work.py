"""Signed work for one achieved two-arm phase. See docs/physics/signed_phase_work.md."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.shared.python.biomechanics.drift_control_transfer import (
    MIN_PHASE_NET_FRACTION,
    JointTransferTrajectory,
    PowerWorkDecomposition,
    compute_power_and_work,
    phase_array,
    phase_shares,
)
from src.shared.python.biomechanics.ztcf import compute_ztcf_accelerations

from .proximal_distal_energy import two_arm_closed_loop as arm

_HANDS = [2, 5]
_COMPONENTS = ("total", "drift", "control")


def _drift_forces(q: np.ndarray, v: np.ndarray, params: arm.TwoArmParams) -> np.ndarray:
    """Eliminate accelerations independently of the coupled KKT solver."""
    mass = arm.mass_matrix(q, params)
    coriolis = arm.coriolis_vector(q, v, params)
    gravity = arm.gravity_vector(q, params)
    free = compute_ztcf_accelerations(
        mass_matrix=mass, coriolis_vector=coriolis, gravity_vector=gravity
    )
    jac = arm.constraint_jacobian(q, params)
    gamma = arm._constraint_acceleration_bias(q, v, params)
    response = np.linalg.solve(mass, jac.T)
    gram = jac @ response
    # Multipliers act on the arms. The club receives their opposite.
    contacts = np.linalg.solve(gram, jac @ free + gamma)
    acceleration = free - response @ contacts
    constraint = jac @ acceleration + gamma
    balance = mass @ acceleration + jac.T @ contacts + coriolis + gravity
    solution = arm.DynamicsSolution(
        qddot=acceleration,
        multipliers_n=-contacts,
        contact_force_on_club_n=contacts.reshape(2, 2),
        constraint_rank=int(np.linalg.matrix_rank(jac, tol=params.rank_tolerance)),
        kkt_residual_norm=float(np.linalg.norm(np.concatenate((balance, constraint)))),
        acceleration_constraint_residual_norm=float(np.linalg.norm(constraint)),
    )
    return np.vstack(
        [
            arm._arm_joint_forces(q, v, solution, params, side=side)
            for side in ("right", "left")
        ]
    )


def _check_wrench(
    tr: JointTransferTrajectory,
    work: PowerWorkDecomposition,
    q: np.ndarray,
    v: np.ndarray,
    params: arm.TwoArmParams,
) -> tuple[float, float]:
    force_error = power_error = 0.0
    for i, (state, speed) in enumerate(zip(q, v, strict=True)):
        independent = _drift_forces(state, speed, params)
        error = float(np.max(np.abs(independent - tr.force_drift[i])))
        limit = 1e-11 * max(1.0, np.abs(independent).max())
        if not np.isfinite(error) or error > limit:
            raise ValueError("independent zero-command joint reactions disagree")
        force_error = max(force_error, error)
        pos, vel = tr.position[i], tr.velocity[i]
        for component in _COMPONENTS:
            forces = getattr(tr, f"force_{component}")[i, _HANDS]
            wrench = arm.contact_wrench(
                forces[0], forces[1], pos[2], pos[5], state[4:6], vel[2], vel[5]
            )
            center_power = wrench.resultant_force_n @ speed[4:6] + (
                wrench.moment_about_center_nm * speed[6]
            )
            powers = getattr(work, f"force_power_{component}")[i, _HANDS]
            difference = abs(float(center_power - powers.sum()))
            limit = 5e-8 * max(0.1, np.abs(powers).sum())
            if not np.isfinite(difference) or difference > limit:
                raise ValueError("grip and club-center power disagree")
            power_error = max(power_error, difference)
    return force_error, power_error


def _energy_error(
    tr: JointTransferTrajectory,
    work: PowerWorkDecomposition,
    q: np.ndarray,
    v: np.ndarray,
    params: arm.TwoArmParams,
) -> float:
    """Compare every segment's kinetic plus potential change to net boundary work."""
    errors: list[float] = []

    def check(
        mass: float,
        inertia: float,
        y: np.ndarray,
        velocity: np.ndarray,
        omega: np.ndarray,
        received: np.ndarray,
    ) -> None:
        energy = mass * (params.gravity_m_s2 * y + (velocity**2).sum(axis=1) / 2)
        energy += inertia * omega**2 / 2
        error = float(np.max(np.abs(energy - energy[0] - received)))
        limit = max(1e-10, 3e-4 * np.abs(np.diff(received)).sum())
        if not np.isfinite(error) or error > limit:
            raise ValueError("segment energy does not close within tolerance")
        errors.append(error)

    incoming = work.total_work_total
    for start in (0, 3):
        for j, mass, inertia in (
            (start, params.upper_mass_kg, params.upper_inertia_kg_m2),
            (start + 1, params.forearm_mass_kg, params.forearm_inertia_kg_m2),
        ):
            # Reaction couple acts at the proximal link's own angular speed.
            omega = tr.angular_velocity[:, j]
            power = tr.couple_total[:, j + 1] * omega
            couple = np.cumsum((power[1:] + power[:-1]) * np.diff(tr.time) / 2)
            received = incoming[:, j] - work.force_work_total[:, j + 1]
            received[1:] -= couple
            check(
                mass,
                inertia,
                tr.position[:, j : j + 2, 1].mean(axis=1),
                tr.velocity[:, j : j + 2].mean(axis=1),
                omega,
                received,
            )
    check(
        params.club_mass_kg,
        params.club_inertia_kg_m2,
        q[:, 5],
        v[:, 4:6],
        v[:, 6],
        incoming[:, _HANDS].sum(axis=1),
    )
    return max(errors)


def _interface(
    time: np.ndarray, work: PowerWorkDecomposition, columns: list[int]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    powers: dict[str, np.ndarray] = {}

    def combined(field: str) -> np.ndarray:
        return np.sum(getattr(work, field)[:, columns], axis=1)

    for component in _COMPONENTS:
        powers[component] = combined(f"total_power_{component}")
        result[component] = {
            "force_power_w": combined(f"force_power_{component}").tolist(),
            "couple_power_w": combined(f"couple_power_{component}").tolist(),
            "work_j": combined(f"total_work_{component}").tolist(),
        }
    result["phase_end_drift_control_pct"] = phase_shares(
        time, powers["drift"], powers["control"]
    )
    return result


def export_phase(
    time: np.ndarray,
    q: np.ndarray,
    qdot: np.ndarray,
    controls: tuple[arm.TwoArmControl, ...],
    params: arm.TwoArmParams,
) -> dict[str, Any]:
    """Return a JSON-ready phase including both boundary samples, or reject it."""
    time, q, qdot = map(phase_array, (time, q, qdot))
    phase_array([list(vars(command).values()) for command in controls])
    tr = arm.two_arm_joint_transfer_trajectory(time, q, qdot, controls, params)
    work = compute_power_and_work(tr)
    force_error, power_error = _check_wrench(tr, work, q, qdot, params)
    energy_error = _energy_error(tr, work, q, qdot, params)
    groups = {tr.joint_names[j]: [j] for j in (0, 1, 3, 4)}
    groups["hands_club"] = _HANDS
    return {
        "time_s": tr.time.tolist(),
        "model": tr.model_tier,
        "direction": "positive into distal segment",
        "split": "pointwise zero command at achieved state, control is the remainder",
        "grip_loop": "closed two-point grip, combined hand-to-club power",
        "shaft_spring": "rigid club, no spring energy",
        "min_net_to_gross": MIN_PHASE_NET_FRACTION,
        "max_segment_error_j": energy_error,
        "max_power_error_w": power_error,
        "max_drift_force_error_n": force_error,
        "interfaces": {
            name: _interface(tr.time, work, indices) for name, indices in groups.items()
        },
    }
