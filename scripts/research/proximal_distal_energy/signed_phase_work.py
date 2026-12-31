"""Signed work for one achieved two-arm phase. See docs/physics/signed_phase_work.md."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.shared.python.biomechanics.drift_control_transfer import (
    JointTransferTrajectory,
    PowerWorkDecomposition,
    compute_power_and_work,
)
from src.shared.python.biomechanics.ztcf import compute_ztcf_accelerations

from . import two_arm_closed_loop as arm

_POWER_W = 1e-6
_ENERGY_J = 1e-5
_FORCE_N = 1e-7
_MIN_FRACTION = 0.2
_HANDS = [2, 5]
_COMPONENTS = ("total", "drift", "control")


def phase_shares(
    time: np.ndarray, drift: np.ndarray, control: np.ndarray
) -> tuple[float, float] | None:
    """Signed percentages from phase power in watts, or None under cancellation."""
    time, drift, control = (np.asarray(a, dtype=float) for a in (time, drift, control))
    if (
        time.ndim != 1
        or time.size < 2
        or not np.all(np.diff(time) > 0)
        or drift.shape != time.shape
        or control.shape != time.shape
        or not np.all(np.isfinite([time, drift, control]))
    ):
        raise ValueError("expected aligned finite power and increasing phase times")
    d, c, gross = np.trapezoid(
        np.stack((drift, control, np.abs(drift) + np.abs(control))), time
    )
    net = d + c
    if not np.isfinite([gross, net]).all():
        raise ValueError("non-finite phase work")
    if net == 0 or abs(net) < _MIN_FRACTION * gross:
        return None
    return float(100 * (d / net)), float(100 * (c / net))


def _drift_forces(q: np.ndarray, v: np.ndarray, params: arm.TwoArmParams) -> np.ndarray:
    """Eliminate accelerations independently of the coupled KKT solver."""
    mass = arm.mass_matrix(q, params)
    free = compute_ztcf_accelerations(
        mass_matrix=mass,
        coriolis_vector=arm.coriolis_vector(q, v, params),
        gravity_vector=arm.gravity_vector(q, params),
    )
    jac = arm.constraint_jacobian(q, params)
    gamma = arm.constraint_acceleration_bias(q, v, params)
    response = np.linalg.solve(mass, jac.T)
    gram = jac @ response
    # Multipliers act on the arms. The club receives their opposite.
    contacts = np.linalg.solve(gram, jac @ free + gamma)
    acceleration = free - response @ contacts
    return arm.joint_reactions(q, v, acceleration, contacts.reshape(2, 2), params)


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
        if not np.isfinite(error) or error > _FORCE_N:
            raise ValueError("independent zero-command joint reactions disagree")
        force_error = max(force_error, error)
        for component in _COMPONENTS:
            forces = getattr(tr, f"force_{component}")[i, _HANDS]
            wrench = arm.contact_wrench(
                forces[0],
                forces[1],
                tr.position[i, 2],
                tr.position[i, 5],
                state[4:6],
                tr.velocity[i, 2],
                tr.velocity[i, 5],
            )
            center_power = wrench.resultant_force_n @ speed[4:6] + (
                wrench.moment_about_center_nm * speed[6]
            )
            point_power = getattr(work, f"force_power_{component}")[i, _HANDS].sum()
            difference = abs(float(center_power - point_power))
            if not np.isfinite(difference) or difference > _POWER_W:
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
        errors.append(float(np.max(np.abs(energy - energy[0] - received))))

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
    if not np.isfinite(errors).all() or max(errors) > _ENERGY_J:
        raise ValueError("segment energy does not close within tolerance")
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
        "min_net_to_gross": _MIN_FRACTION,
        "max_segment_error_j": energy_error,
        "max_power_error_w": power_error,
        "max_drift_force_error_n": force_error,
        "interfaces": {
            name: _interface(tr.time, work, indices) for name, indices in groups.items()
        },
    }
