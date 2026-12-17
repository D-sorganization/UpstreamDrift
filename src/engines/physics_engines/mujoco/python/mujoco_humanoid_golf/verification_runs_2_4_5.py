"""Queued Runs 2, 4, 5 of #16735 (#16738) on purpose-built MuJoCo models.

Calculation reference (SI, float64, right-handed Z-up world, RK4 integrator):

- Swing chain (Runs 2 and 5): a 50 kg base with two box feet carries three
  vertical-axis hinges (torso, arm, club). Joint torques follow the fixed
  ``TORQUE_SCHEDULE`` (drive, then brake), applied through ``qfrc_applied``;
  impact is ``T_IMPACT_S`` after start. ``free`` mode has no floor and zero
  gravity; ``mu_0.4``/``mu_0.8`` set the foot/floor Coulomb friction.
- Run 2: a 5 ms grip pulse of +/-10 N, perpendicular to the shaft in the
  horizontal plane, starts at ``t_impulse_ms`` before impact at the grip point
  moved by ``force_line_offset_m`` along the shaft and ``plane_offset_m`` along
  world z (full 2x2 factorial grid: zero offset correlation). Observables at
  impact: ``clubhead_speed_shares_mps[k] = (J_k qdot_k) . v_hat`` (sums to
  ``|v_head|``; the six free-joint dofs report as ``base``);
  ``directional_mobility = (v - v_control) . v_hat_control / (|F| * 5 ms)``
  (m/s per N s; 0 in the unpulsed control); per-foot CoP margin = distance from
  the normal-force-weighted contact CoP to the nearest foot edge (0 with no
  support, e.g. ``free``); ``friction_utilization = max ||F_t|| / (mu F_n)``.
- Noise-floor lock (all runs): ``N_REPEATS`` controls whose first coordinate
  is perturbed by ``k * JITTER_RAD`` give the repeat bound; the timestep delta
  is ``|q(dt) - q(dt/2)|``. The lock is built before any sweep trial runs.
- Run 4: a fixed-base two-link arm; constant torque ``TAU_RUN4_NM`` turns the
  proximal hinge from 0 to 90 deg; the distal hinge has damping ``c_gear``.
  ``W_act = tau * dtheta`` (exact for constant torque), ``W_diss = int c
  qdot^2 dt`` (trapezoid), ``closure_error = W_act - W_diss - dKE``. The base
  is the world body, so ground-frame power and work are 0 by construction.
  The metabolic proxy is eccentric actuator work ``int max(-P_act, 0) dt``,
  reported outside mechanical closure (no efficiency model).
- Run 5: torso/arm/club world angular velocities from the ``mu_0.8`` control;
  the FSP normal is the least-squares plane normal of the clubhead path,
  signed so the club spins positively. Bootstrap adds seeded Gaussian noise,
  low-pass filters (2nd-order Butterworth, zero phase) at each prespecified
  cutoff and compares peak order with the noise-free order; |omega| is
  analysed in parallel as context only. Default noise 0.1 rad/s is an
  IMU-grade white-noise assumption; agreement stays >= 0.98 to 0.3 rad/s and
  falls to 0.77-0.88 at 1 rad/s (the claim is then withheld).

Measured verdicts: the #16738 SPEC.md change-log row. Reproduce:
``python3 -m pytest tests/unit/engines/mujoco/test_verification_runs_2_4_5_16738.py``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt

from src.shared.python.contracts import PreconditionError
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.physics.verification_runs_protocol import (
    CUTOFFS_HZ,
    GRIP_PULSES_N,
    GROUND_MODES,
    IMPULSE_TIMES_MS,
    NoiseFloorLock,
    Run2TrialRecord,
    Run4TransferRecord,
    Run5PairedRobustnessResult,
    validate_run2_acceptance,
    validate_run4_acceptance,
    validate_run5_paired_robustness,
)
from src.shared.python.physics.verification_runs_protocol import (
    _flatten_run2 as run2_observables,
)

SEGMENTS = ("torso", "arm", "club")
T_IMPACT_S = 0.30
DT_S = 5e-4
PULSE_S = 0.005
PLANE_OFFSETS_M = (-0.02, 0.02)
FORCE_LINE_OFFSETS_M = (-0.05, 0.05)
RUN2_GRID = tuple(
    product(IMPULSE_TIMES_MS, GRIP_PULSES_N, PLANE_OFFSETS_M, FORCE_LINE_OFFSETS_M)
)
N_REPEATS = 5
JITTER_RAD = 1e-6
TAU_RUN4_NM = 20.0
C_GEAR_DAMPED = 0.5
#: segment -> (start_s, brake_s, torque_nm): +torque until brake, then
#: -BRAKE_FRACTION * torque. Chosen so the base stays in stick at mu 0.4 and
#: both feet keep CoP inside the sole; reduced-order (~3 m/s clubhead), not a
#: tour-speed swing.
TORQUE_SCHEDULE = {
    "torso": (0.00, 0.13, 20.0),
    "arm": (0.06, 0.20, 10.0),
    "club": (0.15, 1.00, 6.0),
}
BRAKE_FRACTION = 0.5
_FOOT_HALF = (0.13, 0.05)

_CHAIN_XML = """<mujoco><option timestep="{dt}" gravity="0 0 {g}" integrator="RK4"/>
<default><geom contype="0" conaffinity="0" friction="{mu} 0.005 0.0001"/></default>
<worldbody>{floor}<body name="base"><freejoint/>
<geom type="box" size="0.15 0.12 0.3" pos="0 0 0.5" mass="50"/>
<geom name="foot_left" type="box" size="0.13 0.05 0.02" pos="0 0.15 0.02" mass="1"
 contype="1" conaffinity="1"/>
<geom name="foot_right" type="box" size="0.13 0.05 0.02" pos="0 -0.15 0.02" mass="1"
 contype="1" conaffinity="1"/>
<body name="torso" pos="0 0 1.0"><joint name="torso" axis="0 0 1"/>
<geom type="box" size="0.12 0.18 0.15" mass="25"/>
<body name="arm" pos="0 0.2 0"><joint name="arm" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 0 0.6 0" size="0.04" mass="5"/>
<body name="club" pos="0 0.6 0"><joint name="club" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 0 1.0 0" size="0.01" mass="0.3"/>
<geom type="sphere" pos="0 1.0 0" size="0.03" mass="0.2"/>
<site name="grip" pos="0 0.1 0"/><site name="clubhead" pos="0 1.0 0"/>
</body></body></body></body></worldbody></mujoco>"""
_FLOOR = '<geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>'
_ARM_XML = """<mujoco><option timestep="{dt}" gravity="0 0 0" integrator="RK4"/>
<worldbody><body name="upper"><joint name="proximal" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="2"/>
<body name="lower" pos="0.5 0 0"><joint name="distal" axis="0 0 1" damping="{c}"/>
<geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="1"/>
</body></body></worldbody></mujoco>"""


class VerificationRunError(PreconditionError):
    """A Run 2/4/5 input violates its precondition (#16738)."""


@dataclass(frozen=True)
class GripPulse:
    """One prespecified Run 2 grip pulse."""

    t_impulse_ms: float
    grip_pulse_n: float
    plane_offset_m: float
    force_line_offset_m: float


@dataclass(frozen=True)
class SwingOutcome:
    """Run 2 record at impact plus the Run 5 trajectories."""

    record: Run2TrialRecord
    clubhead_velocity_mps: np.ndarray
    clubhead_speed_mps: float
    omega_world_radps: np.ndarray  # (steps, segments, 3)
    clubhead_path_m: np.ndarray  # (steps, 3)


@dataclass(frozen=True)
class Run2Result:
    control: Run2TrialRecord
    trials: tuple[Run2TrialRecord, ...]
    lock: NoiseFloorLock
    accepted: bool


@dataclass(frozen=True)
class Run4Result:
    ideal: Run4TransferRecord
    damped: Run4TransferRecord
    lock: NoiseFloorLock
    accepted: bool


def _check_dt(dt_s: float) -> None:
    if not (math.isfinite(dt_s) and 0.0 < dt_s <= 0.01):
        raise VerificationRunError(f"dt_s must be finite in (0, 0.01], got {dt_s}")


def _torques(t: float) -> list[float]:
    return [
        0.0 if t < start else (tau if t < brake else -BRAKE_FRACTION * tau)
        for start, brake, tau in (TORQUE_SCHEDULE[name] for name in SEGMENTS)
    ]


def _foot_support(
    model: mujoco.MjModel, data: mujoco.MjData, mu: float
) -> tuple[tuple[float, float], float | None]:
    margins, utilization, force = [], [], np.zeros(6)
    for foot in ("foot_left", "foot_right"):
        gid = model.geom(foot).id
        fn_sum, moment = 0.0, np.zeros(3)
        for i in range(data.ncon):
            con = data.contact[i]
            if gid not in (con.geom1, con.geom2):
                continue
            mujoco.mj_contactForce(model, data, i, force)
            if force[0] > 0.0:
                fn_sum += force[0]
                moment += force[0] * con.pos
                utilization.append(float(np.hypot(*force[1:3]) / (mu * force[0])))
        local = data.geom_xmat[gid].reshape(3, 3).T @ (
            moment / fn_sum - data.geom_xpos[gid] if fn_sum > 0.0 else np.zeros(3)
        )
        edge = min(_FOOT_HALF[0] - abs(local[0]), _FOOT_HALF[1] - abs(local[1]))
        margins.append(float(edge) if fn_sum > 0.0 else 0.0)
    return (margins[0], margins[1]), (max(utilization) if utilization else None)


def simulate_swing(
    ground_mode: str,
    dt_s: float = DT_S,
    pulse: GripPulse | None = None,
    jitter_rad: float = 0.0,
    control_velocity_mps: np.ndarray | None = None,
) -> SwingOutcome:
    """Simulate one swing to impact and return its Run 2 record at impact."""
    if ground_mode not in GROUND_MODES:
        raise VerificationRunError(f"ground_mode must be one of {GROUND_MODES}")
    _check_dt(dt_s)
    free = ground_mode == "free"
    mu = 1.0 if free else float(ground_mode.split("_")[1])
    model = mujoco.MjModel.from_xml_string(
        _CHAIN_XML.format(
            dt=dt_s,
            g=0.0 if free else -float(GRAVITY_M_S2),
            floor="" if free else _FLOOR,
            mu=mu,
        )
    )
    data = mujoco.MjData(model)
    hinge_dofs = [model.joint(n).dofadr[0] for n in SEGMENTS]
    data.qpos[7] += jitter_rad
    if not free:  # settle the stance on the floor before the swing starts
        for _ in range(round(0.2 / dt_s)):
            mujoco.mj_step(model, data)
        data.qvel[:] = 0.0
        data.time = 0.0
    club, site = model.body("club").id, model.site("clubhead").id
    n_steps = round(T_IMPACT_S / dt_s)
    first = round((T_IMPACT_S + pulse.t_impulse_ms / 1e3) / dt_s) if pulse else -1
    pulse_steps = range(first, first + round(PULSE_S / dt_s)) if pulse else range(0)
    omega, path = np.zeros((n_steps, len(SEGMENTS), 3)), np.zeros((n_steps, 3))
    for step in range(n_steps):
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[hinge_dofs] = _torques(step * dt_s)
        data.xfrc_applied[:] = 0.0
        if pulse and step in pulse_steps:
            axis = data.xmat[club].reshape(3, 3)[:, 1]
            normal = np.cross([0.0, 0.0, 1.0], axis)
            force = pulse.grip_pulse_n * normal / np.linalg.norm(normal)
            point = data.site_xpos[model.site("grip").id] + (
                pulse.force_line_offset_m * axis + [0.0, 0.0, pulse.plane_offset_m]
            )
            data.xfrc_applied[club, :3] = force
            data.xfrc_applied[club, 3:] = np.cross(point - data.xipos[club], force)
        mujoco.mj_step(model, data)
        for k, name in enumerate(SEGMENTS):
            omega[step, k] = _world_omega(model, data, name)
        path[step] = data.site_xpos[site]
    mujoco.mj_forward(model, data)
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, site)
    velocity = jacp @ data.qvel
    speed = float(np.linalg.norm(velocity))
    contributions = (jacp * data.qvel).T @ (velocity / speed)
    shares = {"base": float(math.fsum(contributions[:6]))}
    shares |= {
        n: float(contributions[d]) for n, d in zip(SEGMENTS, hinge_dofs, strict=True)
    }
    support = ((0.0, 0.0), None) if free else _foot_support(model, data, mu)
    margins, utilization = support
    mobility = 0.0
    if pulse is not None and control_velocity_mps is not None:
        v_hat = control_velocity_mps / np.linalg.norm(control_velocity_mps)
        mobility = float((velocity - control_velocity_mps) @ v_hat) / (
            abs(pulse.grip_pulse_n) * PULSE_S
        )
    spec = pulse or GripPulse(IMPULSE_TIMES_MS[0], GRIP_PULSES_N[0], 0.0, 0.0)
    record = Run2TrialRecord(
        spec.t_impulse_ms, ground_mode, spec.plane_offset_m, spec.force_line_offset_m,
        spec.grip_pulse_n, mobility, margins, utilization, shares,
    )  # fmt: skip
    return SwingOutcome(record, velocity, speed, omega, path)


def _world_omega(model: mujoco.MjModel, data: mujoco.MjData, body: str) -> np.ndarray:
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, model.body(body).id, vel, 0
    )
    return vel[:3]


def _lock(repeats: list[dict[str, float]], fine: dict[str, float]) -> NoiseFloorLock:
    base = repeats[0]
    arrays = {k: np.array([r[k] for r in repeats]) for k in base}
    bound = {k: float(np.max(np.abs(a - a.mean()))) for k, a in arrays.items()}
    delta = {k: abs(base[k] - fine[k]) for k in base}
    return NoiseFloorLock(bound, delta, locked_before_sweep=True, sweep_inspected=False)


def run2_grounded_impulse_sweep(ground_mode: str, dt_s: float = DT_S) -> Run2Result:
    """Lock the noise floor, then sweep every prespecified Run 2 pulse."""

    def observe(dt: float, jitter: float = 0.0) -> dict[str, float]:
        return run2_observables(simulate_swing(ground_mode, dt, None, jitter).record)

    repeats = [observe(dt_s, k * JITTER_RAD) for k in range(N_REPEATS)]
    lock = _lock(repeats, observe(dt_s / 2))
    control = simulate_swing(ground_mode, dt_s)
    v_ref, pulses = control.clubhead_velocity_mps, [GripPulse(*g) for g in RUN2_GRID]
    trials = tuple(
        simulate_swing(ground_mode, dt_s, p, 0.0, v_ref).record for p in pulses
    )
    accepted = validate_run2_acceptance(trials, lock, control=control.record)
    return Run2Result(control.record, trials, lock, bool(accepted))


def _transfer(c_gear: float, dt_s: float, jitter: float = 0.0) -> Run4TransferRecord:
    model = mujoco.MjModel.from_xml_string(_ARM_XML.format(dt=dt_s, c=c_gear))
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)
    data.qpos[1] = jitter
    mujoco.mj_forward(model, data)
    w_diss, p_diss, peak_power, eccentric = 0.0, 0.0, 0.0, 0.0
    while data.qpos[0] < math.pi / 2 and data.time < 5.0:
        data.qfrc_applied[0] = TAU_RUN4_NM
        mujoco.mj_step(model, data)
        p_new = c_gear * data.qvel[1] ** 2
        w_diss += 0.5 * (p_diss + p_new) * dt_s
        p_diss = p_new
        power = TAU_RUN4_NM * data.qvel[0]
        peak_power = max(peak_power, power)
        eccentric += max(-power, 0.0) * dt_s
    mujoco.mj_forward(model, data)
    w_act = TAU_RUN4_NM * float(data.qpos[0])
    return Run4TransferRecord(
        mode="damped" if c_gear > 0.0 else "ideal",
        w_positive_input_j=w_act,
        closure_error_j=w_act - w_diss - float(data.energy[1]),
        w_dissipated_j=w_diss,
        ground_frame_receiving_power_w=0.0,
        joint_actuator_power_w=peak_power,
        w_ground_recv_j=0.0,
        w_actuator_j=w_act,
        metabolic_isometric_eccentric_cost_j=eccentric,
    )


def run4_torque_angle_transfer(
    c_gear: float = C_GEAR_DAMPED, dt_s: float = DT_S
) -> Run4Result:
    """Ideal versus damped 0-90 deg transfer, gated against the noise floor."""
    if not (math.isfinite(c_gear) and c_gear > 0.0):
        raise VerificationRunError(f"c_gear must be finite and > 0: {c_gear}")
    _check_dt(dt_s)
    key = "w_dissipated_j"
    runs = [_transfer(c_gear, dt_s, k * JITTER_RAD) for k in range(N_REPEATS)]
    repeats = [{key: run.w_dissipated_j} for run in runs]
    lock = _lock(repeats, {key: _transfer(c_gear, dt_s / 2).w_dissipated_j})
    ideal, damped = _transfer(0.0, dt_s), _transfer(c_gear, dt_s)
    accepted = bool(validate_run4_acceptance(ideal, damped, lock))
    return Run4Result(ideal, damped, lock, accepted)


def _peak_order(signals: np.ndarray, dt_s: float) -> tuple[tuple[str, ...], np.ndarray]:
    times = np.argmax(signals, axis=0) * dt_s
    return tuple(SEGMENTS[i] for i in np.argsort(times, kind="stable")), times


def _bootstrap(
    signals: np.ndarray, dt_s: float, noise: float, n_boot: int, seed: int
) -> tuple[tuple[str, ...], dict[float, float], dict[str, tuple[float, float]]]:
    candidate, _ = _peak_order(signals, dt_s)
    rng = np.random.default_rng(seed)
    agreement, peak_times = {}, []
    for cutoff in CUTOFFS_HZ:
        b, a = butter(2, cutoff / (0.5 / dt_s))
        hits = 0
        for _ in range(n_boot):
            noisy = signals + rng.normal(0.0, noise, signals.shape)
            order, times = _peak_order(filtfilt(b, a, noisy, axis=0), dt_s)
            hits += order == candidate
            peak_times.append(times)
        agreement[cutoff] = hits / n_boot
    lo, hi = np.percentile(np.array(peak_times), [2.5, 97.5], axis=0)
    ci = {n: (float(lo[i]), float(hi[i])) for i, n in enumerate(SEGMENTS)}
    return candidate, agreement, ci


def run5_sequencing_robustness(
    n_boot: int = 200, noise_radps: float = 0.1, seed: int = 16738, dt_s: float = DT_S
) -> Run5PairedRobustnessResult:
    """Paired signed-FSP versus |omega| peak-order robustness of the control swing."""
    if n_boot < 10 or not (math.isfinite(noise_radps) and noise_radps >= 0.0):
        raise VerificationRunError("need n_boot >= 10 and finite noise_radps >= 0")
    swing = simulate_swing("mu_0.8", dt_s)
    path = swing.clubhead_path_m - swing.clubhead_path_m.mean(axis=0)
    normal = np.linalg.svd(path, full_matrices=False)[2][-1]
    signed = swing.omega_world_radps @ normal
    if signed[:, -1].mean() < 0.0:
        signed = -signed
    magnitude = np.linalg.norm(swing.omega_world_radps, axis=2)
    fsp_order, fsp_agree, fsp_ci = _bootstrap(signed, dt_s, noise_radps, n_boot, seed)
    abs_order, abs_agree, abs_ci = _bootstrap(
        magnitude, dt_s, noise_radps, n_boot, seed + 1
    )
    return validate_run5_paired_robustness(
        fsp_agreement_by_cutoff=fsp_agree,
        abs_omega_agreement_by_cutoff=abs_agree,
        candidate_fsp_order=fsp_order,
        abs_omega_order=abs_order,
        fsp_timing_intervals_s=fsp_ci,
        abs_omega_timing_intervals_s=abs_ci,
    )
