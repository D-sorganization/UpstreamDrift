"""Single-shot native KKT audit for same-input bundles (#18050)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.grf_cop_physics import evaluate_cop_bos_margin
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
    load_limits,
    load_declared_rom,
)
from src.shared.python.loop_nullspace.capacity import CapacitySubject
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    FullBodySimulator,
    evaluate_polynomial_torques,
)
from src.shared.python.motion_matching.impact_force import reference_rates
from src.shared.python.motion_matching.pipeline.constants import BALANCE, OMEGA_RAD_S
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.tracking_controller import tracking_controller

LIMITS = {
    "speed_fraction": 0.03,
    "path_m": 0.02,
    "joint_deg": 5,
    "force_bw": 0.02,
    "moment_bwh": 0.01,
    "negative_margin_m": 0,
    "weld_m": 0.001,
    "weld_deg": 1,
    "grf_bw": 0.1,
}
SUBSTEPS = 8


def rms(x: Any) -> float:
    """Return root mean square over all entries."""
    return float(np.sqrt(np.mean(np.square(x))))


def grf(predicted: Any, measured: Any, weight: float) -> float | str:
    """Normalize aligned world-force vector RMS by body weight when measured."""
    if measured is None:
        return "unverified"
    if measured.shape != predicted.shape or not np.isfinite(measured).all():
        raise ValueError("Expected aligned finite measured world GRF vectors")
    return rms(np.linalg.norm(predicted - measured, axis=1)) / weight


def check_commands(commands: Any) -> None:
    """Reject nonfinite or rooted efforts before simulator masking."""
    if (
        commands.ndim != 2
        or commands.shape[1] < 7
        or not np.isfinite(commands).all()
        or commands[:, :6].any()
    ):
        raise ValueError("Expected finite efforts and exactly zero root commands")


def plant(bundle: InputBundle) -> FullBodySimulator:
    """Construct an isolated native plant with only physical foot contact."""
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    class ContactOnly(NativeMujocoFullBodyModel):
        def generalized_forces(self, *args: Any, **kwargs: Any) -> Any:
            scratch = self.data.xfrc_applied
            if scratch.any():
                raise ValueError("Unexpected helper wrench")
            result = super().generalized_forces(*args, **kwargs)
            # Contact is already mapped into the returned generalized force.
            scratch.fill(0)
            return result

    adapter = ContactOnly(bundle.spec_bytes)
    m = adapter.model
    mj = adapter._mj
    # One tree grip and one site weld.
    if (
        m.nu
        or m.nmocap
        or m.neq != 1
        or m.eq_type[0] != mj.mjtEq.mjEQ_WELD
        or [m.eq_obj1id[0], m.eq_obj2id[0]] != list(adapter._closure)
    ):
        raise ValueError("Expected only the native dual grip")
    return FullBodySimulator(adapter)


def schedules(b: InputBundle, n: int) -> tuple[Any, Any, dict[str, float]]:
    """Freeze both command tables and measure offline feedback contributions."""
    sim = plant(b)
    if b.target_q is None:
        raise ValueError("Missing target")
    times, target = (
        np.asarray(np.arange(n + 1) * b.dt_s, dtype=np.float64),
        b.target_q[: n + 1],
    )
    rates, acc, _ = reference_rates(times, target, None)

    def controller(balance: Any) -> Any:
        return tracking_controller(
            sim, times, target, omega_rad_s=OMEGA_RAD_S, balance=balance
        )

    pd, full = controller(None), controller(BALANCE)
    feed, correction, balance = [], [], []
    for i, t in enumerate(times[:-1]):
        # At the exact reference the PD terms vanish. Never sample the shot.
        feed.append(pd(t, target[i], rates[i]))
        q, v = b.reference_q[i], b.reference_v[i]
        base = sim.inverse_dynamics(q, v, acc[i, sim.actuated])
        effort = pd(t, q, v)
        correction.append(effort - base)
        balance.append(full(t, q, v) - effort)
    theta = np.polynomial.polynomial.polyfit(times[:-1] / times[-1], feed, 6).T
    poly = [
        list(
            evaluate_polynomial_torques(
                theta, t, times[-1], sim.names, set(sim.root), normalize_time=True
            ).values()
        )
        for t in times[:-1]
    ]
    return (
        np.array(feed),
        np.array(poly),
        {"pd_rms_nm": rms(correction), "balance_rms_nm": rms(balance)},
    )


def contact(samples: Any, margins: list[float], outlines: Any = None) -> Any:
    """Return total world force and record each loaded foot's signed margin."""
    for side, suffix in enumerate(("_l", "_r")):
        foot = [s for name, s in samples.items() if name.endswith(suffix)]
        loads = np.array([s.normal_force_n[2] for s in foot])
        if outlines is not None and loads.sum() > 0:
            points = np.array([s.contact_point_m[:2] for s in foot])
            cop = np.average(points, axis=0, weights=loads)
            hull = outlines[side][ConvexHull(outlines[side]).vertices]
            margins.append(
                float(evaluate_cop_bos_margin(cop[None], hull).bos_margin_m[0])
            )
    return np.sum(
        [s.normal_force_n + s.friction_force_n for s in samples.values()], axis=0
    )


def sample(
    sim: Any, q: Any, v: Any, tau: Any, margins: list[float], outlines: Any = None
) -> tuple[Any, ...]:
    """Reconstruct root balance, weld error and frame observables at one state."""
    a = sim.adapter
    pos, vel = sim._map(q), sim._map(v)
    acc, lam = a.solve_with_multipliers(pos, vel, sim._map(tau))
    error = a.closure_errors()[0]
    bias, ground, samples = a.generalized_forces(pos, vel)
    mass, jac, _ = sim._mass_and_weld()
    residual = (mass @ a._vector(acc) + bias - ground - jac.T @ lam)[sim._dof[:6]]
    poses = sim.frame_poses(q)
    rotations = [poses[k][:3, :3] for k in ("Hip", "Torso", "LS", "Clubhead")]
    return (
        poses["Clubhead"][:3, 3],
        rotations,
        contact(samples, margins, outlines),
        np.linalg.norm(residual.reshape(2, 3), axis=1),
        np.linalg.norm(error.reshape(2, 3), axis=1),
    )


def shoot(
    b: InputBundle, commands: Any, env: Any, height: float, measured: Any, soles: Any
) -> dict[str, Any]:
    """Integrate one fixed schedule and label any incomplete prefix as divergent."""
    if b.target_q is None:
        raise ValueError("Missing target")
    check_commands(commands)
    sim = plant(b)
    a = sim.adapter
    cols = [env.names.index(sim.names[i]) for i in sim.actuated]
    efforts = commands[:, sim.actuated]
    bounded = np.clip(
        efforts, -env.tau_max_negative_nm[cols], env.tau_max_positive_nm[cols]
    )
    commands[:, sim.actuated] = bounded
    q, v = b.q0.copy(), b.v0.copy()
    states, frames = [], []
    margins: list[float] = []
    digest = hashlib.sha256()

    def held(t: float, x: Any, y: Any) -> Any:
        if a.data.xfrc_applied.any():
            raise ValueError("Unexpected helper wrench")
        return command

    try:
        with np.errstate(over="raise", invalid="raise"):
            for i in range(len(commands) + 1):
                command = commands[min(i, len(commands) - 1)]
                states.append(q)
                digest.update(np.stack([q, v]).tobytes())
                frames.append(
                    sample(
                        sim, q, v, command, margins, None if soles is None else soles[i]
                    )
                )
                if i == len(commands):
                    break
                for j in range(SUBSTEPS):
                    q, v, _ = sim.step(
                        (i + j / SUBSTEPS) * b.dt_s, q, v, held, b.dt_s / SUBSTEPS
                    )
                    if not np.isfinite([q, v]).all():
                        raise FloatingPointError("Nonfinite shot")
    except (FloatingPointError, np.linalg.LinAlgError):
        if len(frames) < 2:
            raise
        states = states[: len(frames)]
    complete = len(frames) == len(commands) + 1
    path, rot, forces, res, weld = map(np.asarray, zip(*frames, strict=True))
    ref = b.target_q[: len(states)]
    goal = np.array([sim.frame_poses(row)["Clubhead"][:3, 3] for row in ref])

    def speed(x: Any) -> float:
        return float(np.linalg.norm(x[-1] - x[-2]) / b.dt_s)

    peaks = [
        int(np.argmax((r[1:] * r[:-1].inv()).magnitude())) + 1
        for r in map(Rotation.from_matrix, rot.swapaxes(0, 1))
    ]
    weight = float(sim.mass_kg * np.linalg.norm(sim.gravity))
    angles = np.rad2deg(np.array(states)[:, sim.actuated])
    lo, hi = env.rom_deg[cols].T
    rom_ok = bool(np.all((angles >= lo) & (angles <= hi)))
    metrics: dict[str, Any] = {
        "speed_fraction": abs(speed(path) / speed(goal) - 1)
        if complete
        else "unverified",
        "path_m": rms(np.linalg.norm(path[:-1] - goal[:-1], axis=1)),
        "joint_deg": rms(angles - np.rad2deg(ref[:, sim.actuated])),
        "force_bw": rms(res[:, 0]) / weight,
        "moment_bwh": rms(res[:, 1]) / weight / height,
        "negative_margin_m": -min(margins) if margins else "unverified",
        "weld_m": weld[:, 0].max(),
        "weld_deg": np.rad2deg(weld[:, 1].max()),
        "grf_bw": grf(forces, measured if complete else None, weight),
    }
    return dict(
        **metrics,
        completed_steps=len(frames) - 1,
        reached_impact=complete,
        trajectory_sha256=digest.hexdigest(),
        peak_frames=peaks,
        torque_clipped=bool(np.any(efforts != bounded)),
        rom_ok=rom_ok,
        failed=([] if complete else ["diverged"])
        + ([] if rom_ok else ["rom"])
        + [k for k, vv in metrics.items() if vv != "unverified" and vv > LIMITS[k]],
    )


def run(path: Path, impact: int, measured: Any, soles: Any = None) -> dict[str, Any]:
    """Compare both schedules under one calibrated envelope and impact budget."""
    b = InputBundle.load(path)
    if (
        not 7 <= impact <= b.steps
        or b.target_q is None
        or b.target_time_s is None
        or len(b.target_time_s) <= impact
        or not np.allclose(
            b.target_time_s[: impact + 1], np.arange(impact + 1) * b.dt_s
        )
    ):
        raise ValueError("Need aligned target from zero through impact")
    if measured is not None and (
        measured.shape != (impact + 1, 3) or not np.isfinite(measured).all()
    ):
        raise ValueError("Expected finite GRF from zero through impact")
    if soles is not None and (
        soles.ndim != 4
        or soles.shape[:2] != (impact + 1, 2)
        or soles.shape[-1] != 2
        or not np.isfinite(soles).all()
    ):
        raise ValueError("Expected finite aligned left and right sole outlines")
    spec = json.loads(b.spec_bytes)
    subject = spec["subject"]
    h = subject["stature_m"]
    env = PhysiologicalEnvelope.from_spec(
        spec,
        CapacitySubject(mass_kg=subject["mass_kg"], stature_m=h),
        load_limits(),
        declared_rom=load_declared_rom(),
    )
    feed, poly, report = schedules(b, impact)
    return {
        **report,
        "impact_step": impact,
        "dt_s": b.dt_s,
        "substeps": SUBSTEPS,
        "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tracking": shoot(b, feed, env, h, measured, soles),
        "polynomial": shoot(b, poly, env, h, measured, soles),
    }


def main() -> None:
    """Require identical reports including sampled state hashes across workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("impact", type=int)
    parser.add_argument("--grf", type=Path)
    parser.add_argument("--soles", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        measured = np.load(args.grf, allow_pickle=False) if args.grf else None
        soles = np.load(args.soles) if args.soles else None
        report = run(args.bundle, args.impact, measured, soles)
        sys.stdout.write(json.dumps(report, allow_nan=False))
        return
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    cmd = [
        sys.executable,
        "-m",
        "src.shared.python.motion_matching.shooting_audit",
        *sys.argv[1:],
        "--worker",
    ]
    runs = [subprocess.check_output(cmd, env=env) for _ in range(2)]
    if runs[0] != runs[1]:
        raise RuntimeError("Clean processes disagree")
    sys.stdout.write(
        json.dumps(
            dict(deterministic=True, limits=LIMITS, **json.loads(runs[0])),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
