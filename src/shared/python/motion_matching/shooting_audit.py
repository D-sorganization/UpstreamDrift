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
from scipy.spatial import ConvexHull, QhullError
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
)
from src.shared.python.motion_matching.polynomial_torque import (
    evaluate_polynomial_torque,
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
BLOWUP = 1e15


class ShootingAuditInputError(ValueError):
    """Invalid audit data."""


class ShootingAuditGeometryError(ShootingAuditInputError):
    """Invalid support polygon."""


class ShootingAuditSecurityError(ShootingAuditInputError):
    """Unsafe array file."""


def finite(x: Any) -> Any:
    """Validate and coerce non-empty numeric array data to finite floats."""
    a = np.asarray(x)
    if not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ShootingAuditInputError("Expected finite numeric data")
    return a.astype(float, copy=False)


def positive(x: Any) -> float:
    """Validate and return a strictly positive finite scalar float."""
    if finite(x).ndim or x <= 0:
        raise ShootingAuditInputError("Expected positive scalar")
    return float(x)


def rms(x: Any) -> float:
    """Compute overflow-safe root-mean-square over finite numeric data."""
    a = finite(x)
    scale = float(np.abs(a).max())
    return scale * float(np.sqrt(np.mean((a / scale) ** 2))) if scale else 0.0


def grf(predicted: Any, measured: Any, weight: float) -> float | str:
    """Return weight-normalized 3D GRF RMS error or 'unverified' when absent."""
    weight = positive(weight)
    if measured is None:
        return "unverified"
    p = finite(predicted)
    m = finite(measured)
    if m.ndim != 2 or m.shape[1] != 3 or m.shape != p.shape:
        raise ShootingAuditInputError("Unaligned GRF")
    return rms(p - m) / weight * float(np.sqrt(3))


def check_commands(commands: Any, nv: int | None = None) -> Any:
    """Validate finite 2D generalized-force commands with zero root wrenches."""
    c = finite(commands)
    if c.ndim != 2 or c.shape[1] < 7 or nv not in (None, c.shape[1]) or c[:, :6].any():
        raise ShootingAuditInputError("Expected full efforts with zero root")
    return c.copy()


def plant(bundle: InputBundle) -> FullBodySimulator:
    """Construct an isolated native plant with only physical foot contact."""
    from src.engines.physics_engines.mujoco.python import full_body_model as native

    class ContactOnly(native.NativeMujocoFullBodyModel):
        def generalized_forces(self, *args: Any, **kwargs: Any) -> Any:
            scratch = self.data.xfrc_applied
            if scratch.any() or self.data.qfrc_applied[:6].any():
                raise ValueError("Unexpected helper wrench")
            result = super().generalized_forces(*args, **kwargs)
            scratch.fill(0)
            return result

    adapter = ContactOnly(bundle.spec_bytes)
    m = adapter.model
    mj = adapter._mj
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
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise ShootingAuditInputError("Expected integer impact")
    if not 7 <= n <= b.steps or b.target_q is None:
        raise ShootingAuditInputError("Invalid impact or target")
    times = finite(np.arange(n + 1) * positive(b.dt_s))
    if b.target_time_s is None or len(b.target_time_s) <= n or len(b.target_q) <= n:
        raise ShootingAuditInputError("Short target")
    t_ref = finite(b.target_time_s[: n + 1])
    if not np.allclose(t_ref, times) or np.any(np.diff(t_ref) <= 0):
        raise ShootingAuditInputError("Unaligned target")
    target = finite(b.target_q[: n + 1])
    sim = plant(b)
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
    u = times[:-1] / times[-1]
    theta = np.polynomial.polynomial.polyfit(u, feed, 6).T
    poly = [evaluate_polynomial_torque(theta, t) for t in u]
    report = {"pd_rms_nm": rms(correction), "balance_rms_nm": rms(balance)}
    return finite(feed), finite(poly), report


def contact(samples: Any, margins: list[float], outlines: Any = None) -> Any:
    """Return total world force and record each loaded foot's signed margin."""
    for side, suffix in enumerate(("_l", "_r")):
        foot = [s for name, s in samples.items() if name.endswith(suffix)]
        loads = np.array([s.normal_force_n[2] for s in foot])
        if outlines is not None and loads.sum() > 0:
            points = np.array([s.contact_point_m[:2] for s in foot])
            cop = np.average(points, axis=0, weights=loads)
            try:
                xy = finite(outlines[side])
                if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3:
                    raise ValueError
                if np.linalg.matrix_rank(xy - xy[0]) < 2:
                    raise ValueError
                hull = xy[ConvexHull(xy).vertices]
            except (QhullError, ValueError, np.linalg.LinAlgError) as exc:
                raise ShootingAuditGeometryError("Invalid sole") from exc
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
    q, v, tau = map(finite, (q, v, tau))
    a = sim.adapter
    pos, vel = sim._map(q), sim._map(v)
    acc, lam = a.solve_with_multipliers(pos, vel, sim._map(tau))
    error = a.closure_errors()[0]
    bias, ground, samples = a.generalized_forces(pos, vel)
    mass, jac, _ = sim._mass_and_weld()
    residual = (mass @ a._vector(acc) + bias - ground - jac.T @ lam)[sim._dof[:6]]
    poses = sim.frame_poses(q)
    rotations = [poses[k][:3, :3] for k in ("Hip", "Torso", "LS", "Clubhead")]
    force = contact(samples, margins, outlines)
    norms = np.linalg.norm(
        np.stack([residual.ravel(), error.ravel()]).reshape(2, 2, 3), axis=2
    )
    values = np.concatenate([norms.ravel(), force, poses["Clubhead"][:3, 3]])
    if not np.isfinite(values).all() or np.abs(values).max() > BLOWUP:
        raise FloatingPointError("Unstable shot")
    return poses["Clubhead"][:3, 3], rotations, force, *norms


def shoot(
    b: InputBundle, commands: Any, env: Any, height: float, measured: Any, soles: Any
) -> dict[str, Any]:
    """Integrate one fixed schedule and label any incomplete prefix as divergent."""
    dt, height = positive(b.dt_s), positive(height)
    sim = plant(b)
    commands = check_commands(commands, sim.nv)
    n = len(commands)
    if b.target_q is None or len(b.target_q) <= n:
        raise ShootingAuditInputError("Missing target")
    ref = finite(b.target_q[: n + 1])
    weight = positive(sim.mass_kg * np.linalg.norm(sim.gravity))
    cols = [env.names.index(sim.names[i]) for i in sim.actuated]
    efforts = commands[:, sim.actuated]
    bounded = np.clip(
        efforts, -env.tau_max_negative_nm[cols], env.tau_max_positive_nm[cols]
    )
    commands[:, sim.actuated] = bounded
    q, v = finite(b.q0).copy(), finite(b.v0).copy()
    states, frames = [], []
    margins: list[float] = []
    digest = hashlib.sha256()

    def held(t: float, x: Any, y: Any) -> Any:
        return command

    failure = []
    try:
        with np.errstate(over="raise", invalid="raise"):
            for i in range(n + 1):
                command = commands[min(i, n - 1)]
                states.append(q)
                digest.update(np.stack([q, v]).tobytes())
                outline = None if soles is None else soles[i]
                frames.append(sample(sim, q, v, command, margins, outline))
                if i == n:
                    break
                for j in range(SUBSTEPS):
                    q, v, _ = sim.step(
                        (i + j / SUBSTEPS) * dt, q, v, held, dt / SUBSTEPS
                    )
                    if not np.isfinite([q, v]).all() or np.max(np.abs([q, v])) > BLOWUP:
                        raise FloatingPointError("Nonfinite shot")
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
        failure.append("diverged")
    done = max(0, len(frames) - 1)
    status: dict[str, Any] = {
        "completed_steps": done,
        "expected_steps": n,
        "diverged": done < n,
        "reached_impact": done == n,
        "trajectory_sha256": digest.hexdigest(),
        "torque_clipped": bool(np.any(efforts != bounded)),
    }
    if failure:
        return dict(status, **dict.fromkeys(LIMITS, "unverified"), failed=failure)
    path, rot, forces, res, weld = map(np.asarray, zip(*frames, strict=True))
    goal = np.array([sim.frame_poses(row)["Clubhead"][:3, 3] for row in ref])

    def speed(x: Any) -> float:
        return float(np.linalg.norm(x[-1] - x[-2]) / dt)

    peaks = [
        int(np.argmax((r[1:] * r[:-1].inv()).magnitude())) + 1
        for r in map(Rotation.from_matrix, rot.swapaxes(0, 1))
    ]
    angles = np.rad2deg(np.array(states)[:, sim.actuated])
    lo, hi = env.rom_deg[cols].T
    rom_ok = bool(np.all((angles >= lo) & (angles <= hi)))
    metrics: dict[str, Any] = {
        "speed_fraction": abs(speed(path) / positive(speed(goal)) - 1),
        "path_m": rms(np.linalg.norm(path[:-1] - goal[:-1], axis=1)),
        "joint_deg": rms(angles - np.rad2deg(ref[:, sim.actuated])),
        "force_bw": rms(res[:, 0]) / weight,
        "moment_bwh": rms(res[:, 1]) / weight / height,
        "negative_margin_m": -min(margins) if margins else "unverified",
        "weld_m": weld[:, 0].max(),
        "weld_deg": np.rad2deg(weld[:, 1].max()),
        "grf_bw": grf(forces, measured, weight),
    }
    if not rom_ok:
        failure.append("rom")
    failure.extend(k for k, v in metrics.items() if v != "unverified" and v > LIMITS[k])
    return dict(metrics, **status, peak_frames=peaks, rom_ok=rom_ok, failed=failure)


def run(path: Path, impact: int, measured: Any, soles: Any = None) -> dict[str, Any]:
    """Compare both schedules under one calibrated envelope and impact budget."""
    b = InputBundle.load(path)
    feed, poly, report = schedules(b, impact)
    if measured is not None and finite(measured).shape != (impact + 1, 3):
        raise ShootingAuditInputError("Invalid GRF")
    if soles is not None:
        dims = finite(soles).shape
        if len(dims) != 4 or dims != (impact + 1, 2, dims[2], 2) or dims[2] < 3:
            raise ShootingAuditGeometryError("Invalid soles")
    spec = json.loads(b.spec_bytes)
    subject = spec["subject"]
    h = positive(subject["stature_m"])
    env = PhysiologicalEnvelope.from_spec(
        spec,
        CapacitySubject(mass_kg=subject["mass_kg"], stature_m=h),
        load_limits(),
        declared_rom=load_declared_rom(),
    )
    return {
        "code_sha": hashlib.sha256(Path(__file__).read_text().encode()).hexdigest(),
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
        try:
            measured = np.load(args.grf, allow_pickle=False) if args.grf else None
            soles = np.load(args.soles, allow_pickle=False) if args.soles else None
        except ValueError as exc:
            raise ShootingAuditSecurityError("Unsafe or invalid NPY") from exc
        report = run(args.bundle, args.impact, measured, soles)
        sys.stdout.write(json.dumps(report, allow_nan=False))
        return
    env = dict(os.environ, PYTHONHASHSEED="0")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    module = "src.shared.python.motion_matching.shooting_audit"
    cmd = [sys.executable, "-m", module, *sys.argv[1:], "--worker"]
    runs = [subprocess.check_output(cmd, env=env) for _ in range(2)]
    if runs[0] != runs[1]:
        raise RuntimeError("Clean processes disagree")
    result = dict(deterministic=True, limits=LIMITS, **json.loads(runs[0]))
    sys.stdout.write(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
