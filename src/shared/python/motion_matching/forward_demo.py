"""Drive the full-body model through a swing with joint torques only (#18585).

One command integrates an actuated swing and the same swing with one
intervention, then writes metrics and traces. Use, method and
limits: ``docs/development/full_body_models/FORWARD_DEMO.md``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
    load_declared_rom,
    load_limits,
)
from src.shared.python.loop_nullspace.capacity import CapacitySubject
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ComputedTorqueGains,
    FullBodySimulator,
)
from src.shared.python.motion_matching.pipeline.constants import BALANCE, OMEGA_RAD_S
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.shooting_audit import (
    SUBSTEPS,
    plant,
    rms,
    sample,
)
from src.shared.python.motion_matching.tracking_controller import (
    _tracking_controller_from_gains,
)

Array = NDArray[np.float64]
REPOSITORY = Path(__file__).resolve().parents[4]
#: Relative effort (fraction of strength) against acceleration error (rad/s^2):
#: small, so effort only picks among torques that track equally well.
EFFORT_WEIGHT = 0.01
#: SciPy stops at one iteration per joint, too few once many torques saturate.
MAX_ITERATIONS = 2000


def allocate(
    response: Array, demand: Array, lower: Array, upper: Array
) -> tuple[Array, float]:
    """Torques inside hard bounds that best give ``response @ tau = demand``.

    Ties go to the least effort relative to strength. Returns the torques and
    the largest unmet acceleration. ``ValueError`` unless the inputs are finite,
    aligned and every range contains zero.
    """
    n = demand.size
    if response.shape != (n, n) or not lower.shape == upper.shape == (n,):
        raise ValueError("Allocation inputs must share one joint count")
    if not all(np.isfinite(x).all() for x in (response, demand, lower, upper)):
        raise ValueError("Allocation inputs must be finite")
    if np.any(lower > 0) or np.any(upper < 0):
        raise ValueError("Allocation bounds must contain zero")
    tau: Array = np.zeros(n)
    free = upper > lower
    if free.any():
        scale = np.maximum(-lower, upper)[free]
        effort = EFFORT_WEIGHT * np.eye(scale.size)
        matrix = np.vstack([response[:, free] * scale, effort])
        goal = np.concatenate([demand, np.zeros(scale.size)])
        low, high = lower[free] / scale, upper[free] / scale
        x = np.linalg.lstsq(matrix, goal, rcond=None)[0]
        if np.any(x < low) or np.any(x > high):
            solution = lsq_linear(
                matrix, goal, (low, high), method="bvls", max_iter=MAX_ITERATIONS
            )
            if not solution.success:
                raise FloatingPointError("Torque allocation did not converge")
            x = np.clip(solution.x, low, high)
        tau[free] = x * scale
    return tau, float(np.abs(response @ tau - demand).max())


def parse_intervention(text: str) -> dict[str, float]:
    """Read ``JOINT[,JOINT...]=SCALE`` as a strength scale per joint."""
    names, _, scale = text.partition("=")
    joints = names.split(",")
    try:
        value = float(scale)
    except ValueError as exc:
        raise ValueError("Intervention must read JOINT[,JOINT...]=SCALE") from exc
    if not all(joints) or len(set(joints)) != len(joints):
        raise ValueError("Intervention joints must be distinct names")
    if not 0 <= value < np.inf:
        raise ValueError("Intervention scale must be finite and nonnegative")
    return dict.fromkeys(joints, value)


@dataclass(frozen=True)
class ForwardRun:
    """One integrated swing; states have one row more than ``torque``."""

    joints: tuple[str, ...]
    columns: Any
    q: Array
    torque: Array
    unmet: Array
    lower: Array
    upper: Array
    samples: list[tuple[Any, ...]]
    expected: int
    failure: str | None


def _limits(bundle: InputBundle, joints: tuple[str, ...]) -> tuple[Any, ...]:
    """Negative and positive torque, range and assumed flag per joint."""
    spec = json.loads(bundle.spec_bytes)
    subject = CapacitySubject(
        mass_kg=spec["subject"]["mass_kg"], stature_m=spec["subject"]["stature_m"]
    )
    envelope = PhysiologicalEnvelope.from_spec(
        spec, subject, load_limits(), declared_rom=load_declared_rom()
    )
    slots = [envelope.names.index(name) for name in joints]
    return (
        envelope.tau_max_negative_nm[slots],
        envelope.tau_max_positive_nm[slots],
        envelope.rom_deg[slots],
        [name in envelope.assumed_torque_slots for name in joints],
    )


def simulate(
    bundle: InputBundle,
    impact: int,
    *,
    strength: float = 1.0,
    intervention: Mapping[str, float] | None = None,
) -> ForwardRun:
    """Integrate the torque-driven model from the bundle's start to ``impact``.

    ``strength`` multiplies every population torque limit and ``intervention``
    scales named joints on top. Each torque is held for one bundle step. A run
    that diverges keeps its completed prefix and names the failure.
    """
    if not 0 < strength < np.inf:
        raise ValueError("strength must be finite and positive")
    if bundle.target_q is None or bundle.target_time_s is None:
        raise ValueError("The bundle carries no target motion")
    if type(impact) is not int or not 2 <= impact < len(bundle.target_q):
        raise ValueError("impact must be a step index inside the target")
    times = np.arange(len(bundle.target_q), dtype=np.float64) * bundle.dt_s
    if not np.allclose(bundle.target_time_s, times):
        raise ValueError("The target must be sampled on the bundle step")
    sim = plant(bundle)
    active = sim.actuated
    joints = tuple(sim.names[i] for i in active)
    change = dict(intervention or {})
    if not change.keys() <= set(joints):
        raise ValueError(f"Intervention names unknown joints: {sorted(change)}")
    factor = strength * np.array([change.get(name, 1.0) for name in joints])
    negative, positive, _, _ = _limits(bundle, joints)
    lower, upper = -negative * factor, positive * factor
    unmet: list[float] = []

    def bounded(model: FullBodySimulator, q: Array, v: Array, wanted: Array) -> Array:
        response, offset = model.affine_dynamics(q, v)
        demand = wanted - offset[active]
        effort = np.zeros(model.nv)
        effort[active], short = allocate(response[active], demand, lower, upper)
        unmet.append(short)
        return effort

    def constant(*_: Any) -> Array:
        return held

    gains = ComputedTorqueGains(OMEGA_RAD_S, balance=BALANCE, inverse_fn=bounded)
    controller = _tracking_controller_from_gains(sim, times, bundle.target_q, gains)
    q, v = bundle.q0.copy(), bundle.v0.copy()
    held: Array = np.zeros(sim.nv)
    states, torques, samples = [q], [], []
    failure = None
    h = bundle.dt_s / SUBSTEPS
    try:
        with np.errstate(over="raise", invalid="raise"):
            for i in range(impact):
                held = controller(times[i], q, v)
                samples.append(sample(sim, q, v, held, []))
                for j in range(SUBSTEPS):
                    q, v, _ = sim.step(times[i] + j * h, q, v, constant, h)
                states.append(q)
                torques.append(held[active])
            samples.append(sample(sim, q, v, held, []))
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as error:
        failure = f"{type(error).__name__}: {error}"
    return ForwardRun(
        joints=joints,
        columns=active,
        q=np.array(states),
        torque=np.array(torques).reshape(-1, len(joints)),
        unmet=np.array(unmet),
        lower=lower,
        upper=upper,
        samples=samples,
        expected=impact,
        failure=failure,
    )


def club_paths(run: ForwardRun, bundle: InputBundle) -> tuple[Array, Array]:
    """World clubhead positions (m) of the run and its reference, step by step."""
    sim = plant(bundle)
    goal = [sim.frame_poses(q)["Clubhead"][:3, 3] for q in np.asarray(bundle.target_q)]
    return np.array([row[0] for row in run.samples]), np.array(goal)[: len(run.samples)]


def summarise(run: ForwardRun, bundle: InputBundle) -> dict[str, Any]:
    """Tracking, limit and residual metrics of the completed part of ``run``.

    Impact metrics are ``None`` unless the run reached impact. Strength use is
    relative to the unmodified limit, whatever strength was run.
    """
    goal = np.asarray(bundle.target_q)[: len(run.q)]
    angles, wanted = (np.rad2deg(x[:, run.columns]) for x in (run.q, goal))
    path, reference = club_paths(run, bundle)
    gap = np.linalg.norm(path - reference, axis=1)
    reached = run.failure is None
    speeds: list[float | None] = [None, None]
    if reached:
        steps = [p[-1] - p[-2] for p in (path, reference)]
        speeds = [float(np.linalg.norm(x) / bundle.dt_s) for x in steps]
    negative, positive, rom, assumed = _limits(bundle, run.joints)

    def excess(x: Array) -> Array:
        return np.maximum(rom[:, 0] - x, x - rom[:, 1]).max(axis=0).clip(0)

    bound = (run.torque >= run.upper - 1e-9) | (run.torque <= run.lower + 1e-9)
    use = np.maximum(run.torque / positive, -run.torque / negative)
    table = {
        "peak_torque_nm": np.abs(run.torque).max(axis=0, initial=0.0),
        "peak_use_of_population_limit": use.max(axis=0, initial=0.0),
        "steps_at_bound": bound.sum(axis=0),
        "range_excess_deg": excess(angles),
        "reference_range_excess_deg": excess(wanted),
        "torque_limit_assumed": assumed,
    }
    return {
        "reached_impact": reached,
        "completed_steps": len(run.torque),
        "expected_steps": run.expected,
        "failure": run.failure,
        "joint_rms_deg": rms(angles - wanted),
        "joint_max_deg": float(np.abs(angles - wanted).max()),
        "club_path_rms_m": rms(gap),
        "club_error_at_impact_m": float(gap[-1]) if reached else None,
        "club_speed_at_impact_m_s": speeds[0],
        "reference_speed_at_impact_m_s": speeds[1],
        "unmet_acceleration_max_rad_s2": float(run.unmet.max(initial=0.0)),
        "root_residual_max_n_nm": np.max([s[3] for s in run.samples], axis=0).tolist(),
        "weld_max_m_rad": np.max([s[4] for s in run.samples], axis=0).tolist(),
        "measured_ground_force": "unverified",
        "trajectory_sha256": hashlib.sha256(run.q.tobytes()).hexdigest(),
        "joints": {
            name: {key: float(column[k]) for key, column in table.items()}
            for k, name in enumerate(run.joints)
        },
    }


def output_directory(path: Path) -> Path:
    """Create ``path``; ``ValueError`` inside the repository, which is public."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPOSITORY):
        raise ValueError("Write demo outputs outside the repository")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _case(
    path: Path, impact: int, strength: float, change: Mapping[str, float]
) -> tuple[ForwardRun, dict[str, Any]]:
    bundle = InputBundle.load(path)
    run = simulate(bundle, impact, strength=strength, intervention=change)
    return run, summarise(run, bundle)


def main(argv: list[str] | None = None) -> int:
    """Run baseline and intervention; 0 when both reach impact, else 1."""
    from src.shared.python.motion_matching.forward_demo_video import write_video

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="same-input bundle (.npz)")
    parser.add_argument("impact", type=int, help="impact step of the bundle")
    parser.add_argument("out", type=Path, help="folder outside the repository")
    parser.add_argument("--intervene", required=True, metavar="JOINT[,JOINT]=SCALE")
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args(argv)
    change = parse_intervention(args.intervene)
    out = output_directory(args.out)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"  # inherited by the workers: repeatable and parallel
    with ProcessPoolExecutor(2) as pool:
        jobs = {
            name: pool.submit(_case, args.bundle, args.impact, args.strength, scales)
            for name, scales in (("baseline", {}), ("intervention", change))
        }
        results = {name: job.result() for name, job in jobs.items()}
    document: dict[str, Any] = {
        "note": f"Strength {args.strength:g} x population limit; then {args.intervene}",
        "bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
    }
    for name, (run, row) in results.items():
        document[name] = row
        np.savez_compressed(
            out / f"{name}.npz", q=run.q, torque=run.torque, joints=run.joints
        )
    text = json.dumps(document, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text, encoding="utf-8")
    runs = {name: run for name, (run, _) in results.items()}
    rows = {name: row for name, (_, row) in results.items()}
    bundle = InputBundle.load(args.bundle)
    write_video(out / "swing.gif", runs, rows, bundle, document["note"])
    return 0 if all(row["reached_impact"] for _, row in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
