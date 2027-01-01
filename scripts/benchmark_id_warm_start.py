"""Compare seeded MuJoCo polynomial starts under the Slice 1 audit (#18051)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.engines.physics_engines.mujoco.python.inverse_dynamics import (
    inverse_dynamics_mj_inverse,
)
from src.engines.physics_engines.mujoco.python.motion_matching.fit_swing import (
    MinimizerOptions,
    _warm_start_theta,
)
from src.engines.physics_engines.mujoco.python.motion_matching.torque_driver import (
    polynomial_torque_bounds,
)
from src.shared.python.motion_matching import shooting_audit as audit
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    fit_polynomial_torque_coefficients,
)
from src.shared.python.motion_matching.polynomial_torque import (
    POLY_DEGREE,
    evaluate_polynomial_torque,
)

Row = dict[str, Any]
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Case:
    """One calibrated same-input bundle and its inclusive impact frame."""

    bundle: Path
    impact: int
    grf: Path | None = None
    soles: Path | None = None


def _passes(shot: Row, measured: bool) -> bool:
    if (
        shot["failed"]
        or shot["diverged"]
        or not shot["reached_impact"]
        or shot["completed_steps"] != shot["expected_steps"]
        or shot["torque_clipped"]
        or not shot.get("rom_ok")
    ):
        return False
    for key, limit in audit.LIMITS.items():
        value = shot[key]
        if not measured and key == "grf_bw" and value == "unverified":
            continue
        if value == "unverified" or not np.isfinite(value) or value > limit:
            return False
    return True


def _adopt(cases: Row, budget: int) -> bool:
    if set(cases) != {"tour", "client"}:
        return False
    if cases["tour"]["target_sha256"] == cases["client"]["target_sha256"]:
        return False
    for case in cases.values():
        if tuple(r["seed"] for r in case["runs"]) != SEEDS:
            return False
        for row in case["runs"]:
            cold, warm = row["cold"], row["warm"]
            hit = warm["hit"]
            if hit is None or not 1 <= hit == warm["calls"] <= budget:
                return False
            if cold["hit"] is None:
                if cold["calls"] != budget:
                    return False
            elif not 2 * hit <= cold["hit"] == cold["calls"] <= budget:
                return False
    return True


def _loss(shot: Row) -> float:
    """Prefer any completed shot to divergence, then minimize relative errors."""
    if shot["diverged"]:
        return 2 - shot["completed_steps"] / shot["expected_steps"]
    cost = sum(
        shot[k] / v for k, v in audit.LIMITS.items() if v and shot[k] != "unverified"
    )
    return float(cost / (1 + cost))


class _StopSearch(Exception):
    """A success or the exact simulation budget terminates SLSQP."""


def _search(
    initial: np.ndarray,
    active: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    budget: int,
    evaluate: Callable[[np.ndarray], Row],
    measured: bool,
) -> Row:
    options = MinimizerOptions()
    best_loss = np.inf
    result: Row = {"calls": 0, "hit": None}

    def objective(x: np.ndarray) -> float:
        nonlocal best_loss
        candidate = initial.copy()
        candidate[active] = x
        shot = evaluate(candidate)
        result["calls"] += 1
        loss = _loss(shot)
        if _passes(shot, measured):
            result.update(hit=result["calls"], best=shot)
            raise _StopSearch
        if loss < best_loss:
            best_loss = loss
            result["best"] = shot
        if result["calls"] == budget:
            raise _StopSearch
        return loss

    lo, hi = bounds
    try:
        minimize(
            objective,
            initial[active],
            method=options.method,
            bounds=list(zip(lo[active].tolist(), hi[active].tolist(), strict=True)),
            options={"maxiter": budget, "ftol": options.ftol},
        )
    except _StopSearch:
        pass
    return result


def _measurement(path: Path | None, shape: tuple[int, ...]) -> Any:
    if path is None:
        return None
    values = audit.finite(np.load(path, allow_pickle=False))
    if values.ndim != len(shape) or any(
        size != want if want else size < 3
        for size, want in zip(values.shape, shape, strict=True)
    ):
        raise ValueError("Measurement does not match the audit grid")
    return values


def _worker(case: Case, seed: int, budget: int) -> Row:
    """Freeze all commands off-line. Each score uses a fresh native plant."""
    b = audit.InputBundle.load(case.bundle)
    n = case.impact
    _, _, effort = audit.schedules(b, n)
    assert b.target_q is not None
    sim = audit.plant(b)
    act = sim.actuated
    times = np.arange(n + 1, dtype=np.float64) * b.dt_s
    target = b.target_q[: n + 1]
    v, acc, _ = audit.reference_rates(times, target, None)
    raw = np.array(
        [inverse_dynamics_mj_inverse(sim, target[i], v[i], acc[i]) for i in range(n)]
    )
    spec = json.loads(b.spec_bytes)
    subject = spec["subject"]
    h = audit.positive(subject["stature_m"])
    envelope = audit.PhysiologicalEnvelope.from_spec(
        spec,
        audit.CapacitySubject(mass_kg=subject["mass_kg"], stature_m=h),
        audit.load_limits(),
        declared_rom=audit.load_declared_rom(),
    )
    measured = _measurement(case.grf, (n + 1, 3))
    soles = _measurement(case.soles, (n + 1, 2, 0, 2))

    def shoot(commands: np.ndarray) -> Row:
        shot = audit.shoot(b, commands, envelope, h, measured, soles)
        shot["divergence_s"] = (
            shot["completed_steps"] * b.dt_s if shot["diverged"] else None
        )
        return shot

    grid = times[:-1] / times[-1]

    def commands(theta: np.ndarray) -> np.ndarray:
        table = np.zeros_like(raw)
        rows = theta.reshape(len(act), POLY_DEGREE + 1)
        table[:, act] = [evaluate_polynomial_torque(rows, t) for t in grid]
        return table

    bounds = polynomial_torque_bounds(len(act))
    fit = fit_polynomial_torque_coefficients(grid, raw[:, act], POLY_DEGREE).ravel()
    warm = _warm_start_theta(MinimizerOptions(theta0=fit), *bounds, seed)
    cold = _warm_start_theta(MinimizerOptions(), *bounds, seed)
    active = np.random.default_rng(seed).permutation(fit.size)[: budget // 3]

    def optimize(initial: np.ndarray) -> Row:
        return _search(
            initial,
            active,
            bounds,
            budget,
            lambda x: shoot(commands(x)),
            measured is not None,
        )

    row: Row = {
        "seed": seed,
        "active": active.tolist(),
        "target_sha256": b.target_sha256,
        "bundle_sha256": hashlib.sha256(case.bundle.read_bytes()).hexdigest(),
    }
    if seed == SEEDS[0]:
        controller = audit.tracking_controller(
            sim, times, target, omega_rad_s=audit.OMEGA_RAD_S, balance=audit.BALANCE
        )
        tracking = np.array(
            [controller(times[i], b.reference_q[i], b.reference_v[i]) for i in range(n)]
        )
        row.update(
            effort,
            raw_id=shoot(raw),
            tracking=shoot(tracking),
            basis_fit_rms_nm=audit.rms((commands(fit) - raw)[:, act]),
            bounded_fit_rms_nm=audit.rms((commands(warm) - raw)[:, act]),
            impact=n,
            dt_s=b.dt_s,
        )
    return dict(row, cold=optimize(cold), warm=optimize(warm))


def run_trial(tour: Case, budget: int, client: Case | None = None) -> Row:
    """Return matched deterministic trials or refuse to issue an adoption verdict."""
    if type(budget) is not int or budget < 3:
        raise ValueError("Evaluation budget must be an integer >= 3")
    inputs = {"tour": tour}
    if client is not None:
        stop = min(tour.impact, client.impact) + 1
        targets = [audit.InputBundle.load(c.bundle).target_q for c in (tour, client)]
        left, right = targets
        if left is None or right is None or np.array_equal(left[:stop], right[:stop]):
            raise ValueError("Tour and client need distinct target swings")
        inputs["client"] = client
    cases: Row = {}
    jobs = [(case, seed, budget) for case in inputs.values() for seed in SEEDS]
    with multiprocessing.get_context("spawn").Pool(4, maxtasksperchild=1) as pool:
        results = pool.starmap(_worker, jobs * 2, chunksize=1)
    if results[: len(jobs)] != results[len(jobs) :]:
        raise RuntimeError("Clean processes disagree")
    for i, role in enumerate(inputs):
        runs = results[i * len(SEEDS) : (i + 1) * len(SEEDS)]
        first = runs[0]
        if len({row["bundle_sha256"] for row in runs}) != 1:
            raise RuntimeError("Input changed across seeds")
        cases[role] = {
            k: v
            for k, v in first.items()
            if k not in ("seed", "active", "cold", "warm")
        }
        cases[role]["runs"] = [
            {k: r[k] for k in ("seed", "active", "cold", "warm")} for r in runs
        ]
    return {
        "cases": cases,
        "budget": budget,
        "deterministic": True,
        "limits": audit.LIMITS,
        "rule": "Every seed on both targets must pass warm in at most half the cold calls or pass warm while cold exhausts without passing",
        "decision": "adopt_warm_seed" if _adopt(cases, budget) else "diagnostic_only",
    }


def main() -> None:
    """Print a strict JSON report; raw inverse dynamics is diagnostic only."""
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("tour", "client"):
        parser.add_argument("--" + role, type=Path, required=role == "tour")
        parser.add_argument("--" + role + "-impact", type=int, required=role == "tour")
        parser.add_argument("--" + role + "-grf", type=Path)
        parser.add_argument("--" + role + "-soles", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    tour = Case(args.tour, args.tour_impact, args.tour_grf, args.tour_soles)
    client = None
    if args.client or args.client_impact or args.client_grf or args.client_soles:
        if not args.client or not args.client_impact:
            parser.error("Specify both client bundle and impact")
        client = Case(
            args.client, args.client_impact, args.client_grf, args.client_soles
        )
    print(json.dumps(run_trial(tour, args.budget, client), allow_nan=False))


if __name__ == "__main__":
    os.environ.update(
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    main()
