"""Optimise bounded joint torques over a whole forward swing (#18585).

The forward demo picks each torque greedily: it serves the acceleration wanted
now and cannot prepare for a moment when strength runs out. This module keeps
the same plant, integrator and hard limits and improves the full torque
schedule by control-limited differential dynamic programming (iLQR with a box
on the torques). Method, use and limits:
``docs/development/full_body_models/TORQUE_OPTIMISATION.md``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, fields
import functools
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from src.engines.physics_engines.mujoco.python.native_model import (
    _solve_kkt_dynamics,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.motion_matching.contact_kernel import (
    contact_law_kernel,
    torsional_moment_kernel,
)
from src.shared.python.motion_matching.forward_demo import (
    ForwardRun,
    _limits,
    output_directory,
    parse_intervention,
    simulate,
    summarise,
)
from src.shared.python.motion_matching.impact_force import reference_rates
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.shooting_audit import SUBSTEPS, plant, sample

Array = NDArray[np.float64]
logger = logging.getLogger(__name__)
#: Finite-difference step in native units (rad, m, rad/s, m/s).
DIFFERENCE = 1e-6
#: Step sizes tried together along one search direction.
ALPHAS = (1.0, 0.5, 0.2, 0.05)
#: Damping of the normalised torque step: start, smallest and largest value.
DAMPING = (1.0, 1e-6, 1e4)
#: Dampings tried together, relative to the last one that worked.
SPREAD = (0.1, 1.0, 10.0, 100.0)
#: Coordinate error (rad or m) at which a trial swing is given up.
LOST = 3.0
ERRORS = (FloatingPointError, np.linalg.LinAlgError, OverflowError)


@dataclass(frozen=True)
class Scales:
    """Error that costs one unit per term; smaller means tracked harder."""

    joint_rad: float = 0.035
    root: float = 0.035
    rate: float = 5.0
    club_m: float = 0.03
    final_club_m: float = 0.03
    final_speed_m_s: float = 1.0
    range_rad: float = 0.0175
    effort: float = 2.0

    def __post_init__(self) -> None:
        for field in fields(self):
            if not 0 < getattr(self, field.name) < np.inf:
                raise ValueError(f"{field.name} must be finite and positive")


def box_qp(hessian: Array, slope: Array, lower: Array, upper: Array) -> Any:
    """Minimise ``x H x / 2 + g x`` in a box by projected Newton steps.

    Returns the minimiser and the mask of coordinates not held at a bound.
    ``ValueError`` for an empty box, ``LinAlgError`` when ``hessian`` is not
    positive definite on the free coordinates.
    """
    if np.any(lower > upper):
        raise ValueError("Box bounds must be ordered")
    x = np.clip(np.zeros_like(slope), lower, upper)
    free = np.ones(slope.size, dtype=bool)
    for _ in range(100):
        gradient = slope + hessian @ x
        held = ((x <= lower) & (gradient > 0)) | ((x >= upper) & (gradient < 0))
        free = ~held & (upper > lower)
        if not free.any() or np.abs(gradient[free]).max() < 1e-10:
            break
        root = np.linalg.cholesky(hessian[np.ix_(free, free)])
        step = np.zeros_like(x)
        step[free] = -np.linalg.solve(root.T, np.linalg.solve(root, gradient[free]))
        size, best = 1.0, x
        while size > 1e-8:
            trial = np.clip(x + size * step, lower, upper)
            change = trial - x
            gain = gradient @ change + change @ hessian @ change / 2
            if gain <= 0.1 * (gradient @ change):
                best = trial
                break
            size /= 2
        if np.array_equal(best, x):
            break
        x = best
    return x, free


class SearchDynamics:
    """The plant's constrained acceleration without per-call bookkeeping.

    Same equations, contact law and weld solve as ``FullBodySimulator`` to
    rounding, several times faster. Only the search uses it; every reported
    swing is integrated by the plant itself.
    """

    def __init__(self, sim: Any) -> None:
        adapter = sim.adapter
        if adapter._support_planes:
            raise ValueError("The search supports one ground plane only")
        self.adapter, self.dof = adapter, sim.dof_indices
        spheres = adapter._spheres.values()
        self.sites = [info["site_id"] for info in spheres]
        self.radii = np.array([info["radius"] for info in spheres])
        self.normal = np.asarray(adapter.ground_plane.normal)
        nv = adapter.model.nv
        self.linear = np.zeros((len(self.sites), 3, nv))
        self.angular = np.zeros_like(self.linear)
        self.weld, self.weld_rate = np.zeros((2, 6, nv)), np.zeros((2, 6, nv))

    def _contact(self) -> Array:
        """Generalised ground force at the current position and velocity."""
        adapter, normal = self.adapter, self.normal
        mj, model, data = adapter._mj, adapter.model, adapter.data
        for k, site in enumerate(self.sites):
            mj.mj_jacSite(model, data, self.linear[k], self.angular[k], site)
        height = data.site_xpos[self.sites] @ normal
        depth = adapter.ground_plane.height_m + self.radii - height
        velocity = self.linear @ data.qvel
        rise = velocity @ normal
        law = contact_law_kernel(
            np.maximum(depth, 0.0),
            rise,
            velocity - rise[:, None] * normal,
            adapter.contact_parameters,
            xp=np,
        )
        load = law.normal_force_n
        force = load[:, None] * normal + law.tangential_force_n
        total = np.einsum("ki,kij->j", force, self.linear)
        if adapter._torsion_patch_m > 0:
            spin = torsional_moment_kernel(
                load,
                (self.angular @ data.qvel) @ normal,
                friction=adapter.contact_parameters.dynamic_friction,
                patch_radius_m=adapter._torsion_patch_m,
                transition_rad_s=adapter._torsion_rate_rad_s,
                xp=np,
            )
            total = total + np.einsum("k,i,kij->j", spin, normal, self.angular)
        return total

    def acceleration(self, q: Array, v: Array, effort: Array) -> Array:
        """Acceleration in specification order; the root carries no effort."""
        adapter = self.adapter
        mj, model, data = adapter._mj, adapter.model, adapter.data
        data.qpos[self.dof], data.qvel[self.dof] = q, v
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        force = self._contact() - data.qfrc_bias + adapter._neck_limit_torque()
        if adapter._passive_dofs.size:
            force = force + data.qfrc_passive
        force[self.dof] += effort
        for k, site in enumerate(adapter._closure):
            jac, rate = self.weld[k], self.weld_rate[k]
            body = int(model.site_bodyid[site])
            mj.mj_jacSite(model, data, jac[:3], jac[3:], site)
            mj.mj_jacDot(model, data, rate[:3], rate[3:], data.site_xpos[site], body)
        jac = self.weld[0] - self.weld[1]
        drift = (self.weld_rate[0] - self.weld_rate[1]) @ data.qvel
        mass = full_mass_matrix(mj, model, data)
        return _solve_kkt_dynamics(mass, force, jac, drift)[self.dof]


class Problem:
    """One swing, its limits and its tracking cost, evaluated in one process."""

    def __init__(
        self, bundle: InputBundle, impact: int, strength: float, scales: Scales
    ) -> None:
        if bundle.target_q is None:
            raise ValueError("The bundle carries no target motion")
        if type(impact) is not int or not 2 <= impact < len(bundle.target_q):
            raise ValueError("impact must be a step index inside the target")
        if not 0 < strength < np.inf:
            raise ValueError("strength must be finite and positive")
        self.bundle, self.impact, self.scales = bundle, impact, scales
        self.sim = sim = plant(bundle)
        self.fast = SearchDynamics(sim)
        self.nv, self.active = sim.nv, sim.actuated
        self.joints = tuple(sim.names[i] for i in sim.actuated)
        negative, positive, rom, _ = _limits(bundle, self.joints)
        self.lower, self.upper = -negative * strength, positive * strength
        times = np.arange(impact + 1, dtype=np.float64) * bundle.dt_s
        self.goal: Array = np.asarray(bundle.target_q, dtype=np.float64)[: impact + 1]
        self.goal_rate = reference_rates(times, self.goal, None)[0]
        path = np.array([self.club(q) for q in self.goal])
        self.goal_club = path
        self.goal_club_rate = (path[-1] - path[-2]) / bundle.dt_s
        # A range is never tighter than the measured motion that must be tracked.
        seen = self.goal[:, self.active]
        self.low = np.minimum(np.deg2rad(rom[:, 0]), seen.min(axis=0))
        self.high = np.maximum(np.deg2rad(rom[:, 1]), seen.max(axis=0))

    def club(self, q: Array) -> Array:
        """World clubhead position (m)."""
        return np.array(self.sim.frame_poses(q)["Clubhead"][:3, 3])

    def residual(self, i: int, x: Array) -> Array:
        """Scaled errors of state ``x`` at step ``i``; their squares are the cost."""
        s, nv = self.scales, self.nv
        q, v = x[:nv], x[nv:]
        size = np.full(nv, s.joint_rad)
        size[:6] = s.root
        angle = q[self.active]
        over = np.maximum(angle - self.high, 0) - np.maximum(self.low - angle, 0)
        gap = self.club(q) - self.goal_club[i]
        parts = [
            (q - self.goal[i]) / size,
            (v - self.goal_rate[i]) / s.rate,
            over / s.range_rad,
            gap / s.club_m,
        ]
        if i == self.impact:
            h = self.bundle.dt_s
            rate = (self.club(q) - self.club(q - h * v)) / h
            parts += [
                gap / s.final_club_m,
                (rate - self.goal_club_rate) / s.final_speed_m_s,
            ]
        return np.concatenate(parts)

    def advance(self, x: Array, torque: Array, *, exact: bool = False) -> Array:
        """State after one bundle step under ``torque`` held constant.

        ``exact`` integrates the plant itself, as every reported swing does.
        """
        effort = np.zeros(self.nv)
        effort[self.active] = torque
        q, v = x[: self.nv], x[self.nv :]
        h = self.bundle.dt_s / SUBSTEPS
        if exact:
            for _ in range(SUBSTEPS):
                q, v, _ = self.sim.step(0.0, q, v, lambda *_: effort, h)
            return np.concatenate([q, v])
        solve = self.fast.acceleration
        for _ in range(SUBSTEPS):
            a1 = solve(q, v, effort)
            v2 = v + h / 2 * a1
            a2 = solve(q + h / 2 * v, v2, effort)
            v3 = v + h / 2 * a2
            a3 = solve(q + h / 2 * v2, v3, effort)
            v4 = v + h * a3
            a4 = solve(q + h * v3, v4, effort)
            q = q + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
            v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return np.concatenate([q, v])

    def linearise(self, i: int, x: Array, torque: Array) -> tuple[Array, ...]:
        """Step matrices ``A, B`` and the residual with its Jacobian at ``x``.

        The continuous dynamics are differenced once and integrated exactly
        over the step, which keeps the stiff ground contact stable.
        """
        nv, n = self.nv, 2 * self.nv
        response, _ = self.sim.affine_dynamics(x[:nv], x[nv:])
        effort = np.zeros(nv)
        effort[self.active] = torque
        solve = self.fast.acceleration
        base, here = solve(x[:nv], x[nv:], effort), self.residual(i, x)
        rates, slope = np.empty((nv, n)), np.empty((here.size, n))
        for j in range(n):
            moved = x.copy()
            moved[j] += DIFFERENCE
            rates[:, j] = solve(moved[:nv], moved[nv:], effort) - base
            slope[:, j] = self.residual(i, moved) - here
        rates, slope = rates / DIFFERENCE, slope / DIFFERENCE
        full = np.zeros((n + torque.size,) * 2)
        full[:nv, nv:n] = np.eye(nv)
        full[nv:n, :n], full[nv:n, n:] = rates, response
        full = expm(full * self.bundle.dt_s)
        return full[:n, :n], full[:n, n:], here, slope

    def price(self, start: int, states: Array, torques: Array) -> float:
        """Mean running cost of the window plus the impact cost."""
        strong = np.maximum(-self.lower, self.upper)
        strong = np.where(strong > 0, strong, 1.0)
        count = len(torques)
        total = float(np.sum((torques / strong / self.scales.effort) ** 2)) / count
        for k, x in enumerate(states[1:], start=1):
            weight = 1.0 if k == count else 1.0 / count
            total += weight * float(np.sum(self.residual(start + k, x) ** 2))
        return total


@dataclass(frozen=True)
class Policy:
    """Torque change ``alpha * open + gain @ (x - states)`` on ``torques``."""

    states: Array
    torques: Array
    open: Array
    gain: Array


def backward(problem: Problem, rows: Sequence[Any], torques: Array, damping: float):
    """Best bounded torque change and feedback for every step of the window.

    ``rows[k]`` is :meth:`Problem.linearise` at step ``k``; the last row holds
    impact. Returns the open change, the gains and the predicted cost drop.
    """
    strong = np.maximum(-problem.lower, problem.upper)
    strong = np.where(strong > 0, strong, 1.0)
    count, m = len(torques), strong.size
    effort = 2 / count / problem.scales.effort**2
    _, _, r, j = rows[-1]
    vx, vxx = 2 * j.T @ r, 2 * j.T @ j
    change = np.empty_like(torques)
    gains = np.empty((count, m, j.shape[1]))
    drop = 0.0
    for k in reversed(range(count)):
        a, b, r, j = rows[k]
        b, u = b * strong, torques[k] / strong
        weight = 2 / count if k else 0.0  # the first state is given
        qx = weight * j.T @ r + a.T @ vx
        qu = effort * u + b.T @ vx
        qxx = weight * j.T @ j + a.T @ vxx @ a
        cross = b.T @ vxx @ a
        quu = effort * np.eye(m) + b.T @ vxx @ b
        damped = quu + damping * np.eye(m)
        step, free = box_qp(
            damped, qu, problem.lower / strong - u, problem.upper / strong - u
        )
        gain = np.zeros_like(cross)
        if free.any():
            gain[free] = -np.linalg.solve(damped[np.ix_(free, free)], cross[free])
        drop -= float(qu @ step + step @ quu @ step / 2)
        vx = qx + gain.T @ (quu @ step + qu) + cross.T @ step
        vxx = qxx + gain.T @ quu @ gain + gain.T @ cross + cross.T @ gain
        vxx = (vxx + vxx.T) / 2
        change[k], gains[k] = step * strong, gain * strong[:, None]
    return change, gains, drop


def roll(
    problem: Problem, start: int, policy: Policy, alpha: float
) -> tuple[Array, Array]:
    """Integrate ``policy`` from step ``start`` with torques clipped to limits.

    Raises ``FloatingPointError`` when the swing diverges.
    """
    x, states, torques = policy.states[0], [policy.states[0]], []
    with np.errstate(over="raise", invalid="raise"):
        for k, torque in enumerate(policy.torques):
            wanted = torque + alpha * policy.open[k]
            wanted = wanted + policy.gain[k] @ (x - policy.states[k])
            torques.append(np.clip(wanted, problem.lower, problem.upper))
            x = problem.advance(x, torques[-1])
            gap = np.abs(x[: problem.nv] - problem.goal[start + k + 1]).max()
            if not gap < LOST:
                raise FloatingPointError("The swing left its reference")
            states.append(x)
    return np.array(states), np.array(torques)


@functools.lru_cache(maxsize=2)
def _problem(path: Path, impact: int, strength: float, scales: Scales) -> Problem:
    return Problem(InputBundle.load(path), impact, strength, scales)


def _linear_job(key: Any, jobs: Sequence[Any]) -> list[Any]:
    return [_problem(*key).linearise(*job) for job in jobs]


def _roll_job(key: Any, start: int, policy: Policy, alpha: float) -> Any:
    problem = _problem(*key)
    try:
        states, torques = roll(problem, start, policy, alpha)
        return problem.price(start, states, torques), states, torques
    except ERRORS:
        return np.inf, None, None


def _linear_rows(
    pool: ProcessPoolExecutor, key: Any, start: int, states: Array, torques: Array
) -> list[Any]:
    """:meth:`Problem.linearise` along a window, the last row at its final state."""
    held = np.vstack([torques, torques[-1:]])
    jobs = [(start + k, states[k], held[k]) for k in range(len(states))]
    parts = [jobs[k : k + 12] for k in range(0, len(jobs), 12)]
    done = pool.map(functools.partial(_linear_job, key), parts)
    return [row for part in done for row in part]


def smooth_noise(seed: int, shape: tuple[int, int], size: Array) -> Array:
    """Repeatable random torque change, smooth over about 50 steps."""
    rng = np.random.default_rng(seed)
    knots = np.linspace(0, shape[0] - 1, max(2, shape[0] // 50 + 1))
    table = rng.normal(size=(knots.size, shape[1])) * size
    steps = np.arange(shape[0])
    return np.stack([np.interp(steps, knots, row) for row in table.T], axis=1)


def improve(
    pool: ProcessPoolExecutor,
    key: Any,
    start: int,
    states: Array,
    torques: Array,
    *,
    iterations: int,
    seed: int = 0,
    noise: float = 0.05,
    keep: Callable[[Array, Array], None] | None = None,
) -> dict[str, Any]:
    """Lower the cost of one window; ``seed`` 0 starts from the given torques.

    Other seeds first disturb the torques by ``noise`` of strength. The cost
    never rises between accepted iterations. Torques stay inside the limits.
    ``keep`` receives the states and torques of every accepted iteration.
    """
    problem = _problem(*key)
    cost = problem.price(start, states, torques)
    history, damping = [cost], DAMPING[0]
    for turn in range(iterations):
        rows = _linear_rows(pool, key, start, states, torques)
        disturbed = seed != 0 and turn == 0
        trials = []
        for factor in SPREAD:
            try:
                size = float(np.clip(damping * factor, *DAMPING[1:]))
                change, gains, _ = backward(problem, rows, torques, size)
            except np.linalg.LinAlgError:
                continue
            if disturbed:
                change = smooth_noise(seed, change.shape, noise * problem.upper)
            policy = Policy(states, torques, change, gains)
            trials += [
                (size, pool.submit(_roll_job, key, start, policy, alpha))
                for alpha in ALPHAS
            ]
        done = [(job.result(), size) for size, job in trials]
        finite = [row for row in done if np.isfinite(row[0][0])]
        if not finite:
            break
        best, size = min(finite, key=lambda row: row[0][0])
        if not disturbed and best[0] >= cost:
            break
        last, (cost, states, torques) = cost, best
        damping = size
        history.append(cost)
        if keep is not None:
            keep(states, torques)
        logger.info("seed %d turn %d cost %.5g damping %.1g", seed, turn, cost, size)
        if not disturbed and last - cost < 1e-4 * last:
            break
    return {"states": states, "torques": torques, "history": history}


def replay(problem: Problem, torques: Array, policy: Any = None, scale: Any = None):
    """Integrate a full swing from the bundle start as a :class:`ForwardRun`.

    Without ``policy`` the torques are a fixed schedule and nothing corrects
    the motion. With ``policy = (states, gains)`` the torques follow
    the state. ``scale`` multiplies each joint's limits.
    """
    factor = np.ones(len(problem.joints)) if scale is None else scale
    lower, upper = problem.lower * factor, problem.upper * factor
    x = np.concatenate([problem.bundle.q0, problem.bundle.v0])
    states, used, samples = [x], [], []
    failure, nv = None, problem.nv

    def measure(x: Array, torque: Array) -> None:
        effort = np.zeros(nv)
        effort[problem.active] = torque
        samples.append(sample(problem.sim, x[:nv], x[nv:], effort, []))

    try:
        with np.errstate(over="raise", invalid="raise"):
            for i, torque in enumerate(torques):
                if policy is not None:
                    torque = torque + policy[1][i] @ (x - policy[0][i])
                torque = np.clip(torque, lower, upper)
                measure(x, torque)
                x = problem.advance(x, torque, exact=True)
                states.append(x)
                used.append(torque)
            measure(x, used[-1])
    except ERRORS as error:
        failure = f"{type(error).__name__}: {error}"
    table = np.array(states)
    run = ForwardRun(
        joints=problem.joints,
        columns=problem.active,
        q=table[:, :nv],
        torque=np.array(used).reshape(-1, len(problem.joints)),
        unmet=np.zeros(0),
        lower=lower,
        upper=upper,
        samples=samples,
        expected=problem.impact,
        failure=failure,
    )
    return run, table


def _baseline_job(key: Any) -> Array:
    path, impact, strength, _ = key
    return simulate(InputBundle.load(path), impact, strength=strength).torque


def _replay_job(key: Any, torques: Array, policy: Any, change: Mapping[str, float]):
    problem = _problem(*key)
    if not change.keys() <= set(problem.joints):
        raise ValueError(f"Intervention names unknown joints: {sorted(change)}")
    scale = np.array([change.get(name, 1.0) for name in problem.joints])
    run, table = replay(problem, torques, policy, scale)
    if not len(run.torque):
        raise FloatingPointError(f"No step completed: {run.failure}")
    row = summarise(run, problem.bundle)
    row["method"] = "open_loop_replay" if policy is None else "state_feedback_replay"
    row["unmet_acceleration_max_rad_s2"] = None  # no acceleration is demanded
    return run, table, row


def optimise(
    pool: ProcessPoolExecutor,
    key: Any,
    start: int,
    seeds: Sequence[int],
    iterations: int,
    warm: Array | None = None,
    folder: Path | None = None,
) -> dict[str, Any]:
    """Improve a swing from ``start`` to impact from several starts at once.

    ``warm`` replaces the greedy schedule as the starting point. Returns the
    cheapest result as full-length torques with the cost history of every seed.
    ``folder`` keeps the latest schedule of each seed, so a stopped run can go on.
    """
    problem = _problem(*key)
    if type(start) is not int or not 0 <= start < problem.impact - 1:
        raise ValueError("start must be a step index before impact")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("seeds must be distinct and nonnegative")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    shape = (problem.impact, len(problem.joints))
    base = pool.submit(_baseline_job, key).result() if warm is None else warm
    if base.shape != shape or not np.isfinite(base).all():
        raise ValueError("The starting schedule must cover the whole swing")
    base = np.clip(base, problem.lower, problem.upper)
    table = pool.submit(_replay_job, key, base, None, {}).result()[1]
    if len(table) != problem.impact + 1:
        raise ValueError("The starting schedule diverges before impact")

    def attempt(seed: int) -> dict[str, Any]:
        def keep(_: Array, torques: Array) -> None:
            if folder is not None:
                full = np.vstack([base[:start], torques])
                np.savez_compressed(folder / f"seed_{seed}.npz", torque=full)

        window = table[start:], base[start:]
        return improve(
            pool, key, start, *window, iterations=iterations, seed=seed, keep=keep
        )

    with ThreadPoolExecutor(len(seeds)) as threads:
        runs = list(threads.map(attempt, seeds))
    best = min(runs, key=lambda run: run["history"][-1])
    torques = np.vstack([base[:start], best["torques"]])
    histories = {str(s): run["history"] for s, run in zip(seeds, runs, strict=True)}
    states = np.vstack([table[:start], best["states"]])
    return {
        "greedy": base,
        "states": states,
        "torques": torques,
        "histories": histories,
    }


def feedback(pool: ProcessPoolExecutor, key: Any, states: Array, torques: Array):
    """Whole-swing feedback gains around an optimised schedule."""
    rows = _linear_rows(pool, key, 0, states, torques)
    return backward(_problem(*key), rows, torques, DAMPING[0])[1]


def main(argv: list[str] | None = None) -> int:
    """Optimise, replay without feedback, then repeat with one intervention."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="same-input bundle (.npz)")
    parser.add_argument("impact", type=int, help="impact step of the bundle")
    parser.add_argument("out", type=Path, help="folder outside the repository")
    parser.add_argument("--intervene", metavar="JOINT[,JOINT]=SCALE")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--start", type=int, default=0, help="first optimised step")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warm", type=Path, help="earlier .npz to continue from")
    args = parser.parse_args(argv)
    change = parse_intervention(args.intervene) if args.intervene else None
    out = output_directory(args.out)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"  # inherited by the workers
    warm = None
    if args.warm:
        with np.load(args.warm, allow_pickle=False) as data:
            warm = data["torque"]
    key = (args.bundle.resolve(), args.impact, args.strength, Scales())
    context = multiprocessing.get_context("spawn")  # one BLAS thread per worker
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        found = optimise(pool, key, args.start, args.seeds, args.iterations, warm, out)
        # The search integrates a fast copy of the plant. Follow its result with
        # feedback on the plant itself, then replay those torques unaided.
        policy = (
            found["states"],
            feedback(pool, key, found["states"], found["torques"]),
        )
        followed = pool.submit(_replay_job, key, found["torques"], policy, {}).result()
        schedules = (found["greedy"], followed[0].torque)
        jobs = [pool.submit(_replay_job, key, u, None, {}) for u in schedules]
        (_, _, before), (run, _, after) = [job.result() for job in jobs]
        document: dict[str, Any] = {
            "control": "fixed torque schedule, no feedback",
            "strength": args.strength,
            "bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
            "window": [args.start, args.impact],
            "cost_histories": found["histories"],
            "start": before,
            "optimised": after,
        }
        np.savez_compressed(
            out / "optimised.npz", q=run.q, torque=run.torque, joints=run.joints
        )
        if change is not None and after["reached_impact"]:
            job = pool.submit(_replay_job, key, found["torques"], policy, change)
            other, _, row = job.result()
            document["intervention"] = {
                "control": "optimised schedule with state feedback",
                "change": args.intervene,
                **row,
            }
            np.savez_compressed(
                out / "intervention.npz",
                q=other.q, torque=other.torque, joints=other.joints,
            )  # fmt: skip
    text = json.dumps(document, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text, encoding="utf-8")
    cases = [document[n] for n in ("optimised", "intervention") if n in document]
    return 0 if all(row["reached_impact"] for row in cases) else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    raise SystemExit(main())
