"""Whole-swing torque optimisation on synthetic motion only (#18585)."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import torque_optimisation as opt
from src.shared.python.motion_matching.forward_demo import REPOSITORY
from src.shared.python.motion_matching.same_input.bundle import InputBundle

pytestmark = pytest.mark.unit
SOURCE = (
    REPOSITORY / "docs/development/full_body_models/evidence"
    "/trunk_visuals/driver_v2_bundle.npz"
)
STEPS = 12


def test_box_qp_meets_the_optimality_conditions():
    rng = np.random.default_rng(3)
    for _ in range(20):
        root = rng.normal(size=(7, 7))
        hessian, slope = root @ root.T + 0.1 * np.eye(7), 5 * rng.normal(size=7)
        low, high = -rng.uniform(0, 1, 7), rng.uniform(0, 1, 7)
        low[0] = high[0] = 0.0
        x, free = opt.box_qp(hessian, slope, low, high)
        gradient = hessian @ x + slope
        assert np.all((x >= low) & (x <= high)) and not free[0]
        np.testing.assert_allclose(gradient[free], 0, atol=1e-7)
        inside = high > low
        assert np.all(gradient[(x == low) & inside & ~free] >= 0)
        assert np.all(gradient[(x == high) & inside & ~free] <= 0)


def test_box_qp_rejects_bad_problems():
    one = np.ones(2)
    with pytest.raises(ValueError, match="ordered"):
        opt.box_qp(np.eye(2), one, one, -one)
    with pytest.raises(np.linalg.LinAlgError):
        opt.box_qp(-np.eye(2), one, -one, one)


def test_scales_must_be_positive():
    for value in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="club_m"):
            opt.Scales(club_m=value)


def test_noise_is_repeatable_and_scaled():
    size = np.array([0.0, 2.0])
    noise = opt.smooth_noise(4, (120, 2), size)
    np.testing.assert_array_equal(noise, opt.smooth_noise(4, (120, 2), size))
    assert noise.shape == (120, 2) and not noise[:, 0].any() and noise[:, 1].any()


@pytest.fixture(scope="module")
def path(tmp_path_factory) -> Path:
    """A synthetic target: a slow sway away from the start posture."""
    pytest.importorskip("mujoco")
    loaded = InputBundle.load(SOURCE)
    rates = np.zeros_like(loaded.reference_v)
    clock = np.arange(STEPS + 1, dtype=np.float64) * loaded.dt_s
    sway = np.tile(loaded.q0, (STEPS + 1, 1))
    sway[:, 6:] += 20.0 * clock[:, None] ** 2
    changes = {"v0": rates[0], "reference_v": rates, "target_q": sway}
    out = tmp_path_factory.mktemp("bundle") / "sway.npz"
    replace(loaded, target_time_s=clock, **changes).save(out)
    return out


@pytest.fixture(scope="module")
def problem(path):
    return opt.Problem(InputBundle.load(path), STEPS, 1.0, opt.Scales())


def start_state(problem):
    return np.concatenate([problem.bundle.q0, problem.bundle.v0])


def test_search_dynamics_match_the_plant(problem):
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = problem.bundle.q0 + rng.normal(scale=0.02, size=problem.nv)
        v = rng.normal(size=problem.nv)
        effort = np.zeros(problem.nv)
        effort[problem.active] = rng.normal(size=problem.active.size)
        plant = problem.sim.acceleration(q, v, effort)
        fast = problem.fast.acceleration(q, v, effort)
        np.testing.assert_allclose(fast, plant, rtol=1e-8, atol=1e-6)


def test_linearisation_predicts_a_small_change(problem):
    x, torque = start_state(problem), np.zeros(problem.active.size)
    a, b, here, slope = problem.linearise(0, x, torque)
    after = problem.advance(x, torque)
    push = np.random.default_rng(2).normal(scale=1e-2, size=torque.size)
    change = problem.advance(x, torque + push) - after
    np.testing.assert_allclose(b @ push, change, atol=0.02 * np.abs(change).max())
    move = b @ push * 1e-2
    change = problem.advance(x + move, torque) - after
    np.testing.assert_allclose(a @ move, change, atol=0.02 * np.abs(change).max())
    gained = problem.residual(0, x + move) - here
    np.testing.assert_allclose(slope @ move, gained, atol=1e-5)


@pytest.mark.timeout(240)  # two fresh worker processes on a busy host
def test_command_lowers_the_cost_inside_the_limits(path, tmp_path):
    out = tmp_path / "out"
    options = "--iterations 1 --seeds 0 1 --workers 2 --intervene lumbar_flexion=0"
    assert opt.main([str(path), str(STEPS), str(out), *options.split()]) == 0
    report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    history = report["cost_histories"]["0"]
    assert history[-1] < history[0]
    assert history == sorted(history, reverse=True)
    assert report["control"] == "fixed torque schedule, no feedback"
    assert report["optimised"]["completed_steps"] == STEPS
    assert report["optimised"]["method"] == "open_loop_replay"
    assert report["intervention"]["method"] == "state_feedback_replay"
    with np.load(out / "optimised.npz") as data:
        torque, states = data["torque"], data["q"]
    problem = opt.Problem(InputBundle.load(path), STEPS, 1.0, opt.Scales())
    assert np.all((torque >= problem.lower) & (torque <= problem.upper))
    # The schedule alone reproduces the motion on the unmodified plant.
    run, _ = opt.replay(problem, torque)
    np.testing.assert_array_equal(run.q, states)
    with np.load(out / "intervention.npz") as data:
        column = list(data["joints"]).index("lumbar_flexion")
        assert not data["torque"][:, column].any() and torque[:, column].any()


def test_a_lost_swing_is_reported_and_never_scored(problem, monkeypatch):
    original = opt.Problem.advance
    calls: list[int] = []

    def interrupted(self, *args: Any, **kwargs: Any):
        calls.append(1)
        if len(calls) > 3:
            raise FloatingPointError("lost")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(opt.Problem, "advance", interrupted)
    run, states = opt.replay(problem, np.zeros((STEPS, problem.active.size)))
    assert run.failure and len(run.torque) == 3 and len(states) == 4
    assert opt.summarise(run, problem.bundle)["club_error_at_impact_m"] is None


def test_invalid_requests_are_refused(path, problem):
    steps: tuple[Any, ...] = (1, STEPS + 1, True, 2.0)
    for impact in steps:
        with pytest.raises(ValueError, match="impact"):
            opt.Problem(problem.bundle, impact, 1.0, opt.Scales())
    for strength in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="strength"):
            opt.Problem(problem.bundle, STEPS, strength, opt.Scales())
    key = (path, STEPS, 1.0, opt.Scales())
    short = np.zeros((3, problem.active.size))
    with ProcessPoolExecutor(1) as pool:
        for start, seeds, count, warm, text in (
            (STEPS, [0], 1, None, "start"),
            (0, [], 1, None, "seeds"),
            (0, [1, 1], 1, None, "seeds"),
            (0, [0], 0, None, "iterations"),
            (0, [0], 1, short, "schedule"),
        ):
            with pytest.raises(ValueError, match=text):
                opt.optimise(pool, key, start, seeds, count, warm)
