"""Start state of the grip-driven shaft as the outcome chain judges it (#17197).

The simulation starts the shaft at its static bend and at that bend's rate. The
grip track is the synthetic reference arc, not a measured swing.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy import optimize

from src.shared.python.club_fitting import flex_sweep, shaft_flex_comparison_gate
from src.shared.python.club_fitting import grip_driven_shaft as simulation
from src.shared.python.club_fitting.grip_motion import load_settings
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7
from src.shared.python.prediction_validation import outcome_chain_stages as stages
from src.shared.python.prediction_validation.errors import PredictionValidationError
from src.shared.python.prediction_validation.outcome_chain import (
    FlightModelChoice,
    GripDrivenCase,
    GripDrivenShaftPlant,
    _with_lead_in,
    declared_prior,
    reference_grip_track,
    reference_head_geometry,
)

pytestmark = pytest.mark.unit

FAST = dataclasses.replace(
    load_settings(),
    lead_in_s=0.25,
    post_impact_s=0.005,
    integration_dt_s=5e-4,
    record_every=1,
    chain_links=2,
)
CASE = GripDrivenCase(
    track=reference_grip_track(),
    club=DRIVER,
    head=reference_head_geometry(math.radians(14.0)),
    impact_time_s=0.0,
    flight_model=FlightModelChoice.WATERLOO_PENNER,
    settings=FAST,
)


#: A step that four links of every shaft in this file allow.
FINE = {"integration_dt_s": 2.5e-4, "record_every": 2}


def _run(
    scale: float = 1.0,
    *,
    club: Any = DRIVER,
    flex: str = "Stiff",
    damping: float = 1.0,
    impact_time_s: float = 0.0,
    **changes: Any,
) -> tuple[Any, Any]:
    """Return the checked run and its chain with ``changes`` to the settings."""
    pytest.importorskip("mujoco")
    settings = dataclasses.replace(FAST, **changes)
    case = dataclasses.replace(
        CASE,
        club=club,
        flex=flex,
        settings=dataclasses.replace(
            settings, lead_in_s=0.25, integration_dt_s=2.5e-4, record_every=2
        ),
    )
    shaft = stages.ShaftSettings(scale, damping, club.shaft_mass_kg)
    chain = stages.build_chain(case, shaft)
    return stages.run_shaft(case, chain, impact_time_s, settings), chain


def _exact_bend(self: Any, t: float) -> tuple[np.ndarray, float]:
    """Static bend from a root finder, followed from the slow end of the track."""

    def imbalance(bend: np.ndarray, at: float) -> np.ndarray:
        acceleration = self.accel(at, bend, np.zeros(self.nc))
        return self.M[6:, 6:] @ acceleration / self.stiff

    bend = np.zeros(self.nc)
    for at in np.linspace(max(-0.45, self.motion.t_range[0]), t, 12):
        solution = optimize.root(imbalance, bend, args=(at,), tol=1e-13)
        bend = solution.x
    assert np.abs(solution.fun).max() < 1e-9
    self.start_bend_residual_rad = 0.0
    return bend, 0.0


def _delivery(
    run: Any, club: Any = DRIVER, impact_time_s: float = 0.0
) -> dict[str, float]:
    """Return every outcome of a run, launch and flight included."""
    case = dataclasses.replace(CASE, club=club)
    delivery = stages.delivery_at_impact(case, run, impact_time_s)
    head = delivery.parameters
    launch = stages.launch_outcomes(stages.launch_and_flight(case, delivery.state))
    return {
        "club_speed": head.clubhead_speed_mps,
        "attack_angle": head.attack_angle_deg,
        "club_path": head.club_path_deg,
        "face_angle": head.face_angle_deg,
        "dynamic_loft": head.dynamic_loft_deg,
        **launch,
    }


# --- the start check --------------------------------------------------------


@pytest.mark.parametrize("residual", [None, math.nan, math.inf, 1.01e-6, 0.07])
def test_start_without_a_verified_bend_is_refused(residual: float | None) -> None:
    """The simulation raises first; this guards against other or older records."""
    with pytest.raises(PredictionValidationError, match="load residual is"):
        stages._require_settled_start(
            SimpleNamespace(static_bend_residual_rad=residual)
        )


@pytest.mark.parametrize("offset_s", [-1e-3, 0.0, 1e-3])
def test_start_without_any_equilibrium_is_refused(
    offset_s: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bend that never balances, of the three the start needs, is enough."""
    accel = simulation._ChainSim.accel

    def never_in_balance_at_one_time(
        self: Any, t: float, qc: np.ndarray, vc: np.ndarray
    ) -> np.ndarray:
        result = accel(self, t, qc, vc)
        return np.ones_like(qc) if abs(t + 0.25 - offset_s) < 1e-9 else result

    monkeypatch.setattr(simulation._ChainSim, "accel", never_in_balance_at_one_time)
    refusal = "stage grip_driven_shaft refused: static bend did not converge"
    with pytest.raises(PredictionValidationError, match=refusal) as refused:
        _run()
    assert "try a longer lead-in or a stiffer shaft" in str(refused.value)


@pytest.mark.parametrize("number", [None, math.nan, 2.51, 4.0])
def test_step_too_long_for_the_shaft_is_refused(number: float | None) -> None:
    with pytest.raises(PredictionValidationError, match="step is too long"):
        stages._require_stable_step(SimpleNamespace(step_stability_number=number))


def test_values_at_the_limits_pass() -> None:
    stages._require_settled_start(SimpleNamespace(static_bend_residual_rad=1e-6))
    stages._require_stable_step(SimpleNamespace(step_stability_number=2.5))


@pytest.mark.parametrize(
    ("club", "flex", "links", "scale", "lead_in_s"),
    [
        (DRIVER, "Stiff", 2, 1.0, 0.25),
        (DRIVER, "Stiff", 4, 1.0, 0.15),
        (DRIVER, "Stiff", 4, 0.8, 0.25),
        (DRIVER, "Stiff", 2, 1.3, 0.10),
        # Soft shafts that the former check by acceleration refused.
        (DRIVER, "Ladies", 4, 0.568, 0.259),
        (DRIVER, "Stiff", 2, 0.4, 0.30),
        (IRON_7, "Ladies", 2, 0.5, 0.27),
    ],
)
def test_converged_start_is_accepted(
    club: Any, flex: str, links: int, scale: float, lead_in_s: float
) -> None:
    run, _ = _run(
        scale, club=club, flex=flex, lead_in_s=lead_in_s, chain_links=links, **FINE
    )
    assert run.static_bend_residual_rad < 1e-12


@pytest.mark.parametrize(
    ("club", "flex", "links", "scale", "lead_in_s", "damping", "impact_time_s"),
    [
        # The fixed point stops just short of the bend.
        (DRIVER, "Stiff", 4, 1.0, 0.120, 1.0, 0.0),
        (DRIVER, "Stiff", 4, 0.8, 0.156, 1.0, 0.0),
        (IRON_7, "Ladies", 2, 0.8, 0.205, 1.0, 0.0),
        (DRIVER, "Stiff", 1, 0.8, 0.206, 1.0, 0.0),
        (DRIVER, "Stiff", 1, 1.0, 0.175, 1.0, 0.0),
        # The one draw of the softer study that was refused before #17343.
        (DRIVER, "Ladies", 2, 0.566, 0.252, 0.9606, 0.0015),
        # The fixed point oscillates far from the bend.
        (DRIVER, "Stiff", 2, 1.0, 0.12, 1.0, 0.0),
        (DRIVER, "Stiff", 2, 0.5, 0.20, 1.0, 0.0),
        (DRIVER, "Stiff", 2, 0.4, 0.25, 1.0, 0.0),
        (DRIVER, "Stiff", 2, 1.0, 0.06, 1.0, 0.0),
        (DRIVER, "Stiff", 2, 0.6, 0.15, 1.0, 0.0),
        # The fixed point converges to a joint that is folded over (4.6 rad).
        (DRIVER, "Ladies", 1, 0.3, 0.12, 1.0, 0.0),
        (DRIVER, "Stiff", 1, 0.3, 0.06, 1.0, 0.0),
        (IRON_7, "Ladies", 1, 0.4, 0.06, 1.0, 0.0),
    ],
)
def test_start_equals_the_exact_bend_where_the_fixed_point_fails(
    club: Any,
    flex: str,
    links: int,
    scale: float,
    lead_in_s: float,
    damping: float,
    impact_time_s: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """These starts were refused while the fixed point was the only solver.

    Since #17343 another solver takes over, so refusing them would refuse good
    starts. The comparison bend is followed from the slow end of the track.
    """
    changes = {"lead_in_s": lead_in_s, "chain_links": links, **FINE}
    changes |= {"club": club, "flex": flex, "damping": damping}
    changes |= {"impact_time_s": impact_time_s}
    run, _ = _run(scale, **changes)
    assert run.static_bend_residual_rad < 1e-12
    outcomes = _delivery(run, club, impact_time_s)
    monkeypatch.setattr(simulation._ChainSim, "quasi_static_with_residual", _exact_bend)
    exact = _delivery(_run(scale, **changes)[0], club, impact_time_s)
    assert outcomes == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("iterations", [1, 3])
def test_start_does_not_depend_on_the_iteration_budget(
    iterations: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A budget too small for the fixed point used to refuse the start."""
    outcomes = _delivery(_run()[0])
    monkeypatch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", iterations)
    run, _ = _run()
    assert run.static_bend_residual_rad < 1e-12
    assert _delivery(run) == pytest.approx(outcomes, rel=1e-8)


@pytest.mark.parametrize(
    ("flex", "links", "scale", "lead_in_s"),
    [("Ladies", 4, 0.568, 0.259), ("Stiff", 2, 0.4, 0.30)],
)
def test_converged_start_of_a_very_soft_shaft_equals_the_exact_bend(
    flex: str,
    links: int,
    scale: float,
    lead_in_s: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Soft shafts for which the fixed point still converges."""
    changes = {"flex": flex, "lead_in_s": lead_in_s, "chain_links": links, **FINE}
    outcomes = _delivery(_run(scale, **changes)[0])
    monkeypatch.setattr(simulation._ChainSim, "quasi_static_with_residual", _exact_bend)
    exact = _delivery(_run(scale, **changes)[0])
    assert outcomes == pytest.approx(exact, rel=1e-8)


#: Step of the study runs. The prior's draws of damping raise the stability number
#: to 1.9 times its nominal value, which 0.5 ms with 4 links does not allow.
STUDY_STEP_S = 2.5e-4


def _hardest(stiffness: np.ndarray, lead_ins: np.ndarray) -> list[int]:
    """Return the draws for which no other is both softer and shorter in lead-in."""
    hardest, shortest = [], math.inf
    for index in np.argsort(stiffness):
        if lead_ins[index] < shortest:
            shortest = lead_ins[index]
            hardest.append(int(index))
    return hardest


@pytest.mark.slow
@pytest.mark.parametrize("half", [0, 1])
@pytest.mark.parametrize("links", [4, 2])
def test_softer_ladies_study_refuses_no_start(links: int, half: int) -> None:
    """12 studies of 1000 draws from the declared prior at stiffness scale 0.8.

    Each draw runs with its own stiffness, damping, impact offset and lead-in, as
    the plant runs it. In every scan so far a bend was harder to find for a softer
    shaft and a shorter lead-in. On that assumption only the draws for which no
    other is both softer and shorter are run, in two halves for the time limit.
    With 2 links one of them was refused before #17343, when the fixed point was
    the only solver.
    """
    prior = declared_prior()
    draws = np.vstack(
        [prior.sample(np.random.default_rng(seed), 1000) for seed in range(12)]
    )
    settings = dataclasses.replace(load_settings(), chain_links=links)
    stiffness = 0.8 * draws[:, prior.names.index("stiffness_calibration_factor")]
    dampings = draws[:, prior.names.index("damping_scale")]
    offsets = draws[:, prior.names.index("impact_time_offset_s")]
    scores = draws[:, prior.names.index("lead_in_score")]
    lead_ins = np.array([_with_lead_in(settings, x).lead_in_s for x in scores])
    hardest = _hardest(stiffness, lead_ins)
    assert len(hardest) > 3
    for index in hardest[half::2]:
        run, _ = _run(
            stiffness[index],
            flex="Ladies",
            chain_links=links,
            damping=dampings[index],
            impact_time_s=offsets[index],
            lead_in_s=lead_ins[index],
            integration_dt_s=lead_ins[index] / round(lead_ins[index] / STUDY_STEP_S),
        )
        assert run.static_bend_residual_rad < 1e-12


# --- the integration step ---------------------------------------------------


def test_step_that_corrupts_the_outcomes_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 0.556 ms the run finishes, but the ball carries 40 m less."""
    changes = {"lead_in_s": 0.35, "chain_links": 4}
    with pytest.raises(PredictionValidationError, match="step is too long"):
        _run(integration_dt_s=0.35 / 630, **changes)
    monkeypatch.setattr(stages, "_require_stable_step", lambda run: None)
    wrong = _delivery(_run(integration_dt_s=0.35 / 630, **changes)[0])
    good = _delivery(_run(integration_dt_s=0.35 / 1400, **changes)[0])
    assert good["carry_distance"] - wrong["carry_distance"] > 30.0


def test_default_step_suits_four_links_and_not_six() -> None:
    default = load_settings()
    short = {"lead_in_s": 0.25, "integration_dt_s": default.integration_dt_s}
    run, _ = _run(chain_links=default.chain_links, **short)
    assert run.step_stability_number < 1.0
    with pytest.raises(PredictionValidationError):
        _run(chain_links=6, **short)


# --- the disclosure ---------------------------------------------------------


def test_plant_carries_the_start_state_disclosure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The receipt's stage notes and the gate's envelope both hold the text."""
    key = "start_state_lead_in_sensitivity"
    text = flex_sweep.DISCLOSURES[key]
    shaft_stage = GripDrivenShaftPlant(CASE).stage_provenance()[1]
    assert text in shaft_stage.notes
    seen: list[Any] = []
    verify = shaft_flex_comparison_gate.verify_flex_sweep_disclosure_envelope
    monkeypatch.setattr(
        shaft_flex_comparison_gate,
        "verify_flex_sweep_disclosure_envelope",
        lambda envelope: seen.append(envelope) or verify(envelope),
    )
    _run()
    assert seen[0].disclosure_texts["start_rate_from_static_bend"] == text
    monkeypatch.setitem(flex_sweep.DISCLOSURES, key, " ")
    with pytest.raises(PredictionValidationError, match="start_rate_from_static_bend"):
        _run()


# --- documented numbers -----------------------------------------------------


SWEEP = {"integration_dt_s": 2.5e-4, "record_every": 10}


def _speed_change(lead_in_s: float) -> float:
    """Return the club-speed change from stiffness scale 1.0 to 0.8, m/s."""
    speeds = []
    for scale in (1.0, 0.8):
        run, _ = _run(scale, lead_in_s=lead_in_s, chain_links=4, **SWEEP)
        delivery = stages.delivery_at_impact(CASE, run, 0.0)
        speeds.append(delivery.parameters.clubhead_speed_mps)
    return speeds[1] - speeds[0]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("lead_ins", "expected"),
    [
        ((0.20, 0.235, 0.25), [-0.0324, -0.0529, -0.0502]),
        ((0.325, 0.35, 0.45), [-0.0161, -0.0197, -0.0425]),
    ],
)
def test_documented_lead_in_sweep(
    lead_ins: tuple[float, ...], expected: list[float]
) -> None:
    """Chapter 72: one sign, 0.037 m/s of spread. The step is 0.25 ms; the
    production step of 0.1 ms gives the same numbers to 1e-5 m/s.

    The largest change is at 0.235 s and the smallest at 0.325 s, on a 12.5 ms
    grid from 0.20 s to 0.45 s refined to 2.5 ms around both. An earlier sweep
    had 0.225 s in place of 0.235 s and gave 0.034 m/s.

    Measured again after #17353 changed how outlier frames of the grip motion
    are repaired: each value moved by 0.0001 to 0.0002 m/s, and the sign did not
    change.
    """
    changes = [_speed_change(lead_in) for lead_in in lead_ins]
    assert changes == pytest.approx(expected, abs=5e-4)


@pytest.mark.slow
def test_documented_lead_in_sweep_of_a_start_at_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chapter 72: before the fix the change took both signs."""
    monkeypatch.setattr(
        simulation._ChainSim, "static_bend_rate", lambda self, t: np.zeros(self.nc)
    )
    changes = [_speed_change(lead_in) for lead_in in (0.20, 0.25, 0.275)]
    assert changes == pytest.approx([-0.127, 0.008, 0.041], abs=5e-4)


# --- the soft-shaft study, fast cases ---------------------------------------


def _ladies_run(
    scale: float, lead_in_s: float, links: int
) -> tuple[Any, Any, GripDrivenCase]:
    """Return a checked run of a Ladies-flex driver, its chain and its case."""
    pytest.importorskip("mujoco")
    settings = dataclasses.replace(FAST, lead_in_s=lead_in_s, chain_links=links)
    case = dataclasses.replace(
        CASE, flex="Ladies", settings=dataclasses.replace(settings, lead_in_s=0.25)
    )
    shaft = stages.ShaftSettings(scale, 1.0, DRIVER.shaft_mass_kg)
    chain = stages.build_chain(case, shaft)
    return stages.run_shaft(case, chain, 0.0, settings), chain, case


@pytest.mark.parametrize("links", [2, 4])
@pytest.mark.parametrize("lead_in_s", [0.25, 0.35, 0.45])
def test_twenty_percent_softer_ladies_study_shaft_is_accepted(
    lead_in_s: float, links: int
) -> None:
    """The study shaft over the sampled lead-in range of the default 0.35 s."""
    run, _, _ = _ladies_run(0.8, lead_in_s, links)
    assert run.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD


@pytest.mark.parametrize(("scale", "lead_in_s"), [(0.56, 0.28), (0.6, 0.25)])
def test_converged_soft_draw_of_the_study_shaft_is_accepted(
    scale: float, lead_in_s: float
) -> None:
    """Draws of the softer study shaft that the retired 0.1 rad reading stopped."""
    run, _, _ = _ladies_run(scale, lead_in_s, 2)
    assert run.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD


def _bend_of_the_fixed_point_alone(self: Any, t: float) -> tuple[np.ndarray, float]:
    """Return the bend after 200 fixed-point steps, balanced or not, and its load.

    This is how the simulation searched before #17343.
    """

    def load(bend: np.ndarray) -> np.ndarray:
        acceleration = self.accel(t, bend, np.zeros(self.nc))
        return self.M[6:, 6:] @ acceleration / self.stiff

    bend = np.zeros(self.nc)
    for _ in range(200):
        bend = bend + load(bend)
    residual = float(np.abs(load(bend)).max())
    self.start_bend_residual_rad = max(self.start_bend_residual_rad or 0.0, residual)
    return bend, residual


def test_residual_limit_is_below_any_measurable_outcome_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start just above the limit is within 0.001 deg of the exact one.

    The simulation accepts no such bend since #17343, so the test supplies it:
    200 fixed-point steps leave a load just above the limit, which is refused.
    """
    full, _, case = _ladies_run(0.56, 0.25, 4)
    with monkeypatch.context() as patch:
        patch.setattr(stages, "_require_settled_start", lambda run: None)
        patch.setattr(
            simulation._ChainSim,
            "quasi_static_with_residual",
            _bend_of_the_fixed_point_alone,
        )
        cut, _, _ = _ladies_run(0.56, 0.25, 4)
    assert cut.static_bend_residual_rad < 1.2e-6
    with pytest.raises(PredictionValidationError, match="residual"):
        stages._require_settled_start(cut)
    stages._require_settled_start(full)
    near, settled = (
        stages.delivery_at_impact(case, run, 0.0).parameters for run in (cut, full)
    )
    assert near.clubhead_speed_mps == pytest.approx(
        settled.clubhead_speed_mps, abs=1e-4
    )
    for angle in ("attack_angle_deg", "club_path_deg", "face_angle_deg"):
        assert getattr(near, angle) == pytest.approx(getattr(settled, angle), abs=1e-3)
