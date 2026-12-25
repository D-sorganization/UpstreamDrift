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


def _delivery(run: Any) -> dict[str, float]:
    """Return every outcome of a run, launch and flight included."""
    delivery = stages.delivery_at_impact(CASE, run, 0.0)
    head = delivery.parameters
    launch = stages.launch_outcomes(stages.launch_and_flight(CASE, delivery.state))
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
def test_start_without_a_converged_bend_is_refused(residual: float | None) -> None:
    with pytest.raises(PredictionValidationError, match="static bend was not found"):
        stages._require_settled_start(
            SimpleNamespace(static_bend_residual_rad=residual)
        )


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
        # Soft shafts from converged bends, refused by the former check.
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
    assert run.static_bend_residual_rad < 1e-9


@pytest.mark.parametrize(
    ("club", "flex", "links", "scale", "lead_in_s"),
    [
        # Just past the edge of convergence: the former check accepted these.
        (DRIVER, "Stiff", 4, 1.0, 0.120),
        (DRIVER, "Stiff", 4, 0.8, 0.156),
        (IRON_7, "Ladies", 2, 0.8, 0.205),
        (DRIVER, "Stiff", 1, 0.8, 0.206),
        (DRIVER, "Stiff", 1, 1.0, 0.175),
        # Far past it.
        (DRIVER, "Stiff", 2, 1.0, 0.12),
        (DRIVER, "Stiff", 2, 0.5, 0.20),
        (DRIVER, "Stiff", 2, 0.4, 0.25),
        (DRIVER, "Stiff", 2, 1.0, 0.06),
        (DRIVER, "Stiff", 2, 0.6, 0.15),
    ],
)
def test_hard_start_found_by_the_root_solve_is_accepted(
    club: Any, flex: str, links: int, scale: float, lead_in_s: float
) -> None:
    """Past the fixed-point edge the root solve returns a verified bend.

    The returned bend is exact, so the run is accepted and its disclosed
    residual is the recomputed load mismatch of that bend, not the last step
    of the abandoned iteration.
    """
    run, _ = _run(
        scale, club=club, flex=flex, lead_in_s=lead_in_s, chain_links=links, **FINE
    )
    assert run.static_bend_residual_rad is not None
    assert run.static_bend_residual_rad < 1e-9


@pytest.mark.parametrize("iterations", [1, 3])
def test_cut_short_iteration_is_rescued_by_the_root_solve(
    iterations: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cutting the fixed-point budget short does not refuse a verified bend."""
    _run()
    monkeypatch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", iterations)
    run, _ = _run()
    assert run.static_bend_residual_rad is not None
    assert run.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD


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
    """Both shafts keep the outcomes of the bend followed from the slow end."""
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
@pytest.mark.parametrize(("links", "not_found"), [(4, 0), (2, 0)])
def test_softer_ladies_study_refuses_only_starts_that_were_not_found(
    links: int, not_found: int
) -> None:
    """12 studies of 1000 draws from the declared prior at stiffness scale 0.8.

    Each draw runs with its own stiffness, damping, impact offset and lead-in, as
    the plant runs it. A bend is harder to find for a softer shaft and a shorter
    lead-in, so only the hardest draws are run; when one is refused, the next
    hardest take its place. The root solve verifies every bend, so no draw of
    the 12000 is refused for an unfound start.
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
    accepted: set[int] = set()
    refused: list[int] = []
    while pending := [i for i in _hardest(stiffness, lead_ins) if i not in accepted]:
        for index in pending:
            step = lead_ins[index] / round(lead_ins[index] / STUDY_STEP_S)
            changes = {"lead_in_s": lead_ins[index], "integration_dt_s": step}
            draw = {"damping": dampings[index], "impact_time_s": offsets[index]}
            try:
                _run(
                    stiffness[index],
                    flex="Ladies",
                    chain_links=links,
                    **draw,
                    **changes,
                )
                accepted.add(index)
            except PredictionValidationError as error:
                assert "static bend was not found" in str(error)
                refused.append(index)
                stiffness[index] = lead_ins[index] = math.inf
    assert len(accepted) > 3
    assert len(refused) == not_found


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
        ((0.20, 0.225, 0.25), [-0.032, -0.050, -0.050]),
        ((0.325, 0.35, 0.45), [-0.016, -0.020, -0.042]),
    ],
)
def test_documented_lead_in_sweep(
    lead_ins: tuple[float, ...], expected: list[float]
) -> None:
    """Chapter 72: one sign, 0.034 m/s of spread. The step is 0.25 ms; the
    production step of 0.1 ms gives the same numbers to 1e-5 m/s."""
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


def test_residual_limit_is_below_any_measurable_outcome_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start just above the limit is within 0.001 deg of the converged one.

    At 200 iterations this start's last fixed-point step was 1.1e-6 rad; the
    root solve still returns its verified bend, so the disclosed residual is
    recomputed and small. Angles move about 500 deg per radian of residual,
    so starts that the limit accepts differ from converged ones by less than
    that. A record claiming a residual above the limit is still refused.
    """
    deliveries = []
    with monkeypatch.context() as patch:
        patch.setattr(stages, "_require_settled_start", lambda run: None)
        for iterations in (200, 4000):
            patch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", iterations)
            run, _, case = _ladies_run(0.56, 0.25, 4)
            delivery = stages.delivery_at_impact(case, run, 0.0)
            deliveries.append((run, delivery.parameters))
    (cut, near), (full, settled) = deliveries
    forged = dataclasses.replace(cut, static_bend_residual_rad=1.1e-6)
    with pytest.raises(PredictionValidationError, match="residual"):
        stages._require_settled_start(forged)
    stages._require_settled_start(full)
    assert near.clubhead_speed_mps == pytest.approx(
        settled.clubhead_speed_mps, abs=1e-4
    )
    for angle in ("attack_angle_deg", "club_path_deg", "face_angle_deg"):
        assert getattr(near, angle) == pytest.approx(getattr(settled, angle), abs=1e-3)
