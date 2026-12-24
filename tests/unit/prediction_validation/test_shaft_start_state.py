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

from src.shared.python.club_fitting import flex_sweep, shaft_flex_comparison_gate
from src.shared.python.club_fitting import grip_driven_shaft as simulation
from src.shared.python.club_fitting.grip_motion import load_settings
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.prediction_validation import outcome_chain_stages as stages
from src.shared.python.prediction_validation.errors import PredictionValidationError
from src.shared.python.prediction_validation.outcome_chain import (
    FlightModelChoice,
    GripDrivenCase,
    GripDrivenShaftPlant,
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


def _run(scale: float = 1.0, **changes: Any) -> tuple[Any, Any]:
    """Return the checked run and its chain with ``changes`` to the settings."""
    pytest.importorskip("mujoco")
    settings = dataclasses.replace(FAST, **changes)
    case = dataclasses.replace(
        CASE, settings=dataclasses.replace(settings, lead_in_s=0.25)
    )
    shaft = stages.ShaftSettings(scale, 1.0, DRIVER.shaft_mass_kg)
    chain = stages.build_chain(case, shaft)
    return stages.run_shaft(case, chain, 0.0, settings), chain


def _synthetic(
    chain_q: np.ndarray, step: float = 1e-3, residual: Any = None
) -> tuple[Any, Any]:
    """Return a run and a chain whose clamped angular frequency is 10 rad/s."""
    run = SimpleNamespace(
        times_s=step * np.arange(len(chain_q)),
        chain_q=chain_q,
        static_bend_residual_rad=residual,
    )
    record = {"flex_cpm": 10.0 * 60.0 / (2.0 * math.pi)}
    return run, SimpleNamespace(record=record, stiffness_scale=2.0)


def _path(velocity: float, acceleration: float, step: float = 1e-3) -> np.ndarray:
    times = step * np.arange(4)[:, None]
    return 0.1 + velocity * times + 0.5 * acceleration * times**2


# --- the start check --------------------------------------------------------


def test_start_error_is_the_acceleration_over_the_squared_frequency() -> None:
    """10 rad/s^2 over (10 rad/s)^2 times the stiffness scale 2 is 0.05 rad."""
    for velocity in (0.0, 3.0, -3.0):
        run, chain = _synthetic(_path(velocity, 10.0))
        assert stages._start_error_rad(run, chain) == pytest.approx(0.05)
        stages._require_settled_start(run, chain)


@pytest.mark.parametrize("acceleration", [21.0, -21.0, math.nan])
def test_start_error_above_the_limit_is_refused(acceleration: float) -> None:
    """The limit of 0.1 rad is 20 rad/s^2 here."""
    with pytest.raises(PredictionValidationError, match="not settled"):
        stages._require_settled_start(*_synthetic(_path(0.0, acceleration)))


def test_start_that_cannot_be_judged_is_refused() -> None:
    with pytest.raises(PredictionValidationError, match="fewer than 3 records"):
        stages._require_settled_start(*_synthetic(_path(0.0, 0.0)[:2]))
    for step in (0.025, 0.0, math.nan):
        with pytest.raises(PredictionValidationError, match="cannot resolve"):
            stages._require_settled_start(*_synthetic(_path(0.0, 0.0), step=step))


@pytest.mark.parametrize(
    ("scale", "lead_in_s", "links"),
    [(1.0, 0.25, 2), (1.0, 0.15, 4), (0.8, 0.25, 4), (1.3, 0.10, 2)],
)
def test_settled_start_passes_with_margin(
    scale: float, lead_in_s: float, links: int
) -> None:
    """A check that takes the first step for an acceleration refuses all of these."""
    run, chain = _run(scale, lead_in_s=lead_in_s, chain_links=links)
    frequency = 2.0 * math.pi * chain.record["flex_cpm"] / 60.0
    first_step = np.abs(run.chain_q[1] - run.chain_q[0]).max()
    from_rest = 2.0 * first_step / (run.times_s[1] - run.times_s[0]) ** 2
    assert from_rest / (frequency**2 * scale) > 0.1
    assert stages._start_error_rad(run, chain) < 0.05


@pytest.mark.parametrize("iterations", [1, 3])
def test_only_convergence_separates_a_refused_start(
    iterations: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The accepted case is refused once its fixed-point iteration is cut short."""
    _run()
    monkeypatch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", iterations)
    with pytest.raises(PredictionValidationError, match="not settled"):
        _run()


@pytest.mark.parametrize(
    ("scale", "lead_in_s"), [(1.0, 0.06), (0.6, 0.15), (0.4, 0.25)]
)
def test_unsettled_start_is_far_above_the_limit(
    scale: float, lead_in_s: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stages, "_require_settled_start", lambda run, chain: None)
    run, chain = _run(scale, lead_in_s=lead_in_s)
    assert stages._start_error_rad(run, chain) > 4.0


def test_converged_soft_start_is_accepted_by_its_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A converged soft shaft passes although the acceleration estimator refuses it.

    The estimator reads about 0.107 rad here (above the old 0.1 rad limit) and
    more iterations do not change it, because the settled bend itself moves
    fast. The simulation reports the fixed-point residual, which is at the
    converged level, and the start is judged by that residual.
    """
    run, chain = _run(0.4, lead_in_s=0.3)
    assert stages._start_error_rad(run, chain) == pytest.approx(0.107, abs=5e-3)
    assert run.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD
    monkeypatch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", 2000)
    again, _ = _run(0.4, lead_in_s=0.3)
    assert again.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD


def test_residual_judges_the_start_when_reported() -> None:
    """A tiny residual accepts a start the estimator refuses, and vice versa."""
    stages._require_settled_start(*_synthetic(_path(0.0, 21.0), residual=0.0))
    with pytest.raises(PredictionValidationError, match="residual"):
        stages._require_settled_start(*_synthetic(_path(0.0, 0.0), residual=0.01))


@pytest.mark.parametrize("residual", [True, math.nan, math.inf, -1e-9, "1e-9", 1 + 1j])
def test_invalid_residual_is_refused(residual: Any) -> None:
    """Bool, non-finite, negative, complex and wrong-typed residuals never pass."""
    with pytest.raises(PredictionValidationError, match="residual"):
        stages._require_settled_start(*_synthetic(_path(0.0, 0.0), residual=residual))


# --- the soft-shaft study ---------------------------------------------------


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
def test_converged_soft_draw_the_estimator_refuses_is_accepted(
    scale: float, lead_in_s: float
) -> None:
    """Draws of the softer study shaft that a 0.1 rad estimator limit stopped."""
    run, chain, _ = _ladies_run(scale, lead_in_s, 2)
    assert stages._start_error_rad(run, chain) > stages._MAX_START_ERROR_RAD
    assert run.static_bend_residual_rad <= stages._MAX_START_BEND_RESIDUAL_RAD


def test_residual_limit_is_below_any_measurable_outcome_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start just above the limit is within 0.001 deg of the converged one.

    At 200 iterations this start stops at a residual of 1.1e-6 rad and is
    refused. Angles move about 500 deg per radian of residual, so starts that
    the limit accepts differ from converged ones by less than that.
    """
    deliveries = []
    with monkeypatch.context() as patch:
        patch.setattr(stages, "_require_settled_start", lambda run, chain: None)
        for iterations in (200, 4000):
            patch.setattr(simulation, "_QUASI_STATIC_ITERATIONS", iterations)
            run, chain, case = _ladies_run(0.56, 0.25, 4)
            delivery = stages.delivery_at_impact(case, run, 0.0)
            deliveries.append((run, chain, delivery.parameters))
    (cut, chain, near), (full, _, settled) = deliveries
    with pytest.raises(PredictionValidationError, match="residual"):
        stages._require_settled_start(cut, chain)
    stages._require_settled_start(full, chain)
    assert near.clubhead_speed_mps == pytest.approx(
        settled.clubhead_speed_mps, abs=1e-4
    )
    for angle in ("attack_angle_deg", "club_path_deg", "face_angle_deg"):
        assert getattr(near, angle) == pytest.approx(getattr(settled, angle), abs=1e-3)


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


def _speed_change(lead_in_s: float) -> float:
    """Return the club-speed change from stiffness scale 1.0 to 0.8, m/s."""
    speeds = []
    for scale in (1.0, 0.8):
        run, _ = _run(scale, lead_in_s=lead_in_s, chain_links=4, record_every=5)
        delivery = stages.delivery_at_impact(CASE, run, 0.0)
        speeds.append(delivery.parameters.clubhead_speed_mps)
    return speeds[1] - speeds[0]


@pytest.mark.slow
def test_documented_lead_in_sweep() -> None:
    """Chapter 72: one sign, 0.034 m/s of spread. The step is 0.5 ms; the
    production step of 0.1 ms gives the same numbers to 1e-5 m/s."""
    lead_ins = (0.20, 0.225, 0.25, 0.325, 0.35, 0.45)
    changes = [_speed_change(lead_in) for lead_in in lead_ins]
    expected = [-0.032, -0.050, -0.050, -0.016, -0.020, -0.042]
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
