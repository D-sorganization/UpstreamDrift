"""Grip-driven shaft outcome chain as a prediction plant (MPL-5, #17180).

The grip track is the synthetic reference arc, not a measured swing. Settings
are coarser than production (two links, longer step) to keep each run near 1 s.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.club_fitting.grip_driven_shaft import _ChainSim
from src.shared.python.club_fitting.grip_motion import load_settings
from src.shared.python.motion_matching.club_models import DRIVER, IRON_7
from src.shared.python.prediction_validation import outcome_chain
from src.shared.python.prediction_validation import outcome_chain_stages as stages
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.outcome_chain import (
    ASSUMED_STIFFNESS_CALIBRATION_SD,
    LEAD_IN_HALF_RANGE_S,
    FlightModelChoice,
    GripDrivenCase,
    GripDrivenShaftPlant,
    _with_lead_in,
    declared_prior,
    reference_grip_track,
    reference_head_geometry,
)
from src.shared.python.prediction_validation.plant import (
    PredictionPlant,
    checked_nuisance_parameters,
    plant_identity,
)
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_intervention,
)
from src.shared.python.prediction_validation.prerequisites import (
    Prerequisite,
    blockers_for,
)
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES

pytestmark = pytest.mark.unit

FAST = dataclasses.replace(
    load_settings(),
    lead_in_s=0.25,
    post_impact_s=0.005,
    integration_dt_s=5e-4,
    record_every=1,
    chain_links=2,
)
LOFT_RAD = math.radians(14.0)
SUBJECT = {
    "stiffness_calibration_factor": 1.0,
    "damping_scale": 1.0,
    "impact_time_offset_s": 0.0,
    "lead_in_score": 0.0,
}
CONDITION = {"shaft_stiffness_scale": 1.0, "shaft_mass_kg": DRIVER.shaft_mass_kg}
# Bound by module object, not dotted string: string-form monkeypatch
# resolution walks package attributes, which a busy worker process may
# not carry for this submodule (CI shard failure, PR #17201 attempt 2).
rust_kernel = importlib.import_module("src.shared.python.physics.rust_kernel")


def make_case(**changes: Any) -> GripDrivenCase:
    """Return the fast driver case with ``changes`` applied."""
    fields: dict[str, Any] = {
        "track": reference_grip_track(),
        "club": DRIVER,
        "head": reference_head_geometry(LOFT_RAD),
        "impact_time_s": 0.0,
        "flight_model": FlightModelChoice.WATERLOO_PENNER,
        "settings": FAST,
    }
    return GripDrivenCase(**(fields | changes))


@functools.cache
def baseline() -> Mapping[str, float]:
    """Return the outcomes of the unchanged club, computed once."""
    pytest.importorskip("mujoco")
    return GripDrivenShaftPlant(make_case()).simulate(SUBJECT, CONDITION)


# --- refusals ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "changes"),
    [
        ("subject", {"grip_strength": 1.0}),
        ("subject", {"damping_scale": math.nan}),
        ("subject", {"impact_time_offset_s": math.inf}),
        ("subject", {"lead_in_score": math.nan}),
        ("subject", {"stiffness_calibration_factor": 0.0}),
        ("subject", {"damping_scale": -1.0}),
        ("condition", {"head_mass_kg": 0.2}),
        ("condition", {"shaft_mass_kg": math.nan}),
        ("condition", {"shaft_stiffness_scale": -1.0}),
    ],
)
def test_bad_parameters_are_refused(role: str, changes: dict[str, float]) -> None:
    inputs = {"subject": dict(SUBJECT), "condition": dict(CONDITION)}
    inputs[role] |= changes
    with pytest.raises(ContractError):
        GripDrivenShaftPlant(make_case()).simulate(**inputs)


@pytest.mark.parametrize("role", ["subject", "condition"])
def test_missing_parameter_is_refused(role: str) -> None:
    inputs = {"subject": dict(SUBJECT), "condition": dict(CONDITION)}
    inputs[role].popitem()
    with pytest.raises(ContractError, match="exactly"):
        GripDrivenShaftPlant(make_case()).simulate(**inputs)


@pytest.mark.parametrize(
    "changes",
    [
        {"track": None},
        {"impact_time_s": math.nan},
        {"flight_model": "best_available"},
        {"flight_model": None},
        {"flex": ""},
        {"target_direction": (0.8, 0.0, 0.6)},
        {"target_direction": (2.0, 0.0, 0.0)},
        {"club": dataclasses.replace(DRIVER, name="putter")},
        {"club": dataclasses.replace(DRIVER, head_mass_kg=0.25)},
        {"settings": dataclasses.replace(FAST, lead_in_s=0.25025)},
        {"settings": dataclasses.replace(FAST, lead_in_s=LEAD_IN_HALF_RANGE_S)},
        {"settings": dataclasses.replace(FAST, lead_in_s=0.45)},  # track too short
    ],
)
def test_bad_case_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        make_case(**changes)


def test_unavailable_flight_model_is_refused_not_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rust_kernel, "is_rust_available", lambda: False)
    case = make_case(flight_model=FlightModelChoice.RUST_BALL_FLIGHT)
    with pytest.raises(PredictionValidationError, match="rust_ball_flight"):
        GripDrivenShaftPlant(case)


def test_shaft_too_heavy_for_the_generic_tube_is_refused() -> None:
    pytest.importorskip("mujoco")
    with (
        np.errstate(invalid="ignore"),
        pytest.raises(PredictionValidationError, match="shaft_chain"),
    ):
        GripDrivenShaftPlant(make_case()).simulate(
            SUBJECT, CONDITION | {"shaft_mass_kg": 0.2}
        )


def test_unsettled_starting_bend_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A straight shaft at a lead-in of 0.06 s, where the grip turns at 24 rad/s.

    The simulation finds the bend of this start since #17343, so the straight shaft
    is supplied here, with the load that is left on it.
    """
    pytest.importorskip("mujoco")
    case = make_case()
    shaft = stages.ShaftSettings(1.0, 1.0, DRIVER.shaft_mass_kg)
    chain = stages.build_chain(case, shaft)
    settings = dataclasses.replace(FAST, lead_in_s=0.06)
    run = stages.run_shaft(case, chain, 0.0, settings)
    assert run.static_bend_residual_rad is not None
    assert run.static_bend_residual_rad < 1e-12

    def straight(self: Any, t: float) -> tuple[np.ndarray, float]:
        bend = np.zeros(self.nc)
        load = self.M[6:, 6:] @ self.accel(t, bend, np.zeros(self.nc)) / self.stiff
        self.start_bend_residual_rad = float(np.abs(load).max())
        return bend, self.start_bend_residual_rad

    monkeypatch.setattr(_ChainSim, "quasi_static_with_residual", straight)
    with pytest.raises(PredictionValidationError, match="not settled"):
        stages.run_shaft(case, chain, 0.0, settings)


def _settle_gate(residual: float | None) -> None:
    """Judge a run whose chain moves and accelerates from its first record on."""
    times = np.arange(4) * 5e-4
    run: Any = SimpleNamespace(
        times_s=times,
        chain_q=(2.0 * times + 100.0 * times**2)[:, None] * np.ones(4),
        static_bend_residual_rad=residual,
    )
    stages._require_settled_start(run)


def test_settle_gate_accepts_a_moving_bend_at_its_rate() -> None:
    """Since #17199 the chain starts at the static bend's rate, not at rest.

    The bend also accelerates, more so for a soft shaft. Only the load that is left
    at the bend says whether the start is right.
    """
    _settle_gate(8e-13)


def test_settle_gate_refuses_a_start_out_of_balance() -> None:
    with pytest.raises(PredictionValidationError, match="not settled"):
        _settle_gate(5.4e-4)


def test_settle_gate_refuses_a_run_that_recorded_no_residual() -> None:
    with pytest.raises(PredictionValidationError, match="not settled"):
        _settle_gate(None)


def _strike(loft_deg: float, speed_mps: float = 45.0, open_deg: float = 0.0) -> Any:
    from src.shared.python.physics.swing_ball_flight_pipeline import SwingState

    loft, face = math.radians(loft_deg), math.radians(open_deg)
    return SwingState(
        clubhead_velocity=np.array([speed_mps, 0.0, 0.0]),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=np.array(
            [
                math.cos(loft) * math.cos(face),
                -math.cos(loft) * math.sin(face),
                math.sin(loft),
            ]
        ),
    )


def test_receding_face_is_refused() -> None:
    with pytest.raises(PredictionValidationError, match="approach"):
        stages.launch_and_flight(make_case(), _strike(10.0, speed_mps=-45.0))


def test_capped_launch_spin_is_refused() -> None:
    """A 35 degree driver strike spins past the 3500 rpm envelope."""
    with pytest.raises(PredictionValidationError, match="validity"):
        stages.launch_and_flight(make_case(), _strike(35.0))


@pytest.mark.parametrize("level", ["enforce", "off"])
def test_downward_launch_is_refused_at_any_contract_level(
    level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python import contracts

    monkeypatch.setattr(contracts, "_contracts_enabled", lambda: level == "enforce")
    with pytest.raises(PredictionValidationError):
        stages.launch_and_flight(make_case(), _strike(-5.0))


# --- conversions and signs --------------------------------------------------


def test_unit_constants_match_hand_values() -> None:
    factors = (stages.RAD_PER_DEG, stages.RAD_S_PER_RPM)
    assert factors == pytest.approx((math.pi / 180.0, math.pi / 30.0))


def test_launch_conversion_matches_hand_values() -> None:
    """3000 rpm is 100 pi rad/s; the axis tilts asin(0.6) to the right."""
    launch = SimpleNamespace(
        velocity=70.0,
        launch_angle=0.2,
        azimuth_angle=-0.05,
        spin_rate=3000.0,
        spin_axis=np.array([0.8 * math.sin(-0.05), -0.8 * math.cos(0.05), -0.6]),
    )
    result: Any = SimpleNamespace(launch_conditions=launch, carry_m=200.0)
    assert stages.launch_outcomes(result) == pytest.approx(
        {
            "ball_speed": 70.0,
            "launch_angle": 0.2,
            "launch_direction": 0.05,
            "back_spin": 80.0 * math.pi,
            "spin_axis": math.asin(0.6),
            "carry_distance": 200.0,
        }
    )


def test_launch_without_spin_is_refused() -> None:
    launch = SimpleNamespace(
        spin_rate=0.0, spin_axis=np.array([0.0, -1.0, 0.0]), azimuth_angle=0.0
    )
    result: Any = SimpleNamespace(launch_conditions=launch, carry_m=1.0)
    with pytest.raises(ContractError, match="spin"):
        stages.launch_outcomes(result)


def test_open_face_launches_and_curves_right() -> None:
    flight = stages.launch_and_flight(make_case(), _strike(12.0, open_deg=3.0))
    outcomes = stages.launch_outcomes(flight)
    assert 0.0 < outcomes["launch_direction"] < math.radians(3.0)
    assert outcomes["spin_axis"] > 0.0
    assert flight.trajectory[-1].position[1] < 0.0  # y is left


def test_square_strike_matches_the_registry_model() -> None:
    """The adapter hands the registry model the launch it would build itself."""
    from src.shared.python.physics.flight_models import (
        FlightModelRegistry,
        FlightModelType,
        UnifiedLaunchConditions,
    )

    flight = stages.launch_and_flight(make_case(), _strike(12.0))
    launch = flight.launch_conditions
    direct = FlightModelRegistry.get_model(FlightModelType.WATERLOO_PENNER).simulate(
        UnifiedLaunchConditions(
            ball_speed=launch.velocity,
            launch_angle=launch.launch_angle,
            spin_rate=launch.spin_rate,
        )
    )
    assert flight.carry_m == pytest.approx(direct.carry_distance, rel=1e-12)


def test_reference_head_is_square_at_the_declared_loft() -> None:
    track, head = reference_grip_track(), reference_head_geometry(LOFT_RAD)
    index = int(np.argmin(np.abs(track.times_s)))
    normal = track.rotation[index] @ head.normal_club
    assert track.times_s[index] == pytest.approx(0.0, abs=1e-12)
    assert normal == pytest.approx([math.cos(LOFT_RAD), 0.0, math.sin(LOFT_RAD)])
    assert np.linalg.det(track.rotation) == pytest.approx(np.ones(len(track.times_s)))


# --- declared facts ---------------------------------------------------------


def test_plant_satisfies_the_protocol() -> None:
    plant = GripDrivenShaftPlant(make_case())
    assert isinstance(plant, PredictionPlant)
    assert set(plant.outcome_quantities) == set(SCORED_QUANTITIES) - {"side_spin"}
    assert declared_prior().names == plant.subject_parameter_names


def test_the_lead_in_score_is_declared_a_nuisance_parameter() -> None:
    plant = GripDrivenShaftPlant(make_case())
    assert dict(checked_nuisance_parameters(plant)) == {"lead_in_score": (0.0, 1.0)}


def test_a_client_cannot_narrow_the_lead_in_allowance() -> None:
    """The refusal comes before any simulation, so the test is cheap."""
    plant = GripDrivenShaftPlant(make_case())
    prior = declared_prior()
    index = prior.names.index("lead_in_score")
    narrow = np.array(prior.covariance)
    narrow[index, index] = 0.25
    receipt = predict_intervention(
        plant,
        dataclasses.replace(prior, covariance=narrow),
        InterventionSpec(
            intervention_id="same",
            kind="shaft_swap",
            description="No change",
            baseline_condition=CONDITION,
            intervention_condition=CONDITION,
            adaptation_assumption="fixed_hand_motion",
        ),
        PredictionSettings(
            n_samples=20,
            seed=0,
            interval_level=0.9,
            population="synthetic reference arc",
            prerequisites=_ledger(plant.required_prerequisites, resolved=True),
        ),
    )
    assert len(receipt.blockers) == 1
    assert "lead_in_score" in receipt.blockers[0]


def test_every_configuration_has_its_own_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every field of the case and every fitting setting reaches the identity."""
    monkeypatch.setattr(rust_kernel, "is_rust_available", lambda: True)
    track, head = reference_grip_track(), reference_head_geometry(LOFT_RAD)
    grip, turn = track.grip_m.copy(), track.rotation.copy()
    grip[7, 1] += 1e-6
    turn[7] = turn[8]
    settings: list[dict[str, Any]] = [
        {"settings": dataclasses.replace(FAST, **{name: value})}
        for name, value in {
            "integration_dt_s": 2.5e-4,
            "lead_in_s": 0.26,
            "post_impact_s": 0.006,
            "record_every": 2,
            "history_before_start_s": FAST.history_before_start_s * 0.5,
            "extend_s": FAST.extend_s * 2.0,
            "outlier_half_window": FAST.outlier_half_window + 1,
            "outlier_threshold_k": FAST.outlier_threshold_k + 1.0,
            "lowpass_cutoff_hz": None,
            "lowpass_order": FAST.lowpass_order + 1,
            "filter_pad_samples": FAST.filter_pad_samples + 1,
            "filter_fit_samples": FAST.filter_fit_samples + 1,
            "chain_links": 3,
        }.items()
    ]
    assert len(settings) == len(dataclasses.fields(FAST))
    variants: list[dict[str, Any]] = [
        {},
        {"club": IRON_7},
        {"club": dataclasses.replace(DRIVER, length_m=DRIVER.length_m + 0.01)},
        {"head": reference_head_geometry(LOFT_RAD + 0.01)},
        {"head": dataclasses.replace(head, centre_club_m=head.centre_club_m + 1e-3)},
        {"track": dataclasses.replace(track, times_s=track.times_s + 1e-6)},
        {"track": dataclasses.replace(track, grip_m=grip)},
        {"track": dataclasses.replace(track, rotation=turn)},
        {"impact_time_s": 0.002},
        {"flight_model": FlightModelChoice.RUST_BALL_FLIGHT},
        {"flex": "Regular"},
        {"target_direction": (0.0, 1.0, 0.0)},
        *settings,
    ]
    assert {name for v in variants for name in v} == {
        field.name for field in dataclasses.fields(GripDrivenCase)
    }
    identities = [
        plant_identity(GripDrivenShaftPlant(make_case(**changes)))
        for changes in variants
    ]
    assert len(set(identities)) == len(variants)
    assert identities[0] == plant_identity(GripDrivenShaftPlant(make_case()))


def test_prior_is_declared_and_admissible() -> None:
    prior = declared_prior()
    assert prior.source == "declared_prior"
    assert prior.calibration_digest is None and prior.n_calibration_units == 0
    assert prior.mean_mapping() == SUBJECT
    assert prior.covariance[0][0] == pytest.approx(ASSUMED_STIFFNESS_CALIBRATION_SD**2)


def _ledger(findings: tuple[str, ...], *, resolved: bool) -> tuple[Prerequisite, ...]:
    """Return a unit-test ledger; the committed one is not read."""
    return tuple(
        Prerequisite(
            finding=finding,
            title=f"Finding {finding}",
            status="resolved" if resolved else "open",
            fix_reference="unit test" if resolved else None,
            merge_sha="a1" * 20 if resolved else None,
            tests=("tests/unit/prediction_validation/test_outcome_chain.py",)
            if resolved
            else (),
            note="test entry",
        )
        for finding in findings
    )


def test_open_path_finding_blocks() -> None:
    plant = GripDrivenShaftPlant(make_case())
    assert plant.required_prerequisites == ("UD-A-02", "UD-L-19")
    ledger = _ledger(plant.required_prerequisites, resolved=False)
    assert len(blockers_for(plant.required_prerequisites, ledger)) == 2


def test_rust_flight_adds_its_own_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_kernel, "is_rust_available", lambda: True)
    plant = GripDrivenShaftPlant(
        make_case(flight_model=FlightModelChoice.RUST_BALL_FLIGHT)
    )
    assert "UD-A-10" in plant.required_prerequisites
    flight = plant.stage_provenance()[-1]
    assert "BallFlightSimulator" in flight.model_id


def test_stage_provenance_is_complete() -> None:
    pytest.importorskip("mujoco")
    records = GripDrivenShaftPlant(make_case()).stage_provenance()
    assert [record.stage for record in records] == [
        "shaft_chain",
        "grip_driven_shaft",
        "impact_state",
        "launch",
        "flight",
    ]
    assert len({record.inputs_digest for record in records}) == len(records)
    assert "flex frequency rating" in records[0].notes
    assert "not bench-measured" in records[0].notes
    assert "WaterlooPennerModel" in records[-1].model_id
    assert "lead_in_score" in records[1].notes
    assert "numerical-sensitivity allowance" in records[1].notes
    assert records == GripDrivenShaftPlant(make_case()).stage_provenance()


def test_input_change_reaches_every_later_digest() -> None:
    pytest.importorskip("mujoco")
    first = GripDrivenShaftPlant(make_case()).stage_provenance()
    track = reference_grip_track(angular_rate_rad_s=27.0)
    second = GripDrivenShaftPlant(make_case(track=track)).stage_provenance()
    same = [
        a.inputs_digest == b.inputs_digest for a, b in zip(first, second, strict=True)
    ]
    assert same == [True, False, False, False, False]


def test_import_loads_no_engine_or_launcher() -> None:
    program = (
        "import json, sys; "
        "import src.shared.python.prediction_validation.outcome_chain; "
        "print(json.dumps(sorted(sys.modules)))"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=50,
        check=True,
        cwd=str(Path(__file__).resolve().parents[3]),
    )
    loaded = json.loads(done.stdout.splitlines()[-1])
    forbidden = ("mujoco", "scipy", "src.engines", "src.api", "src.launchers")
    assert not [name for name in loaded if name.startswith(forbidden)]


# --- lead-in sensitivity ----------------------------------------------------

SWEEP = dataclasses.replace(
    FAST, lead_in_s=0.35, integration_dt_s=1e-3, record_every=10, post_impact_s=0.01
)
SOFT = CONDITION | {"shaft_stiffness_scale": 0.8}
#: Club-speed change to SOFT at lead-ins of 0.25, 0.35 and 0.45 s, m/s.
LEAD_IN_CHANGES = [-0.0368, -0.0136, -0.0240]


def test_step_above_one_millisecond_is_refused_by_name() -> None:
    """The lead-in is a whole number of records, so only the step is wrong."""
    settings = dataclasses.replace(FAST, integration_dt_s=0.25 / 249)
    with pytest.raises(ContractError, match="integration_dt_s of 1.004 ms"):
        make_case(settings=settings)


@pytest.mark.parametrize("score", [0.0, 0.45])
def test_step_of_one_millisecond_is_accepted_at_every_lead_in(score: float) -> None:
    """The second score stretches the step above the limit; the draw still runs."""
    pytest.importorskip("mujoco")
    moved = _with_lead_in(SWEEP, score)
    assert (moved.integration_dt_s > SWEEP.integration_dt_s) == (score != 0.0)
    plant = GripDrivenShaftPlant(make_case(settings=SWEEP))
    outcomes = plant.simulate(SUBJECT | {"lead_in_score": score}, CONDITION)
    assert outcomes["club_speed"] == pytest.approx(44.3, abs=0.1)


def test_nominal_lead_in_leaves_the_settings_alone() -> None:
    assert _with_lead_in(FAST, 0.0) is FAST


@pytest.mark.parametrize("score", [-40.0, -1.3, -1e-9, 0.7, 40.0])
def test_lead_in_stays_in_range_and_ends_on_a_record(score: float) -> None:
    settings = dataclasses.replace(FAST, record_every=5)
    moved = _with_lead_in(settings, score)
    assert abs(moved.lead_in_s - settings.lead_in_s) <= LEAD_IN_HALF_RANGE_S + 1e-12
    records = moved.lead_in_s / (moved.integration_dt_s * moved.record_every)
    assert records == pytest.approx(round(records), abs=1e-9)
    # At most half a record in the shortest lead-in: 1.25 ms in 150 ms.
    assert moved.integration_dt_s == pytest.approx(settings.integration_dt_s, rel=0.01)


def test_lead_in_is_uniform_over_the_declared_range() -> None:
    """Scores at the normal quartiles land half way out; the map is monotonic."""
    quartile = 0.6744897501960817
    leads = [
        _with_lead_in(FAST, score).lead_in_s for score in (-quartile, 1e-6, quartile)
    ]
    assert np.diff(leads) == pytest.approx([LEAD_IN_HALF_RANGE_S / 2.0] * 2, rel=1e-4)


@pytest.mark.slow
@pytest.mark.timeout(180)
def test_interval_covers_the_lead_in_spread_of_club_speed() -> None:
    """The reported interval holds the changes measured at three lead-ins.

    The start at the static bend's rate (#17197) keeps one sign, but the size of
    the change still depends on the lead-in. The 1 ms step changes club speed by
    less than 1e-5 m/s here.
    """
    pytest.importorskip("mujoco")
    measured = []
    for lead_in in (0.25, 0.35, 0.45):
        moved = dataclasses.replace(SWEEP, lead_in_s=lead_in)
        case = make_case(settings=SWEEP)
        speeds = []
        for condition in (CONDITION, SOFT):
            shaft = stages.ShaftSettings(
                condition["shaft_stiffness_scale"], 1.0, DRIVER.shaft_mass_kg
            )
            run = stages.run_shaft(case, stages.build_chain(case, shaft), 0.0, moved)
            delivery = stages.delivery_at_impact(case, run, 0.0)
            speeds.append(delivery.parameters.clubhead_speed_mps)
        measured.append(speeds[1] - speeds[0])
    assert measured == pytest.approx(LEAD_IN_CHANGES, abs=5e-4)
    low, high = _club_speed_interval()
    assert low <= min(measured) and max(measured) <= high


@pytest.mark.slow
@pytest.mark.timeout(180)
def test_interval_without_the_lead_in_allowance_misses_the_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At a fixed lead-in the 90 percent interval is -0.013 to -0.010 m/s.

    The change at the nominal lead-in of 0.35 s lies at its lower end, so the
    claim rests on the changes at 0.25 and 0.45 s, both 0.01 m/s or more outside.
    """
    pytest.importorskip("mujoco")
    monkeypatch.setattr(outcome_chain, "LEAD_IN_HALF_RANGE_S", 0.0)
    low, high = _club_speed_interval()
    assert (low, high) == pytest.approx((-0.0134, -0.0102), abs=5e-4)
    shortest, _, longest = LEAD_IN_CHANGES
    assert max(shortest, longest) < low - 0.01


def _club_speed_interval() -> tuple[float, float]:
    """Return the 90 percent interval of the club-speed change to ``SOFT``."""
    plant = GripDrivenShaftPlant(make_case(settings=SWEEP))
    receipt = predict_intervention(
        plant,
        declared_prior(),
        InterventionSpec(
            intervention_id="softer-shaft",
            kind="shaft_swap",
            description="20 percent softer shaft",
            baseline_condition=CONDITION,
            intervention_condition=SOFT,
            adaptation_assumption="fixed_hand_motion",
        ),
        PredictionSettings(
            n_samples=20,
            seed=0,
            interval_level=0.9,
            population="synthetic reference arc",
            prerequisites=_ledger(plant.required_prerequisites, resolved=True),
        ),
    )
    assert receipt.blockers == ()
    change = next(c for c in receipt.changes if c.quantity == "club_speed")
    low, high = change.expected_interval
    return low, high


# --- the full chain ---------------------------------------------------------


def test_outcomes_are_si_and_physically_plausible() -> None:
    """Loose bounds that a value left in rpm, degrees, mph or yards would miss."""
    out = baseline()
    assert set(out) == set(SCORED_QUANTITIES) - {"side_spin"}
    assert all(math.isfinite(value) for value in out.values())
    # Rigid lever: 28 rad/s about a hub 0.70 + 0.891 m away gives 44.5 m/s.
    assert out["club_speed"] == pytest.approx(28.0 * 1.591, rel=0.05)
    # Equal masses cannot exceed (1 + e) = 1.83 times the club speed; a driver
    # head on a ball reaches about 1.5.
    assert 1.3 < out["ball_speed"] / out["club_speed"] < 1.55
    for name, unit in SCORED_QUANTITIES.items():
        if unit == "rad" and name in out:
            assert abs(out[name]) < 0.5
    # A driver ball leaves between the attack angle and the face's loft.
    assert out["attack_angle"] < out["launch_angle"] < out["dynamic_loft"]
    # 100 to 367 rad/s is 950 to 3500 rpm, the driver validity envelope.
    assert 100.0 < out["back_spin"] < 367.0
    # Wide band around the 150 to 220 m usual for a driver swung near 45 m/s.
    assert 100.0 < out["carry_distance"] < 250.0


@pytest.mark.slow
def test_simulation_is_bit_identical_across_plants() -> None:
    """Also the no-op pair: equal conditions give exactly equal outcomes."""
    again = GripDrivenShaftPlant(make_case()).simulate(dict(SUBJECT), dict(CONDITION))
    assert again == baseline()


@pytest.mark.slow
def test_softer_shaft_changes_the_delivery() -> None:
    soft = GripDrivenShaftPlant(make_case()).simulate(
        SUBJECT, CONDITION | {"shaft_stiffness_scale": 0.8}
    )
    delivery = ("club_speed", "dynamic_loft", "face_angle", "attack_angle")
    assert any(abs(soft[name] - baseline()[name]) > 1e-4 for name in delivery)


@pytest.mark.slow
def test_calibration_factor_and_condition_scale_multiply() -> None:
    plant = GripDrivenShaftPlant(make_case())
    by_subject = plant.simulate(
        SUBJECT | {"stiffness_calibration_factor": 1.25}, CONDITION
    )
    by_condition = plant.simulate(SUBJECT, CONDITION | {"shaft_stiffness_scale": 1.25})
    assert by_subject == by_condition != baseline()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("role", "changes"),
    [
        ("subject", {"damping_scale": 2.0}),
        ("subject", {"impact_time_offset_s": 0.002}),
        ("condition", {"shaft_mass_kg": 0.050}),
    ],
)
def test_every_parameter_reaches_the_outcomes(
    role: str, changes: dict[str, float]
) -> None:
    pytest.importorskip("mujoco")
    inputs = {"subject": dict(SUBJECT), "condition": dict(CONDITION)}
    inputs[role] |= changes
    outcomes = GripDrivenShaftPlant(make_case()).simulate(**inputs)
    assert outcomes["dynamic_loft"] != baseline()["dynamic_loft"]


@pytest.mark.slow
def test_iron_uses_its_own_head_and_restitution() -> None:
    pytest.importorskip("mujoco")
    law = stages.impact_law(IRON_7.name, 30.0)
    assert law.cor == pytest.approx(0.86 - 0.0029 * 30.0)
    case = make_case(club=IRON_7, head=reference_head_geometry(math.radians(30.0)))
    iron = GripDrivenShaftPlant(case).simulate(
        SUBJECT, {"shaft_stiffness_scale": 1.5, "shaft_mass_kg": IRON_7.shaft_mass_kg}
    )
    assert iron["back_spin"] > baseline()["back_spin"]
