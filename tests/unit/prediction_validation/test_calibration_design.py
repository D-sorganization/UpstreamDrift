"""The design check of a calibration: verdict, cost and limits (#17181)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import product
from types import SimpleNamespace
from typing import Any

import pytest
from scipy.stats import chi2

from src.shared.python.prediction_validation.calibration import (
    _Residuals,
    _solve,
    calibrate_subject,
)
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.synthetic_study import SyntheticStudy
from tests.unit.prediction_validation.test_calibration import (
    BOUNDS,
    GUESS,
    NOISE,
    TRUTH,
    NuisancePlant,
    first_shot,
    settings,
    study,
    without_loft,
)

pytestmark = pytest.mark.unit


class CountingPlant(ManufacturedPlant):
    """Plant that counts its simulations."""

    max_design_simulations: int | None = None

    def __init__(self) -> None:
        self.calls = 0

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Count, then simulate."""
        self.calls += 1
        return super().simulate(subject, condition)


REMEDY = "add shots, or a second calibration condition"
WEAK = "too weak for a linearised covariance"
STARTS = [
    dict(zip(GUESS, values, strict=True))
    for values in product((6.5, 9.0, 12.5), (2.6, 4.0, 5.4), (-0.09, 0.11))
]


def verdict(data: SyntheticStudy, **changes: Any) -> str:
    """Return the refusal of the design check, empty when it accepts."""
    try:
        calibrate_subject(
            ManufacturedPlant(), data.calibration, data.conditions, settings(**changes)
        )
    except ContractError as refusal:
        return str(refusal)
    return ""


@pytest.mark.parametrize(
    ("shots", "accepted"), [(1, False), (2, False), (8, False), (11, False), (12, True)]
)
def test_the_verdict_does_not_depend_on_the_start_point(
    shots: int, accepted: bool
) -> None:
    data = study(calibration_shots=max(2, shots))
    if shots == 1:
        data = replace_calibration(data, first_shot(data))
    verdicts = {verdict(data, initial_guess=start) for start in STARTS}
    assert len(verdicts) == 1
    assert (verdicts == {""}) is accepted
    assert accepted or WEAK in verdicts.pop()


def replace_calibration(data: SyntheticStudy, records: tuple[Any, ...]) -> Any:
    """Return what :func:`verdict` reads, with other calibration records."""
    return SimpleNamespace(calibration=records, conditions=data.conditions)


@pytest.mark.parametrize("shots", [8, 12])
def test_the_verdict_does_not_depend_on_the_measured_values(shots: int) -> None:
    # A rule that saw the noise would accept a selected part of the studies, and
    # intervals do not keep their coverage in a selected part. The subjects and
    # the noise differ here; the misfit test is switched off.
    verdicts = set()
    for seed in range(20):
        truth = {**TRUTH, "hand_speed_mps": 8.0 + 0.15 * seed}
        data = study(seed=seed, calibration_shots=shots, subjects={"s1": truth})
        verdicts.add(verdict(data, misfit_quantile=1.0 - 1e-12))
    assert len(verdicts) == 1


def test_every_input_of_the_verdict_can_change_it() -> None:
    data = study()
    louder = {name: 1.5 * sd for name, sd in NOISE.items()}
    wider = {**BOUNDS, "release_gain": (1.0, 5.5)}
    assert verdict(data) == ""
    assert WEAK in verdict(study(calibration_shots=8))
    assert WEAK in verdict(data, noise_sd=louder)
    assert WEAK in verdict(data, bounds=wider)
    assert WEAK in verdict(data, linearity_design_tolerance=0.05)
    assert WEAK in verdict(data, linearity_probe_sds=4.0)


def test_a_design_is_refused_before_the_fit() -> None:
    data = study(calibration_shots=2)
    plant = CountingPlant()
    with pytest.raises(ContractError, match=f"{WEAK}.*{REMEDY}"):
        calibrate_subject(plant, data.calibration, data.conditions, settings())
    # The first point fails: one evaluation, six to linearise, at most six probes.
    assert plant.calls <= 13


def test_a_second_condition_separates_the_parameters() -> None:
    # The remedy the message names: equal shots in total, spread over two clubs.
    assert REMEDY in verdict(study(calibration_shots=6))
    split = study(
        calibration_shots=3,
        calibration_conditions={
            "base": REFERENCE_CONDITION,
            "soft": {
                **REFERENCE_CONDITION,
                "head_mass_kg": 0.4,
                "shaft_stiffness_scale": 0.3,
            },
        },
    )
    assert verdict(split) == ""


def design_cost(plant: CountingPlant, data: SyntheticStudy) -> int:
    """Return the simulations a calibration spends beyond the solver's own."""
    chosen = settings()
    # In the order of the calibration, so that both solvers take the same steps.
    records = sorted(data.calibration, key=lambda m: (m.measurement_id, m.quantity))
    residuals = _Residuals(plant, records, data.conditions, chosen)
    plant.calls = 0
    _solve(residuals, chosen)
    solver = plant.calls
    plant.calls = 0
    calibrate_subject(plant, data.calibration, data.conditions, chosen)
    return plant.calls - solver


def test_the_design_check_costs_the_stated_number_of_simulations() -> None:
    # 2 ** n + 1 points at 4 n + 1 simulations, for n = 3 and one condition.
    assert design_cost(CountingPlant(), study()) == 9 * 13


@pytest.mark.parametrize(("budget", "points"), [(13, 1), (51, 3), (117, 9), (999, 9)])
def test_a_plant_bounds_the_cost_of_the_design_check(budget: int, points: int) -> None:
    plant = CountingPlant()
    plant.max_design_simulations = budget
    assert design_cost(plant, study()) == points * 13


def test_a_smaller_design_check_shows_in_the_digest() -> None:
    data = study()
    bounded = CountingPlant()
    bounded.max_design_simulations = 13
    digests = {
        calibrate_subject(
            plant, data.calibration, data.conditions, settings()
        ).calibration_digest
        for plant in (CountingPlant(), bounded)
    }
    assert len(digests) == 2


@pytest.mark.parametrize(
    ("budget", "message"),
    [(12, "at least 13 simulations"), (0, "max_design"), (13.5, "max_design")],
)
def test_an_unusable_budget_is_refused(budget: Any, message: str) -> None:
    data = study()
    plant = CountingPlant()
    plant.max_design_simulations = budget
    with pytest.raises(ContractError, match=message):
        calibrate_subject(plant, data.calibration, data.conditions, settings())


class WalledPlant(ManufacturedPlant):
    """Plant that cannot simulate hand speeds below ``wall``."""

    def __init__(self, wall: float) -> None:
        self.wall = wall

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Refuse a slow hand."""
        if subject["hand_speed_mps"] < self.wall:
            raise ContractError("hand speed beyond the test wall")
        return super().simulate(subject, condition)


def test_points_outside_the_plants_domain() -> None:
    data = study()

    def outcome(wall: float) -> str:
        try:
            calibrate_subject(
                WalledPlant(wall), data.calibration, data.conditions, settings()
            )
        except ContractError as refusal:
            return str(refusal)
        return ""

    # The slow corners are at 7.75 m/s, the centre at 9.5 and the fast ones at
    # 11.25. No subject is behind the wall, so a point there is passed over.
    assert "beyond the test wall" in outcome(7.7)
    assert "refuses a point 2 standard deviations away" in outcome(7.7)
    assert "refuses every point of the design check" in outcome(11.3)
    assert WEAK not in outcome(8.8)


def test_nuisance_parameters_are_not_probed() -> None:
    seen = set()

    class WatchedPlant(NuisancePlant):
        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            seen.add(subject["delivered_loft_offset_rad"])
            return super().simulate(subject, condition)

    data = study(calibration_shots=40)
    calibrate_subject(
        WatchedPlant(),
        data.calibration,
        data.conditions,
        settings(initial_guess=without_loft(GUESS), bounds=without_loft(BOUNDS)),
    )
    assert seen == {0.02}


def test_what_the_misfit_test_can_detect() -> None:
    # Five quantities and three parameters leave 5 n - 3 degrees of freedom. True
    # noise of c times the declared one multiplies the statistic by c ** 2, so the
    # refusal probability is exact up to the linearisation. These are the numbers
    # in the documentation of ``misfit_quantile``.
    def detected(shots: int, power: float) -> float:
        freedom = 5 * shots - 3
        limit = chi2.ppf(0.999, freedom)
        return math.sqrt(limit / chi2.ppf(1.0 - power, freedom))

    factors = {n: [round(detected(n, p), 2) for p in (0.5, 0.95)] for n in (12, 28)}
    assert factors == {12: [1.3, 1.53], 28: [1.19, 1.32]}


def test_three_quantities_can_identify_three_parameters() -> None:
    # Fewer distinct outcomes than values: the shots of a cell all count.
    three = ("ball_speed", "launch_angle", "back_spin")
    data = study(calibration_shots=60)
    kept = tuple(m for m in data.calibration if m.quantity in three)
    accepted = replace_calibration(data, kept)
    assert "cannot identify" not in verdict(accepted)
