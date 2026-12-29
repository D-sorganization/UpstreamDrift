"""Predictions: zero-intervention identity, determinism, blocking (#17179, #17190)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from scipy.stats import binom

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    plant_identity,
)
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    _interval,
    predict_intervention,
    predict_sweep,
)
from src.shared.python.prediction_validation.prerequisites import Prerequisite
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.vocabulary import ClaimTier

pytestmark = pytest.mark.unit

MEAN = (9.5, 4.2, 0.02)
SD = (0.2, 0.15, 0.01)
LONG = {**REFERENCE_CONDITION, "club_length_m": 1.2}
NOISE = NoiseModel(10, 5, {"club_speed": 0.5, "carry_distance": 5.0})


def estimate(
    mean: tuple[float, ...] = MEAN, sd: tuple[float, ...] = SD, **changes: Any
) -> ParameterEstimate:
    """Return a fit with independent parameters."""
    fields: dict[str, Any] = {
        "names": SUBJECT_PARAMETERS,
        "mean": mean,
        "covariance": np.diag(np.square(sd)),
        "source": "least_squares_fit",
        "calibration_digest": "ab" * 32,
        "n_calibration_units": 10,
        "plant_identity": plant_identity(ManufacturedPlant()),
    }
    return ParameterEstimate(**(fields | changes))


def spec(
    after: Mapping[str, float] = LONG,
    before: Mapping[str, float] = REFERENCE_CONDITION,
    **changes: Any,
) -> InterventionSpec:
    """Return a change of condition."""
    fields: dict[str, Any] = {
        "intervention_id": "longer",
        "kind": "club_change",
        "description": "Test change",
        "baseline_condition": before,
        "intervention_condition": after,
        "adaptation_assumption": "fixed_hand_motion",
    }
    return InterventionSpec(**(fields | changes))


def settings(**changes: Any) -> PredictionSettings:
    """Return cheap settings with a noise model."""
    fields: dict[str, Any] = {
        "n_samples": 200,
        "seed": 3,
        "interval_level": 0.9,
        "population": "manufactured test subjects",
        "noise_model": NOISE,
        "prerequisites": (),
    }
    return PredictionSettings(**(fields | changes))


def intervals(receipt: PredictionReceipt) -> list[tuple[float, float]]:
    """Return the expected intervals in outcome order."""
    return [change.expected_interval for change in receipt.changes]


def assert_blocked(receipt: PredictionReceipt, *messages: str) -> None:
    """Assert a receipt with reasons and without any number."""
    assert receipt.status == "blocked"
    assert receipt.changes == ()
    assert receipt.claims == ()
    assert receipt.seed is None
    assert receipt.n_samples is None
    assert len(receipt.blockers) == len(messages)
    for blocker, message in zip(receipt.blockers, messages, strict=True):
        assert message in blocker


def test_no_op_changes_nothing_for_random_subjects_and_conditions() -> None:
    rng = np.random.default_rng(17179)
    for index in range(100):
        mean = tuple((np.array(MEAN) * rng.uniform(0.7, 1.3, 3)).tolist())
        condition = {
            name: value * float(rng.uniform(0.7, 1.3))
            for name, value in REFERENCE_CONDITION.items()
        }
        no_op = spec(after=condition, before=condition)
        chosen = settings(n_samples=20, seed=index)
        single = predict_intervention(
            ManufacturedPlant(), estimate(mean), no_op, chosen
        )
        (swept,) = predict_sweep(ManufacturedPlant(), estimate(mean), [no_op], chosen)
        for receipt in (single, swept):
            assert receipt.status == "predicted"
            assert len(receipt.changes) == 5
            for change in receipt.changes:
                assert change.change == 0.0
                assert change.expected_interval == (0.0, 0.0)
                covered = change.quantity in NOISE.repeatability_sd
                assert change.predictive_interval == ((0.0, 0.0) if covered else None)


def test_a_plant_that_is_not_deterministic_fails_the_no_op_identity() -> None:
    class DriftingPlant(ManufacturedPlant):
        calls = 0

        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            self.calls += 1
            outcomes = dict(super().simulate(subject, condition))
            outcomes["club_speed"] += 1e-6 * self.calls
            return outcomes

    with pytest.raises(ContractError, match="no-op"):
        predict_intervention(
            DriftingPlant(), estimate(), spec(after=REFERENCE_CONDITION), settings()
        )


def test_same_seed_gives_the_same_receipt() -> None:
    plant = ManufacturedPlant()
    # The softer shaft matters: without it the launch change is exactly zero, and
    # the test needs every outcome change to be uncertain.
    change = spec({**LONG, "head_mass_kg": 0.23, "shaft_stiffness_scale": 0.7})
    first = predict_intervention(plant, estimate(), change, settings())
    again = predict_intervention(plant, estimate(), change, settings())
    assert first.digest() == again.digest()
    assert PredictionReceipt.from_dict(first.to_dict()) == first
    other = predict_intervention(plant, estimate(), change, settings(seed=4))
    assert [c.change for c in other.changes] == [c.change for c in first.changes]
    for mine, theirs in zip(intervals(first), intervals(other), strict=True):
        assert mine != theirs


def test_central_change_is_the_analytic_difference() -> None:
    subject = dict(zip(SUBJECT_PARAMETERS, MEAN, strict=True))
    plant = ManufacturedPlant()
    before = plant.simulate(subject, REFERENCE_CONDITION)
    after = plant.simulate(subject, LONG)
    receipt = predict_intervention(plant, estimate(), spec(), settings())
    for change in receipt.changes:
        expected = after[change.quantity] - before[change.quantity]
        assert change.change == pytest.approx(expected, rel=1e-12, abs=0.0)
    # Independent of the plant code: hand speed times gain times relative length.
    speed = {c.quantity: c.change for c in receipt.changes}["club_speed"]
    assert speed == pytest.approx(9.5 * 4.2 * (1.2 / 1.14 - 1.0), rel=1e-12)


def test_estimate_order_does_not_matter() -> None:
    reversed_estimate = estimate(
        mean=MEAN[::-1], sd=(0.0, 0.0, 0.0), names=SUBJECT_PARAMETERS[::-1]
    )
    plant = ManufacturedPlant()
    first = predict_intervention(plant, reversed_estimate, spec(), settings())
    second = predict_intervention(
        plant, estimate(sd=(0.0, 0.0, 0.0)), spec(), settings()
    )
    assert first.changes == second.changes


def test_zero_covariance_collapses_the_expected_interval() -> None:
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(sd=(0.0, 0.0, 0.0)), spec(), settings()
    )
    for change in receipt.changes:
        assert change.expected_interval == (change.change, change.change)
    speed = receipt.changes[0]
    assert speed.predictive_interval is not None
    assert speed.predictive_interval[0] < speed.change < speed.predictive_interval[1]


def test_common_draws_cancel_the_shared_uncertainty() -> None:
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(), spec(), settings(n_samples=4000)
    )
    low, high = receipt.changes[0].expected_interval
    # d(change)/d(hand speed) = gain * 0.0526 and d/d(gain) = speed * 0.0526.
    ratio = 1.2 / 1.14 - 1.0
    sd = ratio * math.hypot(4.2 * 0.2, 9.5 * 0.15)
    # The standard error of this interval width is about 2 percent.
    assert high - low == pytest.approx(2 * 1.645 * sd, rel=0.1)


def test_predictive_interval_has_the_width_of_a_mean_difference() -> None:
    receipt = predict_intervention(
        ManufacturedPlant(),
        estimate(sd=(0.0, 0.0, 0.0)),
        spec(),
        settings(n_samples=4000),
    )
    covered = [c for c in receipt.changes if c.predictive_interval is not None]
    assert {c.quantity for c in covered} == set(NOISE.repeatability_sd)
    for change in covered:
        assert change.predictive_interval is not None
        low, high = change.predictive_interval
        sd = NOISE.repeatability_sd[change.quantity] * math.sqrt(1 / 10 + 1 / 5)
        assert high - low == pytest.approx(2 * 1.645 * sd, rel=0.1)


def test_noise_model_does_not_alter_the_expected_interval() -> None:
    plant = ManufacturedPlant()
    noisy = predict_intervention(plant, estimate(), spec(), settings())
    quiet = predict_intervention(plant, estimate(), spec(), settings(noise_model=None))
    assert intervals(noisy) == intervals(quiet)
    assert all(change.predictive_interval is None for change in quiet.changes)


def test_every_change_has_one_experimental_claim() -> None:
    plant = ManufacturedPlant()
    receipt = predict_intervention(plant, estimate(), spec(), settings())
    assert [c.quantity for c in receipt.claims] == list(plant.outcome_quantities)
    for claim in receipt.claims:
        assert claim.tier is ClaimTier.EXPERIMENTAL
        assert claim.population == "manufactured test subjects"
        assert claim.tolerance is None
        assert claim.evidence_reference is None
    assert receipt.stages == plant.stage_provenance()
    assert receipt.calibration_digest == "ab" * 32


@pytest.mark.parametrize("assumption", ["fixed_joint_torques", "reoptimized"])
def test_unadmitted_adaptation_is_blocked(assumption: str) -> None:
    receipt = predict_intervention(
        ManufacturedPlant(),
        estimate(),
        spec(adaptation_assumption=assumption),
        settings(),
    )
    assert_blocked(receipt, assumption)
    assert receipt.calibration_digest == "ab" * 32


def test_open_or_untracked_prerequisites_are_blocked() -> None:
    class GatedPlant(ManufacturedPlant):
        required_prerequisites = ("UD-A-02", "UD-X-99")

    entry = Prerequisite("UD-A-02", "Bad shaft", "open", None, None, (), "note")
    receipt = predict_intervention(
        GatedPlant(), estimate(), spec(), settings(prerequisites=(entry,))
    )
    assert_blocked(receipt, "UD-A-02 is open", "UD-X-99 is not tracked")


def test_without_explicit_prerequisites_the_committed_ledger_is_read() -> None:
    class GatedPlant(ManufacturedPlant):
        required_prerequisites = ("NOT-A-FINDING",)

    receipt = predict_intervention(
        GatedPlant(), estimate(), spec(), settings(prerequisites=None)
    )
    assert_blocked(receipt, "NOT-A-FINDING is not tracked")


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        ({"club_length_m": 1.1}, "missing ['head_mass_kg'"),
        ({**REFERENCE_CONDITION, "grip_size_m": 0.03}, "unknown ['grip_size_m']"),
    ],
)
def test_conditions_that_do_not_match_the_plant_are_blocked(
    condition: dict[str, float], message: str
) -> None:
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(), spec(condition, condition), settings()
    )
    assert_blocked(receipt, message)


@pytest.mark.parametrize(
    "names",
    [SUBJECT_PARAMETERS[:2], (*SUBJECT_PARAMETERS, "grip_strength")],
    ids=["missing", "extra"],
)
def test_estimates_that_do_not_match_the_plant_are_blocked(
    names: tuple[str, ...],
) -> None:
    ones = (1.0,) * len(names)
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(ones, ones, names=names), spec(), settings()
    )
    assert_blocked(receipt, "the estimate covers")


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("side", ["baseline", "intervention"])
def test_non_finite_outcomes_are_blocked(bad: float, side: str) -> None:
    bad_length = 1.14 if side == "baseline" else 1.2

    class BrokenPlant(ManufacturedPlant):
        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            outcomes = dict(super().simulate(subject, condition))
            # Only some draws fail, so the central value alone looks healthy.
            if condition["club_length_m"] == bad_length and (
                subject["release_gain"] > MEAN[1] + 0.1
            ):
                outcomes["ball_speed"] = bad
            return outcomes

    receipt = predict_intervention(BrokenPlant(), estimate(), spec(), settings())
    assert_blocked(receipt, f"ball_speed is not finite under the {side}")


def test_a_plant_refusal_is_blocked_with_its_reason() -> None:
    massless = {**REFERENCE_CONDITION, "head_mass_kg": -0.1}
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(), spec(massless), settings()
    )
    assert_blocked(receipt, "head_mass_kg must be positive")


def test_a_missing_outcome_is_blocked() -> None:
    class SilentPlant(ManufacturedPlant):
        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            return {"club_speed": 40.0}

    receipt = predict_intervention(SilentPlant(), estimate(), spec(), settings())
    assert_blocked(receipt, "the plant returned no")


def test_all_blockers_are_reported_together() -> None:
    receipt = predict_intervention(
        ManufacturedPlant(),
        estimate(MEAN[:2], SD[:2], names=SUBJECT_PARAMETERS[:2]),
        spec({"a": 1.0}, {"a": 2.0}, adaptation_assumption="reoptimized"),
        settings(),
    )
    assert_blocked(receipt, "the estimate covers", "reoptimized", "unknown ['a']")


def test_a_plant_with_an_unscored_outcome_is_refused() -> None:
    class TorquePlant(ManufacturedPlant):
        outcome_quantities = ("club_speed", "wrist_torque")

    with pytest.raises(ScoringRefusedError):
        predict_intervention(TorquePlant(), estimate(), spec(), settings())


def test_sweep_points_equal_single_predictions() -> None:
    specs = [
        spec({**REFERENCE_CONDITION, "head_mass_kg": mass}, intervention_id=f"m{mass}")
        for mass in (0.19, 0.2, 0.21)
    ]
    specs.insert(1, spec(intervention_id="bad", adaptation_assumption="reoptimized"))
    plant = ManufacturedPlant()
    receipts = predict_sweep(plant, estimate(), specs, settings())
    assert [r.intervention for r in receipts] == specs
    assert [r.status.value for r in receipts] == [
        "predicted",
        "blocked",
        "predicted",
        "predicted",
    ]
    assert {r.calibration_digest for r in receipts} == {"ab" * 32}
    for item, receipt in zip(specs, receipts, strict=True):
        single = predict_intervention(plant, estimate(), item, settings())
        assert receipt == single


def test_empty_or_ambiguous_sweeps_are_refused() -> None:
    for specs in ([], [spec(), spec()]):
        with pytest.raises(ContractError, match="unique intervention ids"):
            predict_sweep(ManufacturedPlant(), estimate(), specs, settings())


@pytest.mark.parametrize(
    "changes",
    [
        {"n_samples": 19},
        {"n_samples": 199, "interval_level": 0.99},
        {"interval_level": 1.0},
        {"interval_level": 0.0},
        {"seed": -1},
        {"population": " "},
        {"noise_model": {"club_speed": 0.5}},
    ],
)
def test_malformed_settings_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        settings(**changes)


@pytest.mark.parametrize(
    ("error", "blocks"),
    [
        (ContractError("out of domain"), True),
        (ScoringRefusedError("out of domain"), True),
        (ValueError("out of domain"), False),
        (RuntimeError("out of domain"), False),
    ],
    ids=lambda value: type(value).__name__,
)
def test_only_package_refusals_of_a_plant_are_blocked(
    error: Exception, blocks: bool
) -> None:
    class RefusingPlant(ManufacturedPlant):
        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            # Only some draws are refused, never the mean.
            if subject["release_gain"] > MEAN[1] + 0.1:
                raise error
            return super().simulate(subject, condition)

    if blocks:
        receipt = predict_intervention(RefusingPlant(), estimate(), spec(), settings())
        assert_blocked(receipt, "refused to simulate: out of domain")
    else:
        with pytest.raises(type(error), match="out of domain"):
            predict_intervention(RefusingPlant(), estimate(), spec(), settings())


PRIOR: dict[str, Any] = {
    "source": "declared_prior",
    "calibration_digest": None,
    "n_calibration_units": 0,
    "plant_identity": None,
}


def test_an_estimate_from_another_plant_is_blocked() -> None:
    other = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    stranger = AdaptingGolferPlant(length_sensitivity=3.0, head_mass_sensitivity=0.0)
    fitted = estimate(plant_identity=plant_identity(other))
    for plant in (ManufacturedPlant(), stranger):
        for receipt in (
            predict_intervention(plant, fitted, spec(), settings()),
            *predict_sweep(plant, fitted, [spec()], settings()),
        ):
            assert_blocked(receipt, plant_identity(other))
            assert plant_identity(plant) in receipt.blockers[0]
    assert predict_intervention(other, fitted, spec(), settings()).blockers == ()


def test_a_declared_prior_is_tied_to_no_plant() -> None:
    for plant in (
        ManufacturedPlant(),
        AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0),
    ):
        receipt = predict_intervention(plant, estimate(**PRIOR), spec(), settings())
        assert receipt.blockers == ()


class NuisancePlant(ManufacturedPlant):
    """Plant whose loft offset is declared a numerical allowance."""

    nuisance_parameters: Mapping[str, tuple[float, float]] = {
        "delivered_loft_offset_rad": (0.02, 0.01)
    }


@pytest.mark.parametrize("source", ["fit", "prior"])
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sd": (0.2, 0.15, 0.009)}, "variance"),
        ({"sd": (0.2, 0.15, 0.0)}, "variance"),
        ({"mean": (9.5, 4.2, 0.021)}, "mean"),
        (
            {
                "covariance": (
                    (0.04, 0.0, 0.001),
                    (0.0, 0.0225, 0.0),
                    (0.001, 0.0, 0.0001),
                )
            },
            "correlated",
        ),
    ],
)
def test_a_client_cannot_narrow_a_numerical_allowance(
    changes: dict[str, Any], message: str, source: str
) -> None:
    given = estimate(**changes, **(PRIOR if source == "prior" else {}))
    receipt = predict_intervention(NuisancePlant(), given, spec(), settings())
    assert_blocked(receipt, message)
    assert "delivered_loft_offset_rad" in receipt.blockers[0]


@pytest.mark.parametrize("sd", [0.01, 0.02])
def test_a_declared_or_wider_allowance_is_accepted(sd: float) -> None:
    receipt = predict_intervention(
        NuisancePlant(), estimate(sd=(0.2, 0.15, sd)), spec(), settings()
    )
    assert receipt.blockers == ()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mean": (-9.5, 4.2, 0.02)}, "hand_speed_mps must be positive"),
        # The mean is fine; only some draws have a negative hand speed.
        ({"sd": (9.0, 0.15, 0.01)}, "hand_speed_mps must be positive"),
        ({"sd": (0.2, 4.0, 0.0)}, "release_gain must be positive"),
    ],
)
def test_impossible_subjects_block_the_receipt(
    changes: dict[str, Any], message: str
) -> None:
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(**changes), spec(), settings()
    )
    assert_blocked(receipt, message)


def test_an_overflowing_condition_blocks_the_receipt() -> None:
    limp = {**REFERENCE_CONDITION, "shaft_stiffness_scale": 1e-320}
    receipt = predict_intervention(
        ManufacturedPlant(), estimate(), spec(limp), settings()
    )
    assert_blocked(receipt, "refused to simulate")


@pytest.mark.parametrize("n_samples", [20, 40, 200])
def test_an_interval_from_few_draws_keeps_its_stated_coverage(n_samples: int) -> None:
    # A further draw from the same law falls inside the interval of n draws with
    # probability level when the bounds are the unbiased order statistics,
    # whatever the law. Hits are Binomial(10000, 0.9): the standard error is
    # 0.003 and the band is the exact 99.9 % range. NumPy's default quantile
    # gives 0.82 for 20 draws, 0.86 for 40 and 0.89 for 200.
    trials = 10_000
    rng = np.random.default_rng(1)
    samples = rng.standard_normal((trials, n_samples))
    future = rng.standard_normal(trials)
    bounds = np.array([_interval(row, 0.9) for row in samples])
    hits = int(np.sum((bounds[:, 0] <= future) & (future <= bounds[:, 1])))
    low, high = binom.interval(0.999, trials, 0.9)
    assert low <= hits <= high


def test_a_receipt_shows_the_quality_of_its_calibration() -> None:
    quality = {"scale_degrees_of_freedom": 30, "reduced_chi_square": 1.25}
    plant = ManufacturedPlant()
    fitted = estimate(**quality)
    receipt = predict_intervention(plant, fitted, spec(), settings())
    document = receipt.to_dict()
    assert document["scale_degrees_of_freedom"] == 30
    assert document["reduced_chi_square"] == 1.25
    assert document["n_calibration_units"] == 10
    assert PredictionReceipt.from_dict(document) == receipt

    prior = predict_intervention(plant, estimate(**PRIOR), spec(), settings())
    blocked = predict_intervention(
        plant, fitted, spec(adaptation_assumption="reoptimized"), settings()
    )
    for other in (prior, blocked):
        assert other.scale_degrees_of_freedom is None
        assert other.reduced_chi_square is None
        assert other.n_calibration_units is None
