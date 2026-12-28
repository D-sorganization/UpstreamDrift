"""Software rung end to end: pass, negative controls and refusals (#17181)."""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    MANUFACTURED_OUTCOMES,
    REFERENCE_CONDITION,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.prerequisites import Prerequisite
from src.shared.python.prediction_validation.report import render_scorecard_markdown
from src.shared.python.prediction_validation.scorecard import build_scorecard
from src.shared.python.prediction_validation.split import declared_split
from src.shared.python.prediction_validation.synthetic_study import (
    generate_synthetic_study,
)
from src.shared.python.prediction_validation.synthetic_validation import (
    SYNTHETIC_POPULATION,
    SyntheticValidationConfig,
    SyntheticValidationResult,
    reference_synthetic_config,
    reference_synthetic_design,
    require_software_rung_passed,
    restrict_preregistration,
    run_synthetic_validation,
    score_receipt,
)
from tests.unit.prediction_validation.scoring_fixtures import TYPED_BASIS

pytestmark = pytest.mark.unit

BASELINE_GATES = {"beats_no_change", "beats_kinematic_regression"}
#: Largest error of a recovered change, as a share of the measurement noise floor. 40
#: calibration shots against a difference of two 10-shot means: the parameter error is
#: a small part of that noise.
RECOVERY_TOLERANCE = 0.5
#: Studies of the replication, counted from zero so that no seed was chosen. The first
#: few run by default.
REPLICATIONS, DEFAULT_REPLICATIONS = 30, 5
ADAPTING = AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
#: A tenth of a millimetre: nothing a launch monitor could notice.
TINY = {"tiny": {**REFERENCE_CONDITION, "club_length_m": 1.1401}}


def config(**changes: Any) -> SyntheticValidationConfig:
    """Return the reference self-check with ``changes``."""
    return replace(reference_synthetic_config(load_preregistration()), **changes)


@lru_cache(maxsize=4)
def scenario(name: str) -> SyntheticValidationResult:
    """Run one of the three scenarios once per session."""
    changes: dict[str, dict[str, Any]] = {
        "fixed": {},
        "adapting": {"truth_plant": ADAPTING},
        "no_effect": {
            "design": replace(reference_synthetic_design(), held_out_conditions=TINY)
        },
    }
    return run_synthetic_validation(config(**changes[name]))


def failed_gates(result: SyntheticValidationResult) -> dict[str, set[str]]:
    """Return the failed gate names per quantity."""
    return {
        item.quantity: {gate.name for gate in item.gates if not gate.passed}
        for item in result.scorecard.quantities
    }


def mean_changes(result: SyntheticValidationResult, quantity: str) -> tuple[float, ...]:
    """Return the mean measured, model and regression change of a quantity."""
    units = [u for u in result.scorecard_inputs.units if u.quantity == quantity]
    return (
        statistics.fmean(u.measured.change for u in units),
        statistics.fmean(u.model_change for u in units),
        statistics.fmean(u.baseline_changes["kinematic_regression"] for u in units),
    )


def assert_recovers_every_change(result: SyntheticValidationResult) -> None:
    """Check the recovery tolerance on every manufactured outcome."""
    assert set(result.recovery) == set(MANUFACTURED_OUTCOMES)
    floors = {
        item.quantity: item.metrics.noise_floor
        for item in result.scorecard.quantities
        if item.metrics is not None
    }
    shares = {name: rms / floors[name] for name, rms in result.recovery.items()}
    beyond = {name: s for name, s in shares.items() if not s < RECOVERY_TOLERANCE}
    assert not beyond, f"error as a share of the noise floor: {shares}"


def test_fixed_hand_truth_passes_every_gate() -> None:
    result = scenario("fixed")
    assert result.scorecard.verdict == "passed"
    assert {q.quantity for q in result.scorecard.quantities} == set(
        MANUFACTURED_OUTCOMES
    )
    assert not any(failed_gates(result).values())
    require_software_rung_passed(result)
    assert_recovers_every_change(result)


@pytest.mark.parametrize(
    "seed",
    [
        *range(DEFAULT_REPLICATIONS),
        *(
            pytest.param(seed, marks=pytest.mark.slow)
            for seed in range(DEFAULT_REPLICATIONS, REPLICATIONS)
        ),
    ],
)
def test_the_effect_is_recovered_in_every_replication(seed: int) -> None:
    # Criterion 1 of #17181. The verdict is not asserted: the coverage gate has a
    # false-alarm rate, so a correct model does not pass it for every seed.
    design = reference_synthetic_design(seed)
    assert_recovers_every_change(run_synthetic_validation(config(design=design)))


def test_a_pass_supports_no_claim() -> None:
    scorecard = scenario("fixed").scorecard
    assert scorecard.tier_decision.tier == "experimental"
    assert not scorecard.tier_decision.eligible_for_promotion
    assert {claim.tier.value for claim in scorecard.supported_claims} == {
        "experimental"
    }
    text = render_scorecard_markdown(scorecard)
    assert "**Synthetic data.**" in text
    assert "supports no claim" in text


def test_fixed_hand_regression_knows_nothing_about_the_club() -> None:
    # The intercept is unpenalised, so over all subjects the regression's mean
    # change is its slope times the mean shift in hand speed, which is only sensor
    # noise here: 0.1 m/s over hundreds of shots times a slope near 5.
    measured, model, regression = mean_changes(scenario("fixed"), "club_speed")
    assert measured > 2.0
    assert model == pytest.approx(measured, abs=0.3)
    assert abs(regression) < 0.3


def test_adapting_truth_fails_and_shows_its_numbers() -> None:
    result = scenario("adapting")
    assert result.scorecard.verdict == "failed"
    assert {"accuracy", "interval_coverage"} <= failed_gates(result)["club_speed"]
    for item in result.scorecard.quantities:
        assert item.metrics is not None
        assert item.metrics.rmse > 0.0
    speed = result.scorecard.quantities[0].metrics
    assert speed is not None
    assert result.recovery["club_speed"] > 10.0 * speed.noise_floor
    # Launch angle does not depend on hand speed, so nothing is wrong with it.
    assert not failed_gates(result)["launch_angle"]
    with pytest.raises(ScoringRefusedError, match="club_speed failed accuracy"):
        require_software_rung_passed(result)


def test_adapting_truth_loses_to_both_baselines_on_club_speed() -> None:
    # The slowdown outweighs the longer lever, so the true change is negative.
    # The fixed-hand model predicts a gain, which is worse than predicting zero.
    # The regression sees the slower hands and gets the direction right.
    result = scenario("adapting")
    measured, model, regression = mean_changes(result, "club_speed")
    assert measured < 0.0 < model
    assert regression < 0.0
    assert abs(regression - measured) < abs(model - measured)
    assert failed_gates(result)["club_speed"] >= BASELINE_GATES


def test_without_a_real_effect_only_the_comparisons_with_zero_fail() -> None:
    result = scenario("no_effect")
    assert result.scorecard.verdict == "failed"
    # Twice no change is no change, so neither comparison can show an improvement.
    assert set().union(*failed_gates(result).values()) == {
        "beats_no_change",
        "beats_doubled_prediction",
    }
    # Length does not enter the launch angle, so model and baseline are both
    # exactly zero and a strict improvement is impossible for any seed.
    launch = next(
        q for q in result.scorecard.quantities if q.quantity == "launch_angle"
    )
    assert launch.gate("beats_no_change").measured == 0.0
    with pytest.raises(ScoringRefusedError, match="beats_no_change"):
        require_software_rung_passed(result)


def test_the_run_is_deterministic() -> None:
    reference = scenario("fixed")
    again = run_synthetic_validation(config())
    assert again.scorecard.digest() == reference.scorecard.digest()
    assert again.study_digest == reference.study_digest
    assert again.receipts == reference.receipts


def test_the_run_depends_on_the_study_seed() -> None:
    reference = scenario("fixed")
    other_study = run_synthetic_validation(config(design=reference_synthetic_design(1)))
    assert other_study.scorecard.digest() != reference.scorecard.digest()
    assert other_study.study_digest != reference.study_digest


def test_the_run_depends_on_the_prediction_seed() -> None:
    reference = scenario("fixed")
    other_draws = run_synthetic_validation(config(prediction_seed=1))
    assert other_draws.study_digest == reference.study_digest
    assert other_draws.receipts != reference.receipts


def test_receipts_and_scorecard_describe_the_same_run() -> None:
    result = scenario("fixed")
    design = reference_synthetic_design()
    assert set(result.receipts) == {
        (s, c) for s in design.subjects for c in design.held_out_conditions
    }
    assert result.scorecard.population == SYNTHETIC_POPULATION
    for receipt in result.receipts.values():
        assert receipt.interval_level == result.protocol.interval_level
        assert {claim.population for claim in receipt.claims} == {SYNTHETIC_POPULATION}
        assert receipt.noise_model is not None
        assert receipt.noise_model.shots_baseline == design.held_out_shots
        assert receipt.noise_model.repeatability_sd == design.noise_sd
    # One stream per subject, shared by that subject's interventions.
    assert len({r.seed for r in result.receipts.values()}) == len(design.subjects)
    assert {t.repeatability_source for t in result.protocol.thresholds} == {
        "synthetic_known"
    }


def test_the_reference_design_meets_the_registered_sample_sizes() -> None:
    design = reference_synthetic_design()
    rule = load_preregistration().rungs["synthetic"]
    clusters = len(design.subjects)
    assert clusters >= rule.min_clusters
    assert clusters * len(design.held_out_conditions) >= rule.min_units
    # No weights are supplied, so the fits rely on 30 degrees of freedom.
    assert reference_synthetic_config(load_preregistration()).calibration.noise_sd is (
        None
    )


def test_omitted_registered_quantities_are_recorded() -> None:
    preregistration = load_preregistration()
    result = scenario("fixed")
    record = result.restriction
    assert set(record.scored_quantities) == set(MANUFACTURED_OUTCOMES)
    assert set(record.omitted_quantities) == (
        set(preregistration.scored_quantities) - set(MANUFACTURED_OUTCOMES)
    )
    assert {*record.scored_quantities, *record.omitted_quantities} == set(
        preregistration.scored_quantities
    )
    assert record.source_digest == preregistration.body_digest()
    assert record.features == ("lead_hand_speed_at_impact",)
    for name in (*record.omitted_quantities, record.source_digest):
        assert name in record.note
    # The scorecard itself shows that it did not score the full document.
    assert result.scorecard.protocol_id.endswith("/synthetic-rung-view")
    assert result.scorecard.preregistration_digest != record.source_digest


def test_a_signed_document_gives_the_same_unsigned_view() -> None:
    body = load_preregistration().to_dict()
    # The owner decides the ceilings; without them nothing can be signed.
    body["paired_study"] = {
        **body["paired_study"],
        "max_noise_sd": dict.fromkeys(body["scored_quantities"], 0.5),
        "noise_ceiling_basis": dict(TYPED_BASIS),
    }
    draft = PreRegistration.from_dict(body)
    signed = PreRegistration.from_dict(
        signed_document(
            draft.to_dict(), signed_by="Rowan Achterberg", signed_on="2026-01-02"
        )
    )
    features = ("lead_hand_speed_at_impact",)
    view, record = restrict_preregistration(signed, MANUFACTURED_OUTCOMES, features)
    assert not view.is_signed
    assert (view, record) == restrict_preregistration(
        replace(draft), MANUFACTURED_OUTCOMES, features
    )
    tampered = replace(signed, interval_level=0.5)
    with pytest.raises(PreRegistrationError, match="changed after signing"):
        restrict_preregistration(tampered, MANUFACTURED_OUTCOMES, features)
    with pytest.raises(PreRegistrationError, match="no pre-registered quantity"):
        restrict_preregistration(draft, ("attack_angle",), features)


def test_a_scored_quantity_without_shots_is_refused() -> None:
    design = reference_synthetic_design()
    noise = {k: v for k, v in design.noise_sd.items() if k != "back_spin"}
    with pytest.raises(ContractError, match="back_spin"):
        run_synthetic_validation(config(design=replace(design, noise_sd=noise)))


@pytest.mark.parametrize("copied", ["baseline", "second_calibration"])
def test_a_held_out_condition_that_was_calibrated_is_refused(copied: str) -> None:
    second = {**REFERENCE_CONDITION, "head_mass_kg": 0.22}
    parameters = REFERENCE_CONDITION if copied == "baseline" else second
    design = replace(
        reference_synthetic_design(),
        calibration_conditions={"reference": REFERENCE_CONDITION, "second": second},
        held_out_conditions={"renamed": parameters},
    )
    with pytest.raises(ContractError, match="'renamed' equals calibration"):
        config(design=design)


@pytest.mark.parametrize("noise", [None, {"some_other_feature": 0.1}])
def test_a_design_without_registered_kinematics_is_refused(
    noise: dict[str, float] | None,
) -> None:
    design = replace(reference_synthetic_design(), kinematic_noise_sd=noise)
    with pytest.raises(ContractError, match="kinematic feature"):
        config(design=design)


def test_a_receipt_for_another_question_is_refused() -> None:
    result = scenario("fixed")
    chosen = config()
    study = generate_synthetic_study(chosen.truth_plant, chosen.design)
    first, *others = result.receipts
    other = next(key for key in others if key[1] != first[1])
    with pytest.raises(ScoringRefusedError, match="another intervention"):
        score_receipt(study, first, result.receipts[other], result.protocol, {})


def test_leak_drill_blocks_the_scorecard() -> None:
    inputs = scenario("fixed").scorecard_inputs
    first, *rest = inputs.units
    plan = inputs.split
    assert len(plan.calibration_ids) == 16
    renamed = replace(first.measured, unit_id=plan.calibration_ids[0])
    leaked = first.measured.cell_id
    # A calibration cell scored as if it had been held out, and a held-out cell
    # that the plan says was calibrated on.
    drills = [
        replace(inputs, units=(replace(first, measured=renamed), *rest)),
        replace(
            inputs,
            split=declared_split(
                (*plan.calibration_ids, leaked),
                [cell for cell in plan.held_out_ids if cell != leaked],
            ),
        ),
    ]
    for drill in drills:
        scorecard = build_scorecard(drill)
        assert scorecard.verdict == "blocked"
        assert scorecard.quantities == ()
        assert "split leak" in scorecard.blockers[0]
        with pytest.raises(ScoringRefusedError, match="split leak"):
            require_software_rung_passed(
                replace(scenario("fixed"), scorecard=scorecard)
            )


def test_receipts_at_another_interval_level_block_the_scorecard() -> None:
    inputs = scenario("fixed").scorecard_inputs
    other = replace(inputs.preregistration, interval_level=0.55)
    scorecard = build_scorecard(replace(inputs, preregistration=other))
    assert "another interval level" in scorecard.blockers[0]


def test_awkward_names_cannot_hide_a_leak() -> None:
    # If encoding made a cell and its measurements differ, the run would block.
    design = reference_synthetic_design()
    odd = replace(
        design,
        subjects={f"s:{k}->x": v for k, v in design.subjects.items()},
        calibration_conditions={"a:b": REFERENCE_CONDITION},
        baseline_condition_id="a:b",
    )
    result = run_synthetic_validation(config(design=odd))
    assert result.scorecard.blockers == ()
    split = result.scorecard_inputs.split
    calibration = result.scorecard_inputs.calibration
    assert {shot.cell_id for shot in calibration} == set(split.calibration_ids)


def test_open_prerequisites_block_without_numbers() -> None:
    class GatedPlant(ManufacturedPlant):
        required_prerequisites = ("UD-A-02",)

    entry = Prerequisite("UD-A-02", "Bad shaft", "open", None, None, (), "note")
    result = run_synthetic_validation(
        config(model_plant=GatedPlant(), prerequisites=(entry,))
    )
    assert result.scorecard.verdict == "blocked"
    assert result.scorecard.quantities == ()
    assert result.recovery == {}
    assert {r.status.value for r in result.receipts.values()} == {"blocked"}
    with pytest.raises(ScoringRefusedError, match="UD-A-02 is open"):
        require_software_rung_passed(result)


def test_a_unit_the_model_cannot_answer_is_not_dropped() -> None:
    class ShortClubPlant(ManufacturedPlant):
        def simulate(
            self, subject: Mapping[str, float], condition: Mapping[str, float]
        ) -> Mapping[str, float]:
            if condition["club_length_m"] > 1.24:
                raise ContractError("club too long for this plant")
            return super().simulate(subject, condition)

    with pytest.raises(ScoringRefusedError, match="club too long"):
        run_synthetic_validation(config(model_plant=ShortClubPlant()))
