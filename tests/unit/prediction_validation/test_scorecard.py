"""Scorecard gates, blocked paths, tier decision and promotion (epic #17175).

All units are synthetic and seeded, so each scenario has one fixed outcome.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.prerequisites import Prerequisite
from src.shared.python.prediction_validation.receipt import NoiseModel
from src.shared.python.prediction_validation.schema_validation import (
    load_schema,
    validate_document,
)
from src.shared.python.prediction_validation.scorecard import (
    GateResult,
    Scorecard,
    decide_tier,
    promote_receipt,
)
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.split import build_split, declared_split
from src.shared.python.prediction_validation.vocabulary import (
    SYNTHETIC_DATASET_ID,
    ClaimTier,
    EvidenceRung,
    ScorecardVerdict,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    NOISE,
    POPULATION,
    SPLIT,
    Z90,
    FixturePlant,
    calibration,
    card,
    inputs,
    receipt,
    registration,
    registration_document,
    study_plan,
    synthetic,
    unblinding,
    units,
)
from tests.unit.prediction_validation.test_claim_record import claim
from tests.unit.prediction_validation.test_intervention import spec
from tests.unit.prediction_validation.test_receipt import blocked_receipt, predicted

pytestmark = pytest.mark.unit

SCHEMA = "prediction-scorecard-v1"


def failed_gates(scorecard: Scorecard) -> set[str]:
    """Return the failed gates of the only quantity."""
    (result,) = scorecard.quantities
    return {gate.name for gate in result.gates if not gate.passed}


def numbers(node: object) -> Iterator[object]:
    """Yield every JSON number in a document."""
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from numbers(item)
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield node


def test_right_model_passes_every_gate() -> None:
    scorecard = card()
    assert failed_gates(scorecard) == set()
    assert {gate.name for gate in scorecard.quantities[0].gates} == {
        "min_units",
        "min_clusters",
        "min_yield",
        "accuracy",
        "beats_no_change",
        "beats_kinematic_regression",
        "interval_coverage",
        "interval_sharpness",
    }
    assert scorecard.verdict is ScorecardVerdict.PASSED
    (supported,) = scorecard.supported_claims
    assert supported.tier is ClaimTier.VALIDATED
    assert supported.tolerance == pytest.approx(1.5 * NOISE)
    assert supported.tolerance_unit == "m/s"
    assert supported.population == POPULATION
    assert supported.evidence_reference is not None
    for part in (
        scorecard.data_digest,
        scorecard.protocol_digest,
        "manufactured:1",
    ):
        assert part in supported.evidence_reference
    assert scorecard.digest() not in supported.evidence_reference


def test_biased_model_fails_and_keeps_its_numbers() -> None:
    scorecard = card(units=units(offset=1.0))
    assert {"accuracy", "interval_coverage"} <= failed_gates(scorecard)
    assert scorecard.verdict is ScorecardVerdict.FAILED
    metrics = scorecard.quantities[0].metrics
    assert metrics is not None
    # The mean noise of 40 units has standard deviation 0.035.
    assert metrics.bias == pytest.approx(1.0, abs=0.2)
    assert metrics.rmse > 0.8
    assert scorecard.supported_claims[0].tier is ClaimTier.EXPERIMENTAL
    assert scorecard.supported_claims[0].tolerance is None


def test_model_equal_to_no_change_fails_that_gate() -> None:
    scorecard = card(units=units(model_scale=0.0, regression_scale=-1.0))
    assert "beats_no_change" in failed_gates(scorecard)
    # Equal errors give a bound of exactly zero, which is not above zero.
    assert scorecard.quantities[0].gate("beats_no_change").measured == 0.0
    assert "beats_kinematic_regression" not in failed_gates(scorecard)


def test_model_beaten_by_the_regression_fails_that_gate() -> None:
    scorecard = card(units=units(model_scale=0.8, regression_scale=1.0))
    assert "beats_kinematic_regression" in failed_gates(scorecard)
    assert "beats_no_change" not in failed_gates(scorecard)


@pytest.mark.parametrize(
    ("sample", "failed"),
    [
        ({"n_units": 19}, {"min_units"}),
        ({"n_units": 20, "n_clusters": 4}, {"min_clusters"}),
        ({"n_units": 3, "n_clusters": 1}, {"min_units", "min_clusters"}),
    ],
)
def test_insufficient_data_reports_counts_only(
    sample: dict[str, int], failed: set[str]
) -> None:
    scorecard = card(units=units(**sample))
    (result,) = scorecard.quantities
    assert scorecard.verdict is ScorecardVerdict.INSUFFICIENT_DATA
    assert result.n_units == sample.get("n_units", 40)
    assert result.n_clusters == sample.get("n_clusters", 8)
    assert {gate.name for gate in result.gates} == {
        "min_units",
        "min_clusters",
        "min_yield",
    }
    assert failed_gates(scorecard) == failed
    assert result.metrics is None
    assert scorecard.supported_claims[0].tier is ClaimTier.EXPERIMENTAL
    validate_document(SCHEMA, scorecard.to_dict())


def test_unmeasured_quantity_prevents_a_pass() -> None:
    scorecard = card(
        preregistration=registration(("club_speed", "ball_speed")),
        calibration=(*calibration(), *calibration(quantity="ball_speed")),
    )
    assert [r.verdict.value for r in scorecard.quantities] == [
        "passed",
        "insufficient_data",
    ]
    assert scorecard.verdict is ScorecardVerdict.FAILED
    assert {c.tier for c in scorecard.supported_claims} == {ClaimTier.EXPERIMENTAL}


BASE = units()


def first(**changes: Any) -> tuple[ScoredUnit, ...]:
    """Return the passing units with ``changes`` to the first one."""
    return (replace(BASE[0], **changes), *BASE[1:])


def first_measured(**changes: Any) -> tuple[ScoredUnit, ...]:
    """Return the passing units with ``changes`` to the first measurement."""
    return first(measured=replace(BASE[0].measured, **changes))


BLOCKED: dict[str, tuple[dict[str, Any], str]] = {
    "unsigned paired study": (
        {"preregistration": registration(signed=False)},
        "not signed",
    ),
    "unsigned open data": (
        {"preregistration": registration(signed=False), "evidence_rung": "open_data"},
        "not signed",
    ),
    "untracked prerequisite": ({"plant": FixturePlant("GF-01")}, "GF-01"),
    "further blocker": ({"further_blockers": ("no club track",)}, "no club track"),
    "calibration role": (
        {"units": first_measured(split_role="calibration")},
        "not held out: club_speed-0",
    ),
    "calibrated condition": (
        {
            "units": first_measured(
                baseline_condition_id="other", intervention_condition_id="stiff"
            )
        },
        "leak.*club_speed-0",
    ),
    "calibrated unit id": ({"units": first_measured(unit_id="S1:stiff")}, "leak"),
    "condition outside the plan": (
        {"units": first_measured(intervention_condition_id="soft")},
        "outside the held-out set",
    ),
    "unpinned split": (
        {"split": declared_split(["S1:stiff"], ["S1:regular", "S1:soft"])},
        "not the one the pre-registration pins",
    ),
    "split without a pin": (
        {"preregistration": registration(rungs__paired_study__split_digest=None)},
        "does not pin",
    ),
    "synthetic units": (
        {"units": units(dataset_id=SYNTHETIC_DATASET_ID)},
        "synthetic data on the paired_study rung",
    ),
    "synthetic calibration": (
        {"calibration": calibration(SYNTHETIC_DATASET_ID)},
        "synthetic data on the paired_study rung",
    ),
    "measured units on the synthetic rung": (
        synthetic(units=BASE),
        "measured data on the synthetic rung",
    ),
    "foreign quantity": ({"units": units(quantity="ball_speed")}, "outside"),
    "missing baseline": (
        {"units": first(baseline_changes={"no_change": 0.0})},
        "baselines",
    ),
    "extra baseline": (
        {"units": first(baseline_changes={**BASE[0].baseline_changes, "extra": 1.0})},
        "baselines",
    ),
    "another interval level": (
        {"units": units(receipt_changes={"interval_level": 0.8})},
        "another interval level",
    ),
    "another plant": (
        {"units": units(receipt_changes={"plant_version": "2"})},
        "another plant",
    ),
    "another population": ({"population": "everyone"}, "another population"),
    "no units": ({"units": ()}, "no held-out units"),
    "repeated unit": ({"units": (*BASE, BASE[0])}, "more than once"),
    "measurement repeated in another block": (
        {"units": (*BASE, replace(BASE[0], cluster_id="block-9"))},
        "more than once",
    ),
}


@pytest.mark.parametrize("name", BLOCKED)
def test_blocked_scorecard_carries_reasons_and_no_number(name: str) -> None:
    changes, reason = BLOCKED[name]
    scorecard = card(**changes)
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    assert any(re.search(reason, item) for item in scorecard.blockers)
    assert scorecard.quantities == () and scorecard.supported_claims == ()
    assert not scorecard.tier_decision.eligible_for_promotion
    document = scorecard.to_dict()
    assert list(numbers(document)) == []
    validate_document(SCHEMA, document)


def test_all_blockers_are_reported_together() -> None:
    scorecard = card(
        preregistration=registration(signed=False),
        units=(),
        plant=FixturePlant("P1", "P2"),
    )
    assert len(scorecard.blockers) == 4


def test_unsigned_synthetic_run_is_scored_but_never_promoted() -> None:
    for signed in (False, True):
        scorecard = card(**synthetic(preregistration=registration(signed=signed)))
        assert scorecard.verdict is ScorecardVerdict.PASSED
        assert scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL
        assert "synthetic" in scorecard.tier_decision.reasons[0]
        assert scorecard.supported_claims[0].tier is ClaimTier.EXPERIMENTAL
        validate_document(SCHEMA, scorecard.to_dict())


@pytest.mark.parametrize(
    ("rung", "signed", "prerequisites", "verdict"),
    itertools.product(EvidenceRung, (True, False), ((), ("P1",)), ScorecardVerdict),
)
def test_tier_decision_truth_table(
    rung: EvidenceRung,
    signed: bool,
    prerequisites: tuple[str, ...],
    verdict: ScorecardVerdict,
) -> None:
    decision = decide_tier(
        evidence_rung=rung,
        signed=signed,
        open_prerequisites=prerequisites,
        verdict=verdict,
    )
    defects = [
        rung is not EvidenceRung.PAIRED_STUDY,
        not signed,
        bool(prerequisites),
        verdict is not ScorecardVerdict.PASSED,
    ]
    assert len(decision.reasons) == sum(defects)
    assert decision.eligible_for_promotion is not any(defects)
    assert decision.tier.value == ("experimental" if any(defects) else "validated")


@pytest.mark.parametrize(
    "build",
    [card, lambda: card(units=units(offset=1.0)), lambda: card(units=())],
    ids=["passed", "failed", "blocked"],
)
def test_round_trip_and_schema(build: Any) -> None:
    scorecard = build()
    document = json.loads(json.dumps(scorecard.to_dict()))
    validate_document(SCHEMA, document)
    restored = Scorecard.from_dict(document)
    assert restored == scorecard
    assert restored.digest() == scorecard.digest()


def test_result_is_independent_of_unit_order() -> None:
    assert card(units=BASE[::-1]).digest() == card().digest()


def test_schema_is_valid_draft_2020_12() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = load_schema(SCHEMA)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"].endswith(f"/{SCHEMA}.json")


def test_blocked_document_with_a_metric_is_refused() -> None:
    document = card(units=()).to_dict()
    scored_document = card(units=units(offset=1.0)).to_dict()
    for name in ("quantities", "supported_claims"):
        forged = document | {name: scored_document[name]}
        with pytest.raises(ContractError, match=name):
            validate_document(SCHEMA, forged)
        with pytest.raises(ContractError):
            Scorecard.from_dict(forged)
    with pytest.raises(ContractError):
        validate_document(SCHEMA, document | {"rmse": 0.1})


def _forge(scorecard: Scorecard, *path: Any, value: Any) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(json.dumps(scorecard.to_dict()))
    node: Any = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return document


@pytest.mark.parametrize(
    ("offset", "path", "value"),
    [
        (0.0, ("blockers",), ["late reason"]),
        (0.0, ("open_prerequisites",), ["P1"]),
        (0.0, ("signed",), False),
        (0.0, ("evidence_rung",), "synthetic"),
        (0.0, ("quantities",), []),
        (0.0, ("supported_claims",), []),
        (0.0, ("supported_claims", 0, "tolerance"), 9.0),
        (1.0, ("verdict",), "passed"),
        (1.0, ("quantities", 0, "verdict"), "passed"),
        (1.0, ("quantities", 0, "metrics"), None),
        (1.0, ("quantities", 0, "gates", 3, "passed"), True),
        (1.0, ("tier_decision",), None),
        (0.0, ("dataset_ids",), ["synthetic"]),
        (0.0, ("dataset_ids",), []),
        (0.0, ("intervention_digests",), []),
        (0.0, ("quantities", 0, "n_units"), 0),
        (0.0, ("quantities", 0, "n_clusters"), 9),
        (0.0, ("quantities", 0, "gates", 3, "measured"), 0.1),
        (0.0, ("quantities", 0, "metrics", "rmse"), 5.0),
        (0.0, ("quantities", 0, "metrics", "noise_floor"), 5.0),
        (0.0, ("quantities", 0, "metrics", "interval_sharpness"), 2.0),
        (0.0, ("quantities", 0, "metrics", "coverage", "n_covered"), 39),
        (0.0, ("quantities", 0, "metrics", "comparisons", 0, "skill"), 0.999),
    ],
)
def test_forged_scorecards_are_refused(
    offset: float, path: tuple[Any, ...], value: Any
) -> None:
    if path == ("tier_decision",):
        value = card().tier_decision.to_dict()
    document = _forge(card(units=units(offset=offset)), *path, value=value)
    with pytest.raises(ContractError):
        Scorecard.from_dict(document)


def test_gate_refuses_unknown_names_and_malformed_thresholds() -> None:
    for name in ("speed", "beats_"):
        with pytest.raises(ContractError):
            GateResult.judge(name, 1.0, 2.0, "units", "rule")
    with pytest.raises(ContractError):
        GateResult("accuracy", (0.0, 1.0), 0.5, True, "m/s", "rule")
    with pytest.raises(ContractError):
        GateResult("interval_coverage", 1.0, 0.5, True, "units", "rule")


def test_a_forged_pass_over_failing_metrics_is_refused() -> None:
    # Review finding 2: the gates of a pass pasted over the metrics of a failure.
    failing = card(units=units(offset=5.0)).to_dict()
    passing = card().to_dict()
    passing["quantities"][0]["metrics"] = failing["quantities"][0]["metrics"]
    with pytest.raises(ContractError, match="contradicts the metrics"):
        Scorecard.from_dict(json.loads(json.dumps(passing)))


@pytest.mark.parametrize(
    "changes",
    [
        {"population": " "},
        {"units": ("unit",)},
        {"calibration": ("shot",)},
        {"preregistration": None},
        {"split": SPLIT.split_digest},
        {"plant": "manufactured"},
        {"evidence_rung": "lab"},
        {"further_blockers": "one"},
    ],
)
def test_inputs_refuse_malformed_fields(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        inputs(**changes)


def test_only_a_verified_pin_counts_as_signed() -> None:
    # Review finding 3: the caller used to state that the protocol was signed.
    tampered = replace(registration(), interval_level=0.5)
    with pytest.raises(PreRegistrationError, match="body changed"):
        card(preregistration=tampered)
    assert not card(preregistration=registration(signed=False)).signed


def test_known_noise_belongs_to_the_synthetic_rung() -> None:
    # It sets the accuracy threshold, so a caller could buy a pass with it.
    generous = {"club_speed": 50.0}
    for rung in ("open_data", "paired_study"):
        with pytest.raises(PreRegistrationError, match="known noise"):
            card(known_noise=generous, evidence_rung=rung)
    with pytest.raises(PreRegistrationError, match="known noise"):
        card(**synthetic(known_noise=None))


def test_the_threshold_follows_the_calibration_spread() -> None:
    wide = tuple(
        replace(shot, value=45.0 + 2.0 * (shot.value - 45.0)) for shot in calibration()
    )
    model = NoiseModel(10, 10, {"club_speed": 1.0})
    matching = units(receipt_changes={"noise_model": model})
    limits = [
        scorecard.quantities[0].gate("accuracy").threshold
        for scorecard in (card(), card(calibration=wide, units=matching))
    ]
    assert limits == pytest.approx([1.5 * NOISE, 3.0 * NOISE])


@pytest.mark.parametrize(
    "changes",
    [{"split_role": "held_out"}, {"condition_id": "regular"}, {"subject_id": "S2"}],
)
def test_calibration_outside_the_plan_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(SplitLeakError):
        card(calibration=calibration(**changes))


def test_another_ledger_cannot_clear_a_measured_rung() -> None:
    entry = Prerequisite("GF-01", "Gap", "resolved", "#1", "ab" * 20, ("t",), "ok")
    gated: dict[str, Any] = {
        "plant": FixturePlant("GF-01"),
        "prerequisites": (entry,),
    }
    assert "GF-01 is not tracked" in card(**gated).blockers[0]
    assert card(**synthetic(**gated)).verdict is ScorecardVerdict.PASSED
    gated["prerequisites"] = (replace(entry, status="open"),)
    assert "GF-01 is open" in card(**synthetic(**gated)).blockers[0]


def _hash_split_inputs() -> dict[str, Any]:
    """Return a scorable run whose split is a seeded hash over single shots."""
    shots = [f"shot-{i}" for i in range(10)]
    plan = build_split(
        {"S1": shots}, held_out_fraction=0.3, seed=7, mode="within_subject"
    )
    return {
        "preregistration": registration(
            rungs__open_data__split_mode="within_subject",
            rungs__open_data__split_digest=None,
        ),
        "evidence_rung": "open_data",
        "split": plan,
        "unit_ids_by_subject": {"S1": shots},
        "calibration": _shots_named(plan.calibration_ids),
        "units": tuple(
            replace(unit, measured=replace(unit.measured, unit_id=shot))
            for unit, shot in zip(BASE, plan.held_out_ids, strict=False)
        ),
    }


def _shots_named(names: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(
        replace(shot, measurement_id=f"{name}#club_speed")
        for shot, name in zip(calibration(), names, strict=False)
    )


def test_a_hash_split_is_rebuilt() -> None:
    good = _hash_split_inputs()
    assert card(**good).blockers == ()
    plan = good["split"]
    moved = replace(
        plan,
        calibration_ids=(*plan.calibration_ids[1:], plan.held_out_ids[0]),
        held_out_ids=(*plan.held_out_ids[1:], plan.calibration_ids[0]),
    )
    swapped = {"split": moved, "calibration": _shots_named(moved.calibration_ids)}
    drills: tuple[tuple[dict[str, Any], str], ...] = (
        ({"unit_ids_by_subject": None}, "unverified"),
        ({"split": replace(plan, seed=8)}, "settings differ"),
        (swapped, "cannot be rebuilt"),
        ({"preregistration": registration()}, "the split is within_subject"),
    )
    for changes, reason in drills:
        blockers = card(**(good | changes)).blockers
        assert any(reason in item for item in blockers), blockers


def test_subject_rule_refuses_blocks_as_clusters() -> None:
    # Review finding 9: forty swings of one subject counted as eight clusters.
    rules = registration(rungs__paired_study__cluster="subject")
    scorecard = card(preregistration=rules)
    assert any("cluster is not their subject" in b for b in scorecard.blockers)


def test_over_wide_intervals_fail_at_the_minimum_sample() -> None:
    # Review finding 8: at 20 units the coverage band reaches 20, so an interval
    # that covers everything passed. The width gate rejects it.
    wide = card(units=units(n_units=20, half_width=10 * Z90 * NOISE))
    assert failed_gates(wide) == {"interval_sharpness"}
    gate = wide.quantities[0].gate("interval_sharpness")
    assert gate.measured == pytest.approx(10.0, rel=1e-3)


def test_equal_rules_share_a_digest_and_other_rules_change_the_reference() -> None:
    # Review finding 16.
    respelled = registration_document()
    respelled["kinematic_regression"]["ridge_lambda"] = 1
    digests = {
        card(
            **synthetic(preregistration=rules, known_noise={"club_speed": noise})
        ).protocol_digest
        for rules in (
            registration(signed=False),
            PreRegistration.from_dict(respelled),
        )
        for noise in (1, 1.0)
    }
    assert len(digests) == 1
    stricter = card(preregistration=registration(gates__max_interval_width_ratio=2.0))
    assert stricter.data_digest == card().data_digest
    assert stricter.evidence_reference != card().evidence_reference


def test_the_scorecard_names_what_it_scored() -> None:
    scorecard = card()
    assert scorecard.dataset_ids == ("fixture_study",)
    assert len(scorecard.intervention_digests) == 5
    assert spec().digest() in scorecard.intervention_digests


def covered_receipt(**changes: Any) -> Any:
    """Return a new receipt for the scored intervention."""
    return receipt(0.5, (0.0, 1.0), **changes)


def test_eligible_evidence_promotes_a_covered_receipt() -> None:
    original, scorecard = covered_receipt(), card()
    promoted = promote_receipt(original, inputs())
    assert promoted.claims == scorecard.supported_claims
    assert promoted.promotion is not None
    assert promoted.promotion.scorecard_digest == scorecard.digest()
    assert promoted.changes == original.changes
    assert original.claims[0].tier is ClaimTier.EXPERIMENTAL


@pytest.mark.parametrize(
    "changes",
    [
        {"units": units(offset=1.0)},
        {"units": ()},
        {"units": units(n_units=5)},
        # Review finding 1: generated numbers under the promoting rung.
        {"units": units(dataset_id=SYNTHETIC_DATASET_ID)},
        {"plant": FixturePlant("P1")},
        {"preregistration": registration(signed=False)},
        synthetic(),
        {"evidence_rung": "open_data"},
    ],
)
def test_ineligible_evidence_promotes_nothing(changes: dict[str, Any]) -> None:
    with pytest.raises(ScoringRefusedError, match="cannot promote"):
        promote_receipt(covered_receipt(), inputs(**changes))


def test_a_loaded_scorecard_cannot_promote() -> None:
    loaded: Any = Scorecard.from_dict(json.loads(json.dumps(card().to_dict())))
    with pytest.raises(ContractError, match="ScorecardInputs"):
        promote_receipt(covered_receipt(), loaded)


def test_uncovered_receipts_are_not_promoted() -> None:
    refused = {
        "blocked receipt": blocked_receipt(),
        # Review finding 4: a prediction for a change nobody measured.
        "'ball-swap' was not scored": predicted(
            intervention=spec(intervention_id="ball-swap", kind="ball_swap")
        ),
        "is from plant": covered_receipt(plant_id="other"),
        "'2'": covered_receipt(plant_version="2"),
        "covers": covered_receipt(claims=(claim(population="everyone"),)),
        "ball_speed": receipt(0.5, (0.0, 1.0), "ball_speed"),
    }
    for reason, item in refused.items():
        with pytest.raises(ScoringRefusedError, match=re.escape(reason)):
            promote_receipt(item, inputs())


@pytest.mark.parametrize(
    "model",
    [
        NoiseModel(10, 10, {"club_speed": 5.0}),
        NoiseModel(5, 10, {"club_speed": 0.5}),
        NoiseModel(10, 11, {"club_speed": 0.5}),
    ],
    ids=["more noise", "fewer reference shots", "more held-out shots"],
)
def test_a_receipt_with_an_unregistered_noise_model_is_refused(model: Any) -> None:
    scorecard = card(units=units(receipt_changes={"noise_model": model}))
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    assert any("another noise model" in item for item in scorecard.blockers)


def test_a_low_yield_is_insufficient_data_however_good_the_rest() -> None:
    # Forty planned targets; the 24 that remain would pass every other gate.
    rules = registration(gates__min_yield=0.8)
    few = card(preregistration=rules, units=units(n_units=24))
    assert few.verdict is ScorecardVerdict.INSUFFICIENT_DATA
    assert failed_gates(few) == {"min_yield"}
    assert few.quantities[0].n_planned == 40
    assert few.quantities[0].gate("min_yield").measured == pytest.approx(0.6)
    assert few.quantities[0].metrics is None
    validate_document(SCHEMA, few.to_dict())
    assert card(preregistration=rules).verdict is ScorecardVerdict.PASSED


def test_the_yield_is_judged_only_against_a_plan() -> None:
    result = card(**synthetic()).quantities[0]
    assert result.n_planned is None
    assert "min_yield" not in {gate.name for gate in result.gates}
    document = card().to_dict()
    document["quantities"][0]["n_planned"] = None
    with pytest.raises(ContractError):
        Scorecard.from_dict(json.loads(json.dumps(document)))


def test_bonferroni_raises_the_confidence_of_every_baseline_test() -> None:
    names = ("club_speed", "ball_speed")
    shots = (*calibration(), *calibration(quantity="ball_speed"))
    both = (*units(), *units(quantity="ball_speed"))
    found = []
    for family in ("per_quantity", "bonferroni_across_quantities"):
        rules = registration(names, gates__baseline_test_family=family)
        scorecard = card(preregistration=rules, calibration=shots, units=both)
        metrics = scorecard.quantities[0].metrics
        assert metrics is not None
        found += {c.mse_reduction.confidence for c in metrics.comparisons}
    assert found == pytest.approx([0.95, 0.975])


def test_exploratory_evidence_is_scored_but_never_promotes() -> None:
    entry = unblinding(registration(), evidence_use="exploratory")
    scorecard = card(unblinding=entry)
    assert scorecard.verdict is ScorecardVerdict.PASSED
    assert scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL
    assert "exploratory" in scorecard.promotion_limits[0]
    assert Scorecard.from_dict(json.loads(json.dumps(scorecard.to_dict()))) == scorecard
    with pytest.raises(ScoringRefusedError, match="exploratory"):
        promote_receipt(covered_receipt(), inputs(unblinding=entry))
    hidden = scorecard.to_dict() | {"promotion_limits": []}
    with pytest.raises(ContractError):
        Scorecard.from_dict(json.loads(json.dumps(hidden)))


def test_unblinding_without_a_seal_cannot_promote() -> None:
    # Review B1 (PR #17201): a confirmatory record naming no seal must not
    # yield a validated claim through the direct scoring path.
    entry = unblinding(registration(), manifest_digest="99" * 32)
    scorecard = card(unblinding=entry)
    assert scorecard.verdict is not ScorecardVerdict.PASSED
    assert any("seal" in blocker for blocker in scorecard.blockers)
    assert not scorecard.tier_decision.eligible_for_promotion
    with pytest.raises(ScoringRefusedError, match="seal"):
        promote_receipt(covered_receipt(), inputs(unblinding=entry))


def test_unblinding_for_another_study_cannot_promote() -> None:
    entry = unblinding(registration(), study_id="another-study")
    scorecard = card(unblinding=entry)
    assert scorecard.verdict is not ScorecardVerdict.PASSED
    assert any("seal" in blocker for blocker in scorecard.blockers)


def test_receipt_that_was_not_sealed_cannot_promote() -> None:
    from src.shared.python.prediction_validation.sealing import SealedPredictions

    rules = registration()
    sealed = SealedPredictions.seal(
        study_id="fixture-study",
        plan_digest=study_plan(rules).body_digest(),
        preregistration_digest=rules.body_digest(),
        software_rung_digest="33" * 32,
        data_manifest_digest="44" * 32,
        calibration_digest="55" * 32,
        receipt_digests=tuple(sorted({u.receipt.digest() for u in units()})),
        prior_unblinding_digest=None,
    )
    entry = unblinding(rules, manifest_digest=sealed.manifest_digest)
    scorecard = card(units=units(offset=1.0), unblinding=entry, seal=sealed)
    assert any("not the sealed" in blocker for blocker in scorecard.blockers)


@pytest.mark.parametrize("bogus", [True, 1.5, "seal", float("nan")])
def test_seal_must_be_a_sealed_predictions_record(bogus: object) -> None:
    with pytest.raises(ContractError, match="seal"):
        inputs(seal=bogus)


def test_a_shaft_without_a_scored_unit_prevents_promotion() -> None:
    # The claim would name five shafts, one of which nobody scored.
    scorecard = card(units=units(n_units=32))
    assert scorecard.verdict is ScorecardVerdict.PASSED
    assert "S1 on shaft-5" in scorecard.promotion_limits[0]
    assert not scorecard.tier_decision.eligible_for_promotion


def test_the_paired_rung_needs_a_plan_and_a_log_entry() -> None:
    for name in ("plan", "unblinding", "seal"):
        with pytest.raises(ContractError, match="needs a study plan"):
            inputs(**{name: None})
    with pytest.raises(ContractError, match="paired rung only"):
        inputs(**synthetic(plan=study_plan(registration())))


STUDY_BLOCKED: dict[str, tuple[dict[str, Any], str]] = {
    "plan of another document": (
        {"plan": study_plan(registration(gates__min_yield=0.5))},
        "cites another pre-registration",
    ),
    "log entry of another document": (
        {"unblinding": unblinding(registration(gates__min_yield=0.5))},
        "belongs to another plan",
    ),
    "block outside the plan": (
        {"units": first(measured=replace(BASE[0].measured, block_id="block-99"))},
        "does not have",
    ),
    "cluster stated by the caller": (
        {"units": first(cluster_id="block-99")},
        "cluster is not the block",
    ),
    "target scored twice": (
        {
            "units": first(
                measured=replace(BASE[1].measured, unit_id="again"),
                cluster_id="block-1",
            )
        },
        "scored twice",
    ),
}


@pytest.mark.parametrize("name", STUDY_BLOCKED)
def test_units_that_do_not_follow_the_plan_block_scoring(name: str) -> None:
    changes, reason = STUDY_BLOCKED[name]
    scorecard = card(**changes)
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    assert any(reason in item for item in scorecard.blockers), scorecard.blockers
