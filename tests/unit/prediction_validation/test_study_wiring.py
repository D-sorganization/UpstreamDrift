"""Baseline, noise and magnitude rules of the paired rung (epic #17175, MPL-12).

Each test here failed before the rule it names was wired into the study. Every
study is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`; none of it is evidence about a golfer.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.prerequisites import plant_blockers
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scorecard import (
    build_scorecard,
    promote_receipt,
)
from src.shared.python.prediction_validation.sealing import (
    open_unblinding,
    record_seal,
    record_unblinding,
)
from src.shared.python.prediction_validation.study_records import StudyRecords
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    ScorecardVerdict,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    CONDITIONS,
    NOISE,
    QUANTITIES,
    FourQuantityPlant,
    forged_study,
    paired_inputs,
    rules,
)
from tests.unit.prediction_validation.scoring_fixtures import (
    HELD_OUT_SHAFTS,
    Z90,
    card,
    question,
    registration,
    scored,
)
from tests.unit.prediction_validation.scoring_fixtures import NOISE as CHANGE_NOISE
from tests.unit.prediction_validation.test_study_integrity import (
    assert_blocked,
    evidence,
    reseal,
)

pytestmark = pytest.mark.unit
#: The committed ledger refuses the manufactured plant; this replaces its mapping.
forged_ledger = pytest.mark.usefixtures("forged_plant_ledger")
REGRESSION = "kinematic_regression"


# --- Findings 3 and 7: the regression baseline ----------------------------------------


@forged_ledger
@pytest.mark.parametrize("stated", [-50.0, 0.0])
def test_a_regression_change_that_the_caller_states_is_refused(stated: float) -> None:
    units = tuple(
        replace(u, baseline_changes={**u.baseline_changes, REGRESSION: stated})
        for u in paired_inputs().units
    )
    assert_blocked(paired_inputs(units=units), "the units are not those")


def _slope(records: StudyRecords, quantity: str, ridge: float) -> float:
    """Return the ridge slope on hand speed, centred per golfer and shaft."""
    cells: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for item in records.measurements:
        if item.quantity == quantity:
            speed = records.kinematics[item.shot_id][HAND_SPEED_FEATURE]
            cells[item.subject_id, item.condition_id].append((speed, item.value))
    pairs = np.concatenate(
        [np.array(rows) - np.mean(rows, axis=0) for rows in cells.values()]
    )
    x, y = pairs[:, 0], pairs[:, 1]
    return float(x @ y / (x @ x + ridge * np.mean(x**2)))


@forged_ledger
def test_the_regression_change_is_the_difference_inside_the_block() -> None:
    given = evidence()
    held_out, plan = given.held_out, given.study.plan
    for unit in paired_inputs().units[:: len(QUANTITIES) + 1]:
        slope = _slope(given.study.calibration, unit.quantity, ridge=1.0)
        change = unit.measured
        (block,) = (b for b in plan.blocks if b.block_id == change.block_id)
        speeds = [
            statistics.fmean(
                held_out.kinematics[shot][HAND_SPEED_FEATURE]
                for shot in block.shot_ids(shaft)[: plan.scored_shots_per_shaft]
            )
            for shaft in (
                change.baseline_condition_id,
                change.intervention_condition_id,
            )
        ]
        expected = slope * (speeds[1] - speeds[0])
        assert unit.baseline_changes[REGRESSION] == pytest.approx(
            expected, rel=1e-6, abs=1e-9
        )


# --- Findings 8 and 13: the noise of a measured change ----------------------------------


def shifted(records: StudyRecords, size: float) -> StudyRecords:
    """Add one offset per block and quantity, which cancels in every change."""
    rng = np.random.default_rng(31)
    offsets: dict[tuple[str | None, str], float] = {}
    moved = []
    for item in records.measurements:
        key = (item.block_id, item.quantity)
        offsets.setdefault(key, size * NOISE[item.quantity] * rng.normal())
        moved.append(replace(item, value=item.value + offsets[key]))
    return replace(records, measurements=tuple(moved))


@forged_ledger
def test_offsets_between_blocks_do_not_loosen_the_noise(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    before = study.seal().receipts[0].noise_model
    study.change(calibration=shifted(study.inputs.calibration, 2.0))
    after = study.seal().receipts[0].noise_model
    assert before is not None and after is not None
    for name, noise in NOISE.items():
        assert after.repeatability_sd[name] == pytest.approx(
            before.repeatability_sd[name]
        )
        # Four standard errors of a standard deviation on 12 degrees of freedom.
        assert abs(after.repeatability_sd[name] / noise - 1) < 4 / math.sqrt(24)


@forged_ledger
def test_degrees_of_freedom_travel_with_the_noise() -> None:
    noise = evidence().receipts[0].noise_model
    assert noise is not None
    assert dict(noise.degrees_of_freedom or {}) == dict.fromkeys(QUANTITIES, 12)
    # A receipt that hides them claims a noise known exactly.
    units = tuple(
        replace(
            u,
            receipt=replace(
                u.receipt, noise_model=replace(noise, degrees_of_freedom=None)
            ),
        )
        for u in paired_inputs().units
    )
    assert_blocked(paired_inputs(units=units), "another noise model")


# --- Finding 6: the comparison with the doubled prediction --------------------------------


def test_a_tenth_of_a_small_effect_does_not_pass() -> None:
    # The true change is one noise SD and the model predicts a tenth of it.
    rng = np.random.default_rng(6)
    observed = CHANGE_NOISE * (1.0 + rng.normal(size=40))
    small = tuple(
        scored(
            f"u-{index}",
            float(value),
            0.1 * CHANGE_NOISE,
            cluster=f"block-{index % 8}",
            half_width=1.4 * Z90 * CHANGE_NOISE,
            standard_error=CHANGE_NOISE,
            block_id=f"block-{index % 8}",
            intervention_condition_id=HELD_OUT_SHAFTS[index // 8],
            receipt_changes={"intervention": question(HELD_OUT_SHAFTS[index // 8])},
        )
        for index, value in enumerate(observed)
    )
    scorecard = card(units=small)
    assert scorecard.verdict is ScorecardVerdict.FAILED
    failed = {g.name for g in scorecard.quantities[0].gates if not g.passed}
    assert failed == {"beats_doubled_prediction"}
    assert card().quantities[0].gate("beats_doubled_prediction").passed


# --- Finding 17: the promotion rule -------------------------------------------------------


def promoting(rule: str) -> PreRegistration:
    """Return the fixture document with another promotion rule, signed again."""
    document = rules().to_dict()
    document["gates"]["promotion_rule"] = rule
    signed = signed_document(
        document, signed_by="Rowan Achterberg", signed_on="2026-12-24"
    )
    return PreRegistration.from_dict(signed)


class WrongBallSpeed(FourQuantityPlant):
    """Truth whose ball speed alone does something the model does not know."""

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Add 5 m/s of ball speed on the held-out shafts."""
        outcomes = dict(super().simulate(subject, condition))
        if condition["club_length_m"] > 1.2:
            outcomes["ball_speed"] += 5.0
        return outcomes


@forged_ledger
@pytest.mark.parametrize("rule", ["all_quantities", "each_quantity"])
def test_the_promotion_rule_decides_what_one_failure_costs(
    tmp_path: Path, rule: str
) -> None:
    study = forged_study(
        tmp_path,
        truth=WrongBallSpeed(),
        model=FourQuantityPlant(),
        document=promoting(rule),
    )
    sealed = study.seal()
    result = study.score(sealed)
    scorecard = result.scorecard
    verdicts = {q.quantity: q.verdict.value for q in scorecard.quantities}
    assert verdicts == {**dict.fromkeys(QUANTITIES, "passed"), "ball_speed": "failed"}
    assert scorecard.verdict is ScorecardVerdict.FAILED
    tiers = {claim.quantity: claim.tier for claim in scorecard.supported_claims}
    if rule == "all_quantities":
        assert set(tiers.values()) == {ClaimTier.EXPERIMENTAL}
        assert scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL
        with pytest.raises(ScoringRefusedError, match="cannot promote"):
            promote_receipt(sealed.receipts[0], result.scorecard_inputs)
        return
    assert tiers.pop("ball_speed") is ClaimTier.EXPERIMENTAL
    assert set(tiers.values()) == {ClaimTier.VALIDATED}
    promoted = promote_receipt(sealed.receipts[0], result.scorecard_inputs)
    found = {claim.quantity: claim.tier for claim in promoted.claims}
    assert found == {**tiers, "ball_speed": ClaimTier.EXPERIMENTAL}


@pytest.mark.parametrize(
    ("rule", "family", "coherent"),
    [
        ("all_quantities", "bonferroni_across_quantities", True),
        ("all_quantities", "per_quantity", True),
        ("each_quantity", "bonferroni_across_quantities", True),
        ("each_quantity", "per_quantity", False),
    ],
)
def test_only_coherent_promotion_rules_are_accepted(
    rule: str, family: str, coherent: bool
) -> None:
    edits = {"gates__promotion_rule": rule, "gates__baseline_test_family": family}
    if coherent:
        assert registration(**edits).gates.promotion_rule == rule
        return
    with pytest.raises(PreRegistrationError, match="incoherent"):
        registration(**edits)


# --- Gaps of round one ----------------------------------------------------------------------


def test_the_committed_ledger_refuses_the_manufactured_plant() -> None:
    (reason,) = plant_blockers("manufactured-test-plant", ())
    assert "manufactured" in reason and "physical" in reason


class RustFlight(FourQuantityPlant):
    """Contains the Rust ball flight, declares nothing about it."""

    def stage_provenance(self) -> Any:
        """Name the flight stage of the outcome chain."""
        (first, *others) = super().stage_provenance()
        flight = "physics.ball_simulator.BallFlightSimulator"
        return (replace(first, model_id=flight), *others)


@forged_ledger
def test_a_stage_brings_its_findings_whoever_built_the_plant(tmp_path: Path) -> None:
    sealed = forged_study(tmp_path, model=RustFlight()).seal()
    assert sealed.manifest is None
    assert any("UD-A-10" in reason for reason in sealed.blockers)


@forged_ledger
def test_a_club_that_is_not_the_bench_shaft_is_not_sealed(tmp_path: Path) -> None:
    long_club = {**CONDITIONS["long"], "club_length_m": 3.0}
    with pytest.raises(ContractError, match="bench record"):
        forged_study(tmp_path).seal(conditions={**CONDITIONS, "long": long_club})


def moved(receipt: PredictionReceipt, share: float) -> PredictionReceipt:
    """Move the first predicted change by a share of its interval's width."""
    (first, *others) = receipt.changes
    assert first.predictive_interval is not None
    low, high = first.predictive_interval
    step = share * (high - low)
    change = replace(
        first, predicted_value=first.predicted_value + step, change=first.change + step
    )
    return replace(receipt, changes=(change, *others))


@forged_ledger
@pytest.mark.parametrize(("share", "accepted"), [(1e-9, True), (1e-3, False)])
def test_predictions_are_compared_within_a_negligible_tolerance(
    tmp_path: Path, share: float, accepted: bool
) -> None:
    given = evidence()
    receipts = tuple(moved(item, share) for item in given.receipts)
    manifest = reseal(receipt_digests=tuple(item.digest() for item in receipts))
    record_seal(tmp_path, given.study.seal_entry(manifest.manifest_digest))
    open_unblinding(tmp_path, manifest, given.study.data_manifest.export_digests)
    held_out = given.held_out
    record = record_unblinding(tmp_path, manifest, held_out.digest(), held_out.sources)
    new = {o.digest(): n for o, n in zip(given.receipts, receipts, strict=True)}
    inputs = paired_inputs(
        units=tuple(
            replace(u, receipt=new[u.receipt.digest()]) for u in paired_inputs().units
        ),
        evidence=evidence(manifest=manifest, receipts=receipts, directory=tmp_path),
        unblinding=record,
    )
    if accepted:
        assert build_scorecard(inputs).verdict is ScorecardVerdict.PASSED
    else:
        assert_blocked(inputs, "not what the plant predicts")


def test_the_retired_noise_rule_is_refused_with_its_reason() -> None:
    with pytest.raises(PreRegistrationError, match="between blocks.*cancel"):
        registration(paired_study__noise_rule="same_shaft_repeat_blocks")
