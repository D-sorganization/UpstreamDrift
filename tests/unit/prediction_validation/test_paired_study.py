"""Two-phase driver of the paired study (epic #17175, MPL-12).

Every study here is generated. Tests that need the paired-study rung to run to
the end use :mod:`paired_study_fixtures`, which forges measured provenance.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from src.shared.python.prediction_validation import paired_study, study_predictions
from src.shared.python.prediction_validation.bench_record import ShaftBenchRecord
from src.shared.python.prediction_validation.comparability import ExclusionCode
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    PreRegistrationError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.paired_study import SealingResult
from src.shared.python.prediction_validation.paired_units import comparable_pairs
from src.shared.python.prediction_validation.scorecard import promote_receipt
from src.shared.python.prediction_validation.sealing import (
    UNBLINDING_LOG_NAME,
    EvidenceUse,
    SealedPredictions,
    read_unblinding_log,
    record_seal,
)
from src.shared.python.prediction_validation.study_evidence import (
    calibration_measurements,
)
from src.shared.python.prediction_validation.study_records import (
    RelocatedVisit,
    ShotExclusion,
    check_study_records,
)
from src.shared.python.prediction_validation.vocabulary import (
    SYNTHETIC_DATASET_ID,
    ClaimTier,
    PredictionStatus,
    ScorecardVerdict,
    SplitRole,
)

from tests.unit.prediction_validation.paired_study_fixtures import (
    BENCH,
    CONDITIONS,
    EXPORT,
    QUANTITIES,
    RANGES,
    SETTINGS,
    SHAFTS,
    ForgedStudy,
    forged_bench,
    forged_study,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.study_fixtures import sign_plan
from tests.unit.prediction_validation.test_bench_record import (
    synthetic as synthetic_bench,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

FOUR = ("G1", "G2", "G3", "G4")
_SOFTWARE_RUNS: dict[str, Any] = {}
_run_software_rung = study_predictions.run_synthetic_validation


def _software_rung_once(config: Any) -> Any:
    """Run the real self-check once per document; it is deterministic."""
    key = config.preregistration.body_digest()
    if key not in _SOFTWARE_RUNS:
        _SOFTWARE_RUNS[key] = _run_software_rung(config)
    return _SOFTWARE_RUNS[key]


@pytest.fixture(autouse=True)
def _cached_software_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share the self-check between tests."""
    monkeypatch.setattr(
        study_predictions, "run_synthetic_validation", _software_rung_once
    )


def set_channel(quantity: str, observation: str) -> Any:
    """Return a plan edit that changes how the monitor reports a quantity."""

    def edit(document: dict[str, Any]) -> None:
        """Set the observation kind."""
        channels = document["instruments"][0]["channels"]
        channels[quantity]["observation"] = observation

    return edit


# --- The whole path, with forged provenance -------------------------------------


def test_forged_measured_provenance_of_a_correct_plant_passes(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    sealed = study.seal()
    assert study.loads == 0
    result = study.score(sealed)
    assert study.loads == 1
    scorecard = result.scorecard
    assert scorecard.verdict is ScorecardVerdict.PASSED
    assert scorecard.tier_decision.tier is ClaimTier.VALIDATED
    assert {c.quantity for c in scorecard.supported_claims} == set(QUANTITIES)
    plan = study.inputs.plan
    assert {c.population for c in scorecard.supported_claims} == {plan.population}
    assert "golfers G1 with head head-1" in plan.population
    assert [q.n_units for q in scorecard.quantities] == [24] * len(QUANTITIES)
    assert result.excluded_pairs == ()
    assert result.unblinding.evidence_use is EvidenceUse.CONFIRMATORY
    # Clusters are the blocks of the plan; nobody states them.
    clusters = {unit.cluster_id for unit in result.scorecard_inputs.units}
    assert clusters == {block.block_id for block in plan.scored_blocks}
    # The plant also predicts carry, which was not registered here.
    with pytest.raises(ScoringRefusedError, match="carry_distance"):
        promote_receipt(sealed.receipts[0], result.scorecard_inputs)


def test_forged_provenance_scores_the_same_twice(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    sealed = study.seal()
    again = study.seal()
    assert again.receipts == sealed.receipts
    assert again.manifest is not None and sealed.manifest is not None
    assert again.repeat_blocks == sealed.repeat_blocks
    # The second seal names the log that the first one wrote, and nothing else differs.
    changed = {
        name
        for name, value in again.manifest.to_dict().items()
        if sealed.manifest.to_dict()[name] != value
    }
    assert changed == {"prior_unblinding_digest", "manifest_digest"}
    first = study.score(sealed)
    log = (tmp_path / UNBLINDING_LOG_NAME).read_bytes()
    assert study.score(sealed) == first
    assert (tmp_path / UNBLINDING_LOG_NAME).read_bytes() == log


def test_forged_provenance_of_an_adapting_golfer_fails(tmp_path: Path) -> None:
    # The golfer changes the swing with the club; the model holds it fixed.
    truth = AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
    study = forged_study(tmp_path, truth=truth)
    scorecard = study.score(study.seal()).scorecard
    assert scorecard.verdict is ScorecardVerdict.FAILED
    assert not scorecard.quantities[0].gate("accuracy").passed
    assert {c.tier for c in scorecard.supported_claims} == {ClaimTier.EXPERIMENTAL}


class VaguePlant(ManufacturedPlant):
    """Correct on average, but with a huge declared numerical allowance."""

    plant_version = "vague"
    allowance = "outcome_allowance"
    subject_parameter_names = (
        *ManufacturedPlant.subject_parameter_names,
        "outcome_allowance",
    )
    nuisance_parameters: Mapping[str, tuple[float, float]] = {
        "outcome_allowance": (0.0, 1.0)
    }

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Scale every outcome with the allowance away from the reference club."""
        known = {k: v for k, v in subject.items() if k != self.allowance}
        length = condition["club_length_m"] - REFERENCE_CONDITION["club_length_m"]
        factor = 1.0 + subject[self.allowance] * length
        outcomes = super().simulate(known, condition)
        return {name: value * factor for name, value in outcomes.items()}


def test_forged_provenance_of_inflated_intervals_fails(tmp_path: Path) -> None:
    study = forged_study(tmp_path, model=VaguePlant())
    scorecard = study.score(study.seal()).scorecard
    assert scorecard.verdict is ScorecardVerdict.FAILED
    failed = {g.name for g in scorecard.quantities[0].gates if not g.passed}
    assert failed and failed <= {"interval_sharpness", "interval_coverage"}


@pytest.mark.parametrize("claims_an_effect", [True, False])
def test_forged_provenance_of_a_noise_only_study_does_not_promote(
    tmp_path: Path, claims_an_effect: bool
) -> None:
    # No shaft does anything. The model either claims an effect or none; with
    # none it is right, but then it cannot beat predicting no change.
    truth = dict.fromkeys(CONDITIONS, CONDITIONS["ref"]) | {
        "short": CONDITIONS["short"]
    }
    if claims_an_effect:
        study = forged_study(tmp_path, true_conditions=truth)
    else:
        length = REFERENCE_CONDITION["club_length_m"]
        same = {
            **CONDITIONS,
            "long": {**REFERENCE_CONDITION, "club_length_m": length + 1e-6},
            "longer": {**REFERENCE_CONDITION, "club_length_m": length + 2e-6},
        }
        benched = tuple(forged_bench(shaft, same) for shaft in SHAFTS)
        plan = plan_for(rules(), benched=benched)
        study = forged_study(tmp_path, true_conditions=truth, plan=plan)
        study.bench = benched
        study.change(conditions=same)
    scorecard = study.score(study.seal()).scorecard
    assert scorecard.verdict is ScorecardVerdict.FAILED
    assert not scorecard.quantities[0].gate("beats_no_change").passed
    assert scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL


def test_forged_provenance_with_four_golfers_clusters_by_golfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = forged_study(tmp_path / "all", document=rules(FOUR))
    study.directory.mkdir()
    result = study.score(study.seal())
    assert {u.cluster_id for u in result.scorecard_inputs.units} == set(FOUR)
    assert [q.n_clusters for q in result.scorecard.quantities] == [4] * len(QUANTITIES)

    real = study_predictions.calibrate_subject

    def fails_for_g2(plant: Any, shots: Any, *rest: Any) -> Any:
        """Refuse the fit of one golfer."""
        if shots[0].subject_id == "G2":
            raise ContractError("not identified")
        return real(plant, shots, *rest)

    monkeypatch.setattr(study_predictions, "calibrate_subject", fails_for_g2)
    study = forged_study(tmp_path, document=rules(FOUR))
    sealed = study.seal()
    blocked = [r for r in sealed.receipts if r.status is PredictionStatus.BLOCKED]
    assert len(blocked) == 2 and "not identified" in blocked[0].blockers[0]
    result = study.score(sealed)
    # A failed fit takes 6 of 24 targets away and must not help.
    gate = result.scorecard.quantities[0].gate("min_yield")
    assert (gate.measured, gate.passed) == (0.75, False)
    assert result.scorecard.verdict is ScorecardVerdict.INSUFFICIENT_DATA
    assert {p.code for p in result.excluded_pairs} == {ExclusionCode.STATUS_NOT_USABLE}
    assert any("G2 on long" in r for r in result.scorecard.quantity_limits.values())


def test_forged_provenance_under_a_second_document_is_exploratory(
    tmp_path: Path,
) -> None:
    study = forged_study(tmp_path)
    study.score(study.seal())
    # Same data, new rules: the plan has to cite them, so all digests change.
    other_rules = replace(rules(), status_note="Second attempt.")
    other_rules = type(other_rules).from_dict(_resigned(other_rules.to_dict()))
    second = forged_study(tmp_path, document=other_rules)
    assert second.held_out.digest() == study.held_out.digest()
    sealed = second.seal()
    assert sealed.manifest is not None
    assert sealed.manifest.prior_unblinding_digest is not None
    result = second.score(sealed)
    assert result.unblinding.evidence_use is EvidenceUse.EXPLORATORY
    assert result.scorecard.verdict is ScorecardVerdict.PASSED
    assert result.scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL
    assert "**exploratory**" in result.report
    with pytest.raises(ScoringRefusedError, match="exploratory"):
        promote_receipt(sealed.receipts[0], result.scorecard_inputs)

    third = forged_study(tmp_path, document=other_rules)
    (tmp_path / UNBLINDING_LOG_NAME).unlink()
    with pytest.raises(ScoringRefusedError, match="there is no"):
        third.score(sealed)
    assert third.loads == 0


def _resigned(document: dict[str, Any]) -> dict[str, Any]:
    """Sign a pre-registration again after an edit."""
    from src.shared.python.prediction_validation.preregistration import (
        signed_document,
    )

    return signed_document(
        document, signed_by="Rowan Achterberg", signed_on="2026-12-24"
    )


# --- Exclusions -------------------------------------------------------------------


def damaged(directory: Path) -> ForgedStudy:
    """Return a study with one ambiguous and one relocated block, both declared."""
    (doubled, moved, *_) = plan_for(rules()).scored_blocks
    shot = doubled.shot_ids("ref")[0]
    study = forged_study(
        directory,
        ambiguous_shots=(shot,),
        relocated_visits=[
            RelocatedVisit(moved.block_id, shaft, "epoch-2", "monitor")
            for shaft in moved.shaft_sequence
        ],
    )
    records = list(study.held_out.measurements)
    first = next(m for m in records if m.shot_id == shot)
    records.append(replace(first, value=first.value + 1.0))
    records = [
        replace(m, epoch_id="epoch-2") if m.block_id == moved.block_id else m
        for m in records
    ]
    study.held_out = replace(study.held_out, measurements=tuple(records))
    return study


def test_excluded_pairs_are_counted_and_published(tmp_path: Path) -> None:
    study = damaged(tmp_path)
    result = study.score(study.seal())
    codes = {pair.code for pair in result.excluded_pairs}
    assert codes == {ExclusionCode.AMBIGUOUS_SHOT_MATCH, ExclusionCode.EPOCH_CROSSING}
    crossing = [p for p in result.excluded_pairs if p.code == "epoch_crossing"]
    assert len(crossing) == 2 * len(QUANTITIES)
    for pair in result.excluded_pairs:
        assert f"- {pair.block_id}, {pair.shaft_id}: {pair.code.value}" in result.report
    scored = len(result.scorecard_inputs.units)
    assert scored + len(result.excluded_pairs) == 24 * len(QUANTITIES)
    assert f"{len(result.excluded_pairs)} of {24 * len(QUANTITIES)} planned" in (
        result.report
    )
    assert "- visits outside their planned epoch: 3" in result.report
    assert "- shots claimed by more than one record: 1" in result.report


def test_spare_shots_replace_excluded_ones_up_to_their_number(tmp_path: Path) -> None:
    plan = plan_for(rules())
    shots = plan.scored_blocks[0].shot_ids("long")
    for count, scored in ((2, 24), (3, 23)):
        entries = [ShotExclusion(s, None, "unregistered_shot") for s in shots[:count]]
        study = forged_study(tmp_path, exclusions=entries)
        study.directory = tmp_path / str(count)
        study.directory.mkdir()
        gone = set(shots[:count])
        study.held_out = replace(
            study.held_out,
            measurements=tuple(
                m for m in study.held_out.measurements if m.shot_id not in gone
            ),
        )
        result = study.score(study.seal())
        assert result.scorecard.quantities[0].n_units == scored
        assert {u.measured.n_intervention for u in result.scorecard_inputs.units} == {
            10
        }
        assert f"- unregistered_shot: {count}" in result.report
    assert {p.code for p in result.excluded_pairs} == {
        ExclusionCode.TOO_FEW_VALID_SHOTS
    }


def test_a_derived_quantity_is_never_scored(tmp_path: Path) -> None:
    plan = plan_for(rules(), set_channel("ball_speed", "derived"))
    study = forged_study(tmp_path, plan=plan)
    result = study.score(study.seal())
    assert {(p.quantity, p.code) for p in result.excluded_pairs} == {
        ("ball_speed", ExclusionCode.DERIVED_QUANTITY)
    }
    by_name = {q.quantity: q for q in result.scorecard.quantities}
    assert by_name["ball_speed"].verdict is ScorecardVerdict.INSUFFICIENT_DATA
    assert result.scorecard.verdict is not ScorecardVerdict.PASSED


@settings(
    max_examples=15,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    seed=st.integers(0, 2**32 - 1),
    spread=st.floats(1e-6, 1.0),
)
def test_comparability_does_not_change_with_the_measured_values(
    tmp_path: Path, seed: int, spread: float
) -> None:
    study = damaged(tmp_path)
    inputs, records = study.inputs, study.held_out
    # Anywhere inside the plausible range, which is all that a study can hold.
    drawn = np.random.default_rng(seed).uniform(-0.5, 0.5, len(records.measurements))

    def inside(quantity: str, place: float) -> float:
        low, high = RANGES[quantity]["lowest"], RANGES[quantity]["highest"]
        return (low + high) / 2.0 + spread * place * (high - low)

    changed = replace(
        records,
        measurements=tuple(
            replace(m, value=inside(m.quantity, place))
            for m, place in zip(records.measurements, drawn.tolist(), strict=True)
        ),
    )
    # The predictions do not depend on the deviations.
    receipts = _sealed_once(forged_study(tmp_path)).receipts
    calibration = calibration_measurements(inputs)
    protocol = study_predictions.paired_protocol(inputs, calibration)
    decisions = []
    for item in (records, changed):
        visits = check_study_records(
            inputs.plan,
            inputs.preregistration,
            inputs.data_manifest,
            item,
            SplitRole.HELD_OUT,
        )
        pairs, excluded = comparable_pairs(
            inputs.plan, inputs.data_manifest, receipts, visits, protocol
        )
        chosen = [
            [m.measurement_id for m in (*p.reference, *p.held_out)] for p in pairs
        ]
        decisions.append((excluded, chosen))
    assert decisions[0] == decisions[1]
    assert decisions[0][0] and decisions[0][1]


_SEALED: dict[str, SealingResult] = {}


def _sealed_once(study: ForgedStudy) -> SealingResult:
    """Seal the default study once for the property test."""
    if "default" not in _SEALED:
        _SEALED["default"] = study.seal()
    sealed = _SEALED["default"]
    if read_unblinding_log(study.directory) is None:
        assert sealed.manifest is not None
        entry = study.inputs.seal_entry(sealed.manifest.manifest_digest)
        record_seal(study.directory, entry)
    return sealed


def _openings(directory: Path) -> int:
    """Return how often held-out data was announced to be loaded."""
    log = read_unblinding_log(directory)
    return 0 if log is None else len(log.openings)


# --- Refusals before sealing --------------------------------------------------------


def test_sealing_has_no_parameter_for_held_out_data() -> None:
    parameters = inspect.signature(paired_study.seal_predictions).parameters
    assert list(parameters) == ["study", "bench_records", "directory"]


def test_a_held_out_record_cannot_reach_the_fit(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    calibration = study.inputs.calibration
    leaked = replace(
        calibration,
        measurements=(*calibration.measurements, study.held_out.measurements[0]),
    )
    with pytest.raises(SplitLeakError):
        study.change(calibration=leaked)
    # Relabelling the role does not help: the shot is not a calibration shot.
    relabelled = replace(study.held_out.measurements[0], split_role="calibration")
    study.change(
        calibration=replace(
            calibration, measurements=(*calibration.measurements, relabelled)
        )
    )
    with pytest.raises(ContractError, match="not a planned shot"):
        study.seal()


def test_unsigned_documents_are_refused(tmp_path: Path) -> None:
    study = forged_study(tmp_path, document=rules(signed=False))
    with pytest.raises(PreRegistrationError, match="pre-registration.*not signed"):
        study.seal()
    study = forged_study(tmp_path)
    draft = study.inputs.plan.to_dict()
    draft["sign_off"] = dict.fromkeys(draft["sign_off"]) | {"status": "draft"}
    study.change(plan=type(study.inputs.plan).from_dict(draft))
    with pytest.raises(PreRegistrationError, match="study plan.*not signed"):
        study.seal()


def test_a_plan_of_another_document_is_refused(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    other = study.inputs.plan.to_dict() | {"preregistration_digest": "ab" * 32}
    study.change(plan=type(study.inputs.plan).from_dict(sign_plan(other)))
    with pytest.raises(PreRegistrationError, match="another pre-registration"):
        study.seal()


class GatedPlant(ManufacturedPlant):
    """Plant whose path crosses a finding that no ledger tracks."""

    required_prerequisites = ("UD-X-99",)


def test_an_open_prerequisite_blocks_without_receipts(tmp_path: Path) -> None:
    study = forged_study(tmp_path, model=GatedPlant())
    sealed = study.seal()
    assert sealed.manifest is None and sealed.receipts == ()
    assert "UD-X-99" in sealed.blockers[0]
    good = forged_study(tmp_path)
    with pytest.raises(ScoringRefusedError, match="UD-X-99"):
        study.score(good.seal())
    assert study.loads == 0


def _bench_changed() -> tuple[ShaftBenchRecord, ...]:
    document = BENCH[0].to_dict() | {"operator": "someone else"}
    return (ShaftBenchRecord.from_dict(document), *BENCH[1:])


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        (BENCH[:-1], "longer"),
        ((*BENCH, BENCH[0]), "repeated"),
        (_bench_changed(), "not the ones the plan names: ref"),
        (
            (replace(synthetic_bench(), shaft_id="ref"), *BENCH[1:]),
            "synthetic example",
        ),
    ],
)
def test_bench_records_must_be_the_measured_ones_of_the_plan(
    tmp_path: Path, records: tuple[ShaftBenchRecord, ...], reason: str
) -> None:
    study = forged_study(tmp_path)
    with pytest.raises(PredictionValidationError, match=reason):
        study.seal(bench_records=records)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"conditions": {"ref": CONDITIONS["ref"]}}, "conditions and planned shafts"),
        (
            {"conditions": {**CONDITIONS, "long": CONDITIONS["ref"]}},
            "no-op or a seen condition",
        ),
        (
            {"conditions": {**CONDITIONS, "long": CONDITIONS["short"]}},
            "no-op or a seen condition",
        ),
        (
            {"settings": replace(SETTINGS, noise_sd=dict.fromkeys(QUANTITIES, 9.0))},
            "noise_sd is estimated",
        ),
    ],
)
def test_arguments_that_would_bend_the_prediction_are_refused(
    tmp_path: Path, changes: dict[str, Any], reason: str
) -> None:
    with pytest.raises(ContractError, match=reason):
        forged_study(tmp_path).seal(**changes)


def test_the_software_rung_must_pass_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def failing(config: Any) -> Any:
        """Run the self-check against a golfer who adapts."""
        seen.append(config.preregistration)
        truth = AdaptingGolferPlant(length_sensitivity=1.5, head_mass_sensitivity=0.5)
        return _run_software_rung(replace(config, truth_plant=truth))

    study_predictions._software_rung.cache_clear()
    monkeypatch.setattr(study_predictions, "run_synthetic_validation", failing)
    with pytest.raises(ScoringRefusedError, match="software rung is failed"):
        forged_study(tmp_path).seal()
    assert seen == [rules()]


def test_missing_and_ambiguous_calibration_is_refused(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    calibration = study.inputs.calibration
    shots = calibration.measurements
    study.change(calibration=replace(calibration, measurements=shots[1:]))
    with pytest.raises(ScoringRefusedError, match="1 planned values are missing"):
        study.seal()
    study.change(calibration=replace(calibration, measurements=(*shots, shots[0])))
    with pytest.raises(ContractError, match="two records claim one"):
        study.seal()
    moved = (replace(shots[0], epoch_id="epoch-2"), *shots[1:])
    study.change(calibration=replace(calibration, measurements=moved))
    with pytest.raises(ContractError, match="not measured in epoch"):
        study.seal()


def test_nothing_is_sealed_when_every_fit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*_: object) -> None:
        """Refuse every fit."""
        raise ContractError("not identified")

    monkeypatch.setattr(study_predictions, "calibrate_subject", fails)
    sealed = forged_study(tmp_path).seal()
    assert sealed.manifest is None
    assert sealed.blockers == ("the calibration failed: not identified",)


# --- Refusals before unblinding -------------------------------------------------------


def test_synthetic_data_is_refused_under_correctly_signed_documents(
    tmp_path: Path,
) -> None:
    study = forged_study(tmp_path, dataset_id=SYNTHETIC_DATASET_ID)
    assert study.inputs.plan.is_signed and study.inputs.preregistration.is_signed
    with pytest.raises(ScoringRefusedError, match="synthetic data is not evidence"):
        study.seal()
    examples = [replace(synthetic_bench(), shaft_id=s) for s in CONDITIONS]
    with pytest.raises(PredictionValidationError, match="synthetic example"):
        study.seal(bench_records=examples)
    # Generated held-out data behind real-looking calibration data: the reading is
    # logged, and nothing is scored.
    mixed = forged_study(tmp_path)
    sealed = mixed.seal()
    mixed.held_out = study.held_out
    with pytest.raises(ScoringRefusedError, match="synthetic data is not evidence"):
        mixed.score(sealed)
    assert _openings(tmp_path) == 1


def _reseal(manifest: SealedPredictions, **changes: Any) -> SealedPredictions:
    """Return a self-consistent seal with other fields."""
    fields = {k: getattr(manifest, k) for k in manifest.to_dict() if k != "schema"}
    del fields["manifest_digest"]
    return SealedPredictions.seal(**(fields | changes))


@pytest.mark.parametrize(
    "name",
    [
        "study_id",
        "plan_digest",
        "preregistration_digest",
        "data_manifest_digest",
        "calibration_digest",
        "plant_identity",
        "conditions_digest",
        "settings_digest",
        "software_rung_digest",
        "receipt_digests",
    ],
)
def test_a_seal_of_other_inputs_never_reads_the_data(tmp_path: Path, name: str) -> None:
    study = forged_study(tmp_path)
    sealed = _sealed_once(study)
    assert sealed.manifest is not None
    value: Any = ("ab" * 32,) if name == "receipt_digests" else "ab" * 32
    with pytest.raises(ScoringRefusedError):
        study.score(sealed, manifest=_reseal(sealed.manifest, **{name: value}))
    assert study.loads == 0
    assert _openings(tmp_path) == 0


def test_every_failed_check_keeps_the_data_unread(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    sealed = _sealed_once(study)
    first, second = sealed.receipts
    (change, *others) = first.changes
    moved = replace(
        change,
        predicted_value=change.predicted_value + 1.0,
        change=change.change + 1.0,
    )
    edited = replace(first, changes=(moved, *others))
    drills: list[dict[str, Any]] = [
        {"receipts": (edited, second)},
        {"receipts": (second, first)},
        {"receipts": (first,)},
        {"receipts": (first, second, second)},
        {"manifest": None},
        {"export_directory": tmp_path},
    ]
    for changes in drills:
        with pytest.raises(PredictionValidationError):
            study.score(sealed, **changes)
    inputs = study.inputs
    unsigned = inputs.plan.to_dict()
    unsigned["sign_off"] = dict.fromkeys(unsigned["sign_off"]) | {"status": "draft"}
    calibration = inputs.calibration
    bad_inputs: list[dict[str, Any]] = [
        {"plan": type(inputs.plan).from_dict(unsigned)},
        {"preregistration": rules(signed=False)},
        {"plant": GatedPlant()},
        {"plant": VaguePlant()},
        {
            "calibration": replace(
                calibration, measurements=calibration.measurements[1:]
            )
        },
    ]
    for changes in bad_inputs:
        study.inputs = replace(inputs, **changes)
        with pytest.raises(PredictionValidationError):
            study.score(sealed)
    assert study.loads == 0
    assert _openings(tmp_path) == 0


def test_raw_exports_are_checked_before_the_data_is_read(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / "monitor.csv").write_bytes(EXPORT)
    result = study.score(_sealed_once(study), export_directory=exports)
    assert "were hashed again and match" in result.report
    (exports / "monitor.csv").write_bytes(b"other")
    with pytest.raises(ScoringRefusedError, match="raw exports changed"):
        study.score(_sealed_once(study), export_directory=exports)
    assert study.loads == 1


def test_missing_held_out_shots_are_refused_after_the_reading_is_logged(
    tmp_path: Path,
) -> None:
    study = forged_study(tmp_path)
    sealed = _sealed_once(study)
    complete = study.held_out
    study.held_out = replace(complete, measurements=complete.measurements[1:])
    with pytest.raises(ScoringRefusedError, match="planned values are missing"):
        study.score(sealed)
    # The person has now seen the data, so the complete set is exploratory.
    study.held_out = complete
    assert study.score(sealed).unblinding.evidence_use is EvidenceUse.EXPLORATORY


def test_the_report_states_what_software_cannot_check(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    report = study.score(_sealed_once(study)).report
    assert "cannot be told from measured ones by software" in report
    assert "were not hashed again" in report
    module = inspect.getdoc(paired_study)
    assert module is not None and "invented consistently" in module


def test_noise_of_a_receipt_is_the_registered_one(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    receipt = _sealed_once(study).receipts[0]
    assert receipt.noise_model is not None
    counts = (
        receipt.noise_model.shots_baseline,
        receipt.noise_model.shots_intervention,
    )
    assert counts == (10, 10)
    # Twelve blocks give 11 degrees of freedom; four standard errors of a
    # standard deviation are 4 / sqrt(2 * 11).
    for name, sd in {"club_speed": 0.5, "back_spin": 15.0}.items():
        found = receipt.noise_model.repeatability_sd[name]
        assert abs(found / sd - 1.0) < 4.0 / math.sqrt(22.0)
