"""What promotes on the paired rung is derived, not stated (review R3).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`. Each test makes one of the claims that a reviewer got
past ``build_scorecard`` or ``promote_receipt`` by calling them directly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.comparability import ExclusionCode
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import ManufacturedPlant
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scorecard_inputs import resolve_protocol
from src.shared.python.prediction_validation.scorecard import (
    ScorecardInputs,
    build_scorecard,
    promote_receipt,
)
from src.shared.python.prediction_validation.sealing import (
    UNBLINDING_LOG_NAME,
    EvidenceUse,
    SealedPredictions,
    open_unblinding,
    read_unblinding_log,
    record_seal,
    record_unblinding,
)
from src.shared.python.prediction_validation.study_evidence import StudyEvidence
from src.shared.python.prediction_validation.study_records import (
    RelocatedVisit,
    StudyRecords,
)
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    ScorecardVerdict,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    CONDITIONS,
    QUANTITIES,
    SETTINGS,
    FourQuantityPlant,
    forged_and_scored,
    forged_study,
    paired_card,
    paired_inputs,
    plan_for,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]


def evidence(**changes: Any) -> StudyEvidence:
    """Return the evidence of the scored study with ``changes`` applied."""
    given = paired_inputs().evidence
    assert given is not None
    return replace(given, **changes)


def reseal(**changes: Any) -> SealedPredictions:
    """Return a self-consistent seal of the scored study with other fields."""
    manifest = evidence().manifest
    fields = {k: getattr(manifest, k) for k in manifest.to_dict() if k != "schema"}
    del fields["manifest_digest"]
    return SealedPredictions.seal(**(fields | changes))


def assert_blocked(inputs: ScorecardInputs, reason: str) -> None:
    """Require a blocked scorecard without numbers, and no promotion."""
    scorecard = build_scorecard(inputs)
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    assert any(reason in item for item in scorecard.blockers), scorecard.blockers
    assert scorecard.quantities == () and scorecard.supported_claims == ()
    with pytest.raises(ScoringRefusedError, match="cannot promote"):
        promote_receipt(evidence().receipts[0], inputs)


# --- Finding 1: seal, log and held-out records --------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"manifest_digest": "11" * 32},
        {"study_id": "another-study"},
        {"held_out_digest": "22" * 32},
        {"held_out_sources": ("33" * 32,)},
        {"evidence_use": EvidenceUse.EXPLORATORY},
    ],
)
def test_a_confirmatory_record_that_is_not_in_the_log_is_refused(
    changes: dict[str, Any],
) -> None:
    record = paired_inputs().unblinding
    assert record is not None
    reason = "unblinding record"
    assert_blocked(paired_inputs(unblinding=replace(record, **changes)), reason)


def test_a_directory_without_the_log_is_refused(tmp_path: Path) -> None:
    inputs = paired_inputs(evidence=evidence(directory=tmp_path))
    assert_blocked(inputs, "there is no prediction-unblinding-log.json")


def edited(receipt: PredictionReceipt, step: float) -> PredictionReceipt:
    """Return a receipt whose first predicted change is ``step`` larger."""
    (first, *others) = receipt.changes
    moved = replace(
        first, predicted_value=first.predicted_value + step, change=first.change + step
    )
    return replace(receipt, changes=(moved, *others))


def test_units_with_another_receipt_than_the_sealed_one_are_refused() -> None:
    (unit, *others) = paired_inputs().units
    changed = replace(unit, receipt=edited(unit.receipt, 0.01))
    assert_blocked(paired_inputs(units=(changed, *others)), "the units are not those")


def test_a_seal_made_for_rewritten_receipts_is_refused(tmp_path: Path) -> None:
    # The reviewer rewrote the receipts and sealed them again, log included.
    given = evidence()
    receipts = tuple(edited(item, 0.01) for item in given.receipts)
    manifest = reseal(receipt_digests=tuple(item.digest() for item in receipts))
    exports = given.study.data_manifest.export_digests
    record_seal(tmp_path, given.study.seal_entry(manifest.manifest_digest))
    open_unblinding(tmp_path, manifest, exports)
    held_out = given.held_out
    record = record_unblinding(tmp_path, manifest, held_out.digest(), held_out.sources)
    assert record.evidence_use is EvidenceUse.CONFIRMATORY
    by_digest = {
        old.digest(): new for old, new in zip(given.receipts, receipts, strict=True)
    }
    units = tuple(
        replace(unit, receipt=by_digest[unit.receipt.digest()])
        for unit in paired_inputs().units
    )
    changed = evidence(manifest=manifest, receipts=receipts, directory=tmp_path)
    inputs = paired_inputs(units=units, evidence=changed, unblinding=record)
    assert_blocked(inputs, "not what the plant predicts")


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
def test_a_seal_of_anything_else_is_refused(name: str) -> None:
    value: Any = ("ab" * 32,) if name == "receipt_digests" else "ab" * 32
    changed = evidence(manifest=reseal(**{name: value}))
    scorecard = paired_card(evidence=changed)
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    with pytest.raises(ScoringRefusedError):
        promote_receipt(changed.receipts[0], paired_inputs(evidence=changed))


def test_edited_held_out_records_are_refused() -> None:
    held_out = evidence().held_out
    (first, *others) = held_out.measurements
    changed = replace(
        held_out, measurements=(replace(first, value=first.value + 0.1), *others)
    )
    assert_blocked(paired_inputs(evidence=evidence(held_out=changed)), "held-out")


def test_edited_units_are_refused() -> None:
    (unit, *others) = paired_inputs().units
    moved = replace(unit.measured, change=unit.measured.change + 1e-6)
    drills = {
        "changed outcome": (replace(unit, measured=moved), *others),
        "dropped unit": tuple(others),
    }
    for units in drills.values():
        assert_blocked(paired_inputs(units=units), "the units are not those")


def test_edited_calibration_shots_are_refused() -> None:
    # They set the noise and so the accuracy limit.
    shots = paired_inputs().calibration
    (first, *others) = shots
    for changed in (
        (replace(first, value=first.value + 5.0), *others),
        shots[:-1],
    ):
        assert_blocked(paired_inputs(calibration=changed), "calibration shots")


def test_edited_calibration_shots_set_no_limit() -> None:
    """The noise comes from the sealed records, whatever a caller passes."""
    honest = paired_inputs()
    plan, shots = evidence().study.plan, honest.calibration
    repeats = {block.block_id for block in plan.repeat_blocks}
    wild = (replace(shots[0], value=shots[0].value + 5.0), *shots[1:])
    without = tuple(shot for shot in shots if shot.block_id not in repeats)
    limits = resolve_protocol(honest)
    for changed in (wild, without):
        edited_inputs = paired_inputs(calibration=changed)
        assert resolve_protocol(edited_inputs) == limits
        assert_blocked(edited_inputs, "calibration shots")


def test_invalid_sealed_calibration_records_are_a_blocker() -> None:
    study = evidence().study
    records = study.calibration
    short = replace(records, measurements=records.measurements[1:])
    invalid = evidence(study=replace(study, calibration=short))
    assert_blocked(paired_inputs(evidence=invalid), "seal")


def test_evidence_of_another_study_is_refused() -> None:
    study = evidence().study
    other = replace(study, plant=ManufacturedPlant())
    assert_blocked(paired_inputs(evidence=evidence(study=other)), "another plant")


# --- Finding 2: the promoted receipt -------------------------------------------------


@pytest.mark.parametrize("step", [1e-6, 1.0, -20.0])
def test_a_receipt_with_other_numbers_is_not_promoted(step: float) -> None:
    original = evidence().receipts[0]
    promoted = promote_receipt(original, paired_inputs())
    assert {c.tier for c in promoted.claims} == {ClaimTier.VALIDATED}
    with pytest.raises(ScoringRefusedError, match="not one of those"):
        promote_receipt(edited(original, step), paired_inputs())


# --- Finding 5: the log says that the data is being opened ----------------------------


def _raises() -> StudyRecords:
    raise OSError("the file is damaged")


@pytest.mark.parametrize(
    ("load", "error"), [(_raises, OSError), (lambda: "text", ContractError)]
)
def test_a_load_that_fails_leaves_its_trace(
    tmp_path: Path, load: Callable[[], Any], error: type[Exception]
) -> None:
    study = forged_study(tmp_path)
    sealed = study.seal()
    with pytest.raises(error):
        study.score(sealed, load_held_out=load)
    log = read_unblinding_log(tmp_path)
    assert log is not None and len(log.openings) == 1 and log.records == ()

    # The person may have seen the data, so another seal of it is exploratory.
    study.change(n_samples=500)
    second = study.seal()
    assert second.manifest != sealed.manifest
    result = study.score(second)
    assert result.unblinding.evidence_use is EvidenceUse.EXPLORATORY
    assert result.scorecard.tier_decision.tier is ClaimTier.EXPERIMENTAL


def test_the_log_is_written_before_the_loader_runs(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    seen = []

    def load() -> StudyRecords:
        """Look at the log from inside the loader."""
        seen.append(read_unblinding_log(tmp_path))
        return study.held_out

    result = study.score(study.seal(), load_held_out=load)
    assert seen[0] is not None and len(seen[0].openings) == 1
    assert result.unblinding.evidence_use is EvidenceUse.CONFIRMATORY
    assert "that failed: 0" in result.report


# --- Finding 10: findings and configuration of the plant -------------------------------


class SilentChain(ManufacturedPlant):
    """Claims the id of the outcome chain and declares no prerequisite."""

    plant_id = "grip_driven_shaft_outcome_chain"
    required_prerequisites: tuple[str, ...] = ()


class RenamedPlant(SilentChain):
    """The same plant under an id that no ledger knows."""

    plant_id = "my-plant"


@pytest.mark.parametrize(
    ("plant", "reason"),
    [
        (SilentChain(), "UD-L-19"),
        (RenamedPlant(), "not in the prerequisite ledger"),
    ],
)
def test_a_plant_cannot_leave_out_its_findings(
    tmp_path: Path, plant: ManufacturedPlant, reason: str
) -> None:
    study = forged_study(tmp_path, model=plant)
    sealed = study.seal()
    assert sealed.manifest is None and reason in sealed.blockers[0]
    with pytest.raises(ScoringRefusedError, match=reason):
        study.score(forged_and_scored()[1])
    assert study.loads == 0
    changed = evidence(study=replace(evidence().study, plant=plant))
    assert_blocked(paired_inputs(plant=plant, evidence=changed), reason)


class OtherConfiguration(FourQuantityPlant):
    """Same id and version, other stage provenance."""

    def stage_provenance(self) -> Any:
        """Name another configuration of the first stage."""
        (first, *others) = super().stage_provenance()
        return (replace(first, model_version="other-configuration"), *others)


def test_a_seal_of_another_configuration_is_refused() -> None:
    plant = OtherConfiguration()
    changed = evidence(study=replace(evidence().study, plant=plant))
    assert_blocked(paired_inputs(plant=plant, evidence=changed), "plant_identity")


# --- Finding 4: only sealed facts exclude a pair ----------------------------------------


def _relabel(record: OutcomeMeasurement) -> OutcomeMeasurement:
    return replace(record, epoch_id="epoch-2")


@pytest.mark.parametrize("change", ["epoch", "instrument", "duplicate"])
def test_a_held_out_record_cannot_exclude_its_pair(tmp_path: Path, change: str) -> None:
    study = forged_study(tmp_path)
    (first, *others) = study.held_out.measurements
    changed: tuple[OutcomeMeasurement, ...] = {
        "epoch": (_relabel(first), *others),
        "instrument": (replace(first, instrument_id="radar"), *others),
        "duplicate": (first, *others, first),
    }[change]
    study.held_out = replace(study.held_out, measurements=changed)
    with pytest.raises(ContractError):
        study.score(study.seal())


def _yield_study(tmp_path: Path, excluded: int) -> Any:
    """Return the result of a study that lost ``excluded`` of its 24 targets."""
    document = rules().to_dict()
    document["rungs"]["paired_study"]["min_units"] = 12
    signed = PreRegistration.from_dict(
        signed_document(document, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    )
    plan = plan_for(signed)
    lost = {(block.block_id, "long") for block in plan.scored_blocks[:excluded]}
    study = forged_study(
        tmp_path,
        document=signed,
        plan=plan,
        relocated_visits=[RelocatedVisit(b, s, "epoch-2", "monitor") for b, s in lost],
    )
    study.held_out = replace(
        study.held_out,
        measurements=tuple(
            _relabel(m) if (m.block_id, m.condition_id) in lost else m
            for m in study.held_out.measurements
        ),
    )
    return study.score(study.seal())


@pytest.mark.parametrize(("excluded", "passes"), [(4, True), (5, False)])
def test_the_registered_yield_separates_enough_from_too_few_pairs(
    tmp_path: Path, excluded: int, passes: bool
) -> None:
    # 20 of 24 targets are 0.833 and 19 are 0.792; the registered limit is 0.8.
    result = _yield_study(tmp_path, excluded)
    assert {p.code for p in result.excluded_pairs} == {ExclusionCode.EPOCH_CROSSING}
    for quantity in result.scorecard.quantities:
        gate = quantity.gate("min_yield")
        assert (quantity.n_planned, quantity.n_units) == (24, 24 - excluded)
        assert (gate.threshold, gate.passed) == (0.8, passes)
        if not passes:
            assert [g.name for g in quantity.gates if not g.passed] == ["min_yield"]
            assert quantity.metrics is None
    expected = ScorecardVerdict.PASSED if passes else ScorecardVerdict.INSUFFICIENT_DATA
    assert result.scorecard.verdict is expected


# --- Finding 16: open data, conditions and fit settings ---------------------------------


def test_open_data_is_refused_on_the_paired_rung(tmp_path: Path) -> None:
    study = forged_study(tmp_path, dataset_id="multisense_golf")
    with pytest.raises(ScoringRefusedError, match="open data is not evidence"):
        study.seal()
    (unit, *others) = paired_inputs().units
    measured = replace(unit.measured, dataset_id="multisense_golf:content")
    assert_blocked(
        paired_inputs(units=(replace(unit, measured=measured), *others)),
        "open data on the paired_study rung",
    )


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        (
            {
                "conditions": {
                    **CONDITIONS,
                    "long": {**CONDITIONS["long"], "club_length_m": 1.23},
                }
            },
            "conditions_digest",
        ),
        ({"settings": replace(SETTINGS, max_evaluations=77)}, "settings_digest"),
        ({"n_samples": 999}, "settings_digest"),
    ],
)
def test_other_conditions_or_settings_than_the_sealed_ones_are_refused(
    tmp_path: Path, changes: dict[str, Any], name: str
) -> None:
    study, sealed, _ = forged_and_scored()
    other = forged_study(tmp_path, model=study.inputs.plant)
    other.change(**changes)
    with pytest.raises(ScoringRefusedError, match=name):
        other.score(sealed)
    assert other.loads == 0 and not (tmp_path / UNBLINDING_LOG_NAME).exists()
    changed = evidence(study=replace(evidence().study, **changes))
    assert_blocked(paired_inputs(evidence=changed), name)


def test_the_evidence_survives_a_round_trip_of_its_documents() -> None:
    # Scoring happens in another process than sealing; only documents travel.
    given = evidence()
    document = json.loads(json.dumps(given.manifest.to_dict()))
    receipts = json.loads(json.dumps([item.to_dict() for item in given.receipts]))
    loaded = evidence(
        manifest=SealedPredictions.from_dict(document),
        receipts=tuple(PredictionReceipt.from_dict(item) for item in receipts),
    )
    assert paired_card(evidence=loaded) == paired_card()


def test_evidence_refuses_other_types() -> None:
    for name in ("study", "manifest", "receipts", "held_out", "directory"):
        with pytest.raises(PredictionValidationError):
            evidence(**{name: "text"})
    assert len(QUANTITIES) == len(paired_card().quantities)
