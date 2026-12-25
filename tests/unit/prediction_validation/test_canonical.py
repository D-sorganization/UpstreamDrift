"""Altered objects in the same process gain nothing (review R4, finding 2).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`. A frozen record can still be given an attribute that
hides its ``digest``, and a subclass can say that it equals everything.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.canonical import rebuilt
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
)
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.report import (
    render_scorecard_json,
    render_scorecard_markdown,
)
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
    promote_receipt,
)
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.sealing import (
    EvidenceUse,
    UnblindingRecord,
)
from src.shared.python.prediction_validation.study_records import StudyRecords
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    ScorecardVerdict,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    FourQuantityPlant,
    forged_and_scored,
    forged_study,
    paired_card,
    paired_inputs,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]


def _copy(record: Any, kind: type) -> Any:
    """Return an instance of ``kind`` with the fields of ``record``, unchecked."""
    twin = object.__new__(kind)
    for item in fields(record):
        object.__setattr__(twin, item.name, getattr(record, item.name))
    return twin


class AgreeableReceipt(PredictionReceipt):
    """A receipt that says it equals everything."""

    def __eq__(self, other: object) -> bool:
        """Agree."""
        return True

    __hash__ = PredictionReceipt.__hash__


class AgreeableUnit(ScoredUnit):
    """A unit that says it equals everything."""

    def __eq__(self, other: object) -> bool:
        """Agree."""
        return True

    __hash__ = ScoredUnit.__hash__


class AgreeableReading(UnblindingRecord):
    """A log entry that says it equals everything."""

    def __eq__(self, other: object) -> bool:
        """Agree."""
        return True

    __hash__ = UnblindingRecord.__hash__


@dataclass(frozen=True)
class SilentRecords(StudyRecords):
    """Records whose digest is that of other records."""

    def digest(self) -> str:
        """Return the digest of the records that were read."""
        return forged_and_scored()[0].held_out.digest()


def _refused(inputs: ScorecardInputs) -> None:
    """Require that neither the scorecard nor a promotion comes out."""
    try:
        card = build_scorecard(inputs)
    except ContractError:
        pass
    else:
        assert card.verdict is ScorecardVerdict.BLOCKED
        assert card.quantities == ()
    receipt = forged_and_scored()[1].receipts[0]
    with pytest.raises(PredictionValidationError):
        promote_receipt(receipt, inputs)


def test_the_unaltered_study_still_passes() -> None:
    assert paired_card().tier_decision.tier is ClaimTier.VALIDATED


def test_a_unit_that_equals_everything_is_refused() -> None:
    (first, *others) = paired_inputs().units
    better = replace(
        first, measured=replace(first.measured, change=first.measured.change + 1.0)
    )
    fake = _copy(better, AgreeableUnit)
    _refused(paired_inputs(units=(fake, *others)))


def _hiding(record: Any, original: Any) -> Any:
    """Give ``record`` an attribute that answers with the digest of ``original``."""
    wanted = original.digest()
    object.__setattr__(record, "digest", lambda: wanted)
    return record


def test_measured_changes_with_a_hidden_digest_are_refused() -> None:
    units = tuple(
        _with(
            unit,
            "measured",
            _hiding(_with(unit.measured, "change", unit.model_change), unit.measured),
        )
        for unit in paired_inputs().units
    )
    _refused(paired_inputs(units=units))


def test_receipts_with_a_hidden_digest_are_refused() -> None:
    units = []
    for unit in paired_inputs().units:
        changes = tuple(
            _with(item, "predictive_interval", tuple(5 * x for x in (-1.0, 1.0)))
            for item in unit.receipt.changes
        )
        fake = _hiding(_with(unit.receipt, "changes", changes), unit.receipt)
        units.append(_with(unit, "receipt", fake))
    _refused(paired_inputs(units=tuple(units)))


def test_an_unblinding_record_that_equals_everything_is_refused(
    tmp_path: Path,
) -> None:
    study = forged_study(tmp_path, model=FourQuantityPlant())
    study.score(study.seal())
    study.change(n_samples=1100)
    second = study.score(study.seal())
    assert second.unblinding.evidence_use is EvidenceUse.EXPLORATORY
    fake = _copy(second.unblinding, AgreeableReading)
    object.__setattr__(fake, "evidence_use", EvidenceUse.CONFIRMATORY)
    _refused(replace(second.scorecard_inputs, unblinding=fake))


def test_a_receipt_that_equals_everything_is_refused() -> None:
    units = paired_inputs().units
    fake = _copy(units[0].receipt, AgreeableReceipt)
    _refused(paired_inputs(units=(_with(units[0], "receipt", fake), *units[1:])))


def _with(record: Any, name: str, value: Any) -> Any:
    """Return a copy of ``record`` with one field set behind its checks."""
    twin = _copy(record, type(record))
    object.__setattr__(twin, name, value)
    return twin


def test_held_out_records_with_another_digest_method_are_refused() -> None:
    given = paired_inputs().evidence
    assert given is not None
    (first, *others) = given.held_out.measurements
    moved = (replace(first, value=first.value + 1.0), *others)
    fake = SilentRecords(
        moved, given.held_out.kinematics, dict(given.held_out.kinematic_units)
    )
    _refused(paired_inputs(evidence=_with(given, "held_out", fake)))


@pytest.mark.parametrize("name", ["digest", "to_dict"])
def test_a_method_hidden_by_an_attribute_is_not_used(name: str) -> None:
    receipt = forged_and_scored()[1].receipts[0]
    wanted = receipt.digest()
    (first, *rest) = receipt.changes
    other = _with(first, "predicted_value", first.predicted_value + 1.0)
    object.__setattr__(other, "change", first.change + 1.0)
    altered = _with(receipt, "changes", (other, *rest))
    answer = {"digest": wanted, "to_dict": receipt.to_dict()}[name]
    object.__setattr__(altered, name, lambda: answer)
    assert rebuilt(altered, PredictionReceipt).digest() != wanted


def test_a_hidden_digest_of_the_held_out_records_is_not_used() -> None:
    given = paired_inputs().evidence
    assert given is not None
    records = given.held_out
    (first, *others) = records.measurements
    fake = _with(
        records, "measurements", (replace(first, value=first.value + 1.0), *others)
    )
    object.__setattr__(fake, "digest", records.digest)
    _refused(paired_inputs(evidence=_with(given, "held_out", fake)))


def test_what_the_caller_was_given_cannot_poison_the_next_prediction(
    tmp_path: Path,
) -> None:
    study = forged_study(tmp_path, model=FourQuantityPlant())
    first = study.seal()
    assert first.manifest is not None
    wanted = first.manifest.receipt_digests
    changes = first.receipts[0].changes
    object.__setattr__(changes[0], "change", 99.0)
    again = study.seal(directory=tmp_path / "again")
    assert again.manifest is not None and again.manifest.receipt_digests == wanted


def test_a_subclass_of_a_record_is_refused_however_deep() -> None:
    inputs = paired_inputs()
    given = inputs.evidence
    assert given is not None
    fake = _copy(given.receipts[0], AgreeableReceipt)
    changed = _with(given, "receipts", (fake, *given.receipts[1:]))
    with pytest.raises(ContractError, match="exactly a PredictionReceipt"):
        build_scorecard(paired_inputs(evidence=changed))


@pytest.mark.parametrize("render", [render_scorecard_markdown, render_scorecard_json])
def test_a_report_of_an_altered_scorecard_is_refused(render: Any) -> None:
    card = paired_card()
    decision = _with(card.tier_decision, "reasons", ())
    failed = replace(paired_inputs(), units=paired_inputs().units[:3])
    blocked = build_scorecard(failed)
    altered = _with(blocked, "tier_decision", decision)
    with pytest.raises(ContractError):
        render(altered)

    class Better(Scorecard):
        """A scorecard of another type."""

    with pytest.raises(ContractError, match="exactly a Scorecard"):
        render(_copy(card, Better))


def test_the_report_says_what_it_is_and_how_the_claim_is_checked() -> None:
    page = " ".join(render_scorecard_markdown(paired_card()).split())
    assert "This page restates a scorecard file." in page
    assert "`ud-sim predict study verify`" in page
