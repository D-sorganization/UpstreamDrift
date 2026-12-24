"""Rules changed after a seal reported the calibration noise are said (#17187).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation import paired_study
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.noise_ceilings import NoiseCeilingBasis
from src.shared.python.prediction_validation.paired_study import StudyResult
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.report import render_scorecard_markdown
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    build_scorecard,
)
from src.shared.python.prediction_validation.sealed_rules import (
    RuleChange,
    RuleChangeKind,
    SealEntry,
    rule_changes,
)
from src.shared.python.prediction_validation.sealing import (
    UNBLINDING_LOG_NAME,
    EvidenceUse,
)
from src.shared.python.prediction_validation.vocabulary import ScorecardVerdict
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_RANGE,
    NULL_CHANGE_SD,
    ForgedStudy,
    forged_study,
    plan_for,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

A, B, C = "aa" * 32, "bb" * 32, "cc" * 32
SPEED, PEAK = "lead_hand_speed_at_impact", "peak_lead_hand_speed"
HEADING = "## Rules Changed After an Earlier Seal"
Edit = Callable[[dict[str, Any]], object]


def _document(edit: Edit = lambda body: None) -> PreRegistration:
    """Return the fixture rules, signed after ``edit``."""
    body = rules().to_dict()
    edit(body)
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    return PreRegistration.from_dict(signed)


def _ceiling(multiple: float) -> Edit:
    """Return the edit that puts the back spin ceiling at a multiple of the noise."""
    value = multiple * NULL_CHANGE_SD["back_spin"]
    return lambda body: body["paired_study"]["max_noise_sd"].update(back_spin=value)


def _two_features(body: dict[str, Any]) -> None:
    body["kinematic_regression"].update(
        features=[SPEED, PEAK],
        feature_units=dict.fromkeys((SPEED, PEAK), "m/s"),
        feature_ranges=dict.fromkeys((SPEED, PEAK), HAND_SPEED_RANGE),
    )


def _study(directory: Path, document: PreRegistration) -> ForgedStudy:
    study = forged_study(directory, document=document, plan=plan_for(document))
    if PEAK in document.kinematic_regression.features:
        given = study.inputs.calibration
        rows = {
            shot: row | {PEAK: row[SPEED] + 0.01 * (index % 7)}
            for index, (shot, row) in enumerate(given.kinematics.items())
        }
        units = dict.fromkeys((SPEED, PEAK), "m/s")
        study.change(calibration=replace(given, kinematics=rows, kinematic_units=units))
    return study


def _second_result(directory: Path, first: Edit, second: Edit) -> StudyResult:
    """Seal under the first rules, then seal and score under the second ones."""
    _study(directory, _document(first)).seal()
    study = _study(directory, _document(second))
    return study.score(study.seal())


def _said(result: StudyResult) -> list[tuple[str, str]]:
    changes = result.scorecard.rule_changes
    return [(change.kind.value, change.name) for change in changes]


# --- What the scorecard and the report say -------------------------------------------


def test_a_ceiling_raised_after_a_seal_is_said(tmp_path: Path) -> None:
    result = _second_result(tmp_path, _ceiling(0.3), _ceiling(1.5))
    earlier = _document(_ceiling(0.3)).body_digest()
    assert _said(result) == [
        ("document_changed", earlier),
        ("ceiling_raised", "back_spin"),
    ]
    change = result.scorecard.rule_changes[1]
    low, high = (k * NULL_CHANGE_SD["back_spin"] for k in (0.3, 1.5))
    assert (change.before, change.after) == pytest.approx((low, high))
    section = result.report.split(HEADING)[1].split("\n## ")[0]
    assert (
        f"The noise ceiling of back spin was raised from {low:g} to {high:g} rad/s "
        "after an earlier seal of this study had reported the noise of its calibration "
        "data."
    ) in section
    assert "this ceiling bounded nothing" in section and earlier in section
    # No held-out value was read before the second seal.
    assert result.unblinding.evidence_use is EvidenceUse.CONFIRMATORY


def test_a_seal_that_the_noise_stopped_counts_as_well(tmp_path: Path) -> None:
    def low(body: dict[str, Any]) -> None:
        ceilings = {name: 0.3 * sd for name, sd in NULL_CHANGE_SD.items()}
        body["paired_study"]["max_noise_sd"].update(ceilings)

    first = _study(tmp_path, _document(low)).seal()
    assert first.manifest is None and first.blockers
    study = _study(tmp_path, _document())
    sealed = study.seal()
    raised = [c.name for c in sealed.rule_changes if c.kind.value == "ceiling_raised"]
    assert raised == sorted(NULL_CHANGE_SD)
    assert study.score(sealed).scorecard.rule_changes == sealed.rule_changes


def _wrong_condition(study: ForgedStudy) -> None:
    conditions = {name: dict(row) for name, row in study.inputs.conditions.items()}
    del conditions["long"]["static_loft_rad"]
    study.change(conditions=conditions)


def _interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(paired_study, "predict_targets", stop)


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_seal_that_fails_after_the_noise_was_shown_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    interrupted: bool,
) -> None:
    first = _study(tmp_path, _document(_ceiling(0.3)))
    with monkeypatch.context() as patch:
        if interrupted:
            _interrupt(patch)
        else:
            _wrong_condition(first)
        with pytest.raises(KeyboardInterrupt if interrupted else ContractError):
            first.seal()
    assert "is above the registered ceiling" in caplog.text
    study = _study(tmp_path, _document(_ceiling(1.5)))
    result = study.score(study.seal())
    assert [kind for kind, _ in _said(result)] == ["document_changed", "ceiling_raised"]
    assert result.unblinding.evidence_use is EvidenceUse.CONFIRMATORY


def test_the_noise_is_not_shown_if_the_log_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(*_: object) -> None:
        raise OSError("no space left")

    monkeypatch.setattr(paired_study, "record_seal", full)
    study = _study(tmp_path, _document(_ceiling(0.3)))
    with pytest.raises(OSError, match="^no space left$"):
        study.seal()
    assert "standard deviation" not in caplog.text


def test_a_seal_names_the_entry_written_before_the_warning(tmp_path: Path) -> None:
    study = _study(tmp_path, _document(_ceiling(0.3)))
    sealed = study.seal()
    log = json.loads((tmp_path / UNBLINDING_LOG_NAME).read_text("utf-8"))
    assert sealed.manifest is not None
    digest = sealed.manifest.manifest_digest
    assert [entry["manifest_digest"] for entry in log["seals"]] == [None, digest]
    assert sealed.manifest.prior_unblinding_digest is not None
    assert study.score(sealed).scorecard.rule_changes == ()


def test_a_lowered_ceiling_and_a_removed_feature_are_said(tmp_path: Path) -> None:
    def both(body: dict[str, Any]) -> None:
        _two_features(body)
        _ceiling(9.5)(body)

    result = _second_result(tmp_path, both, _ceiling(1.5))
    assert _said(result)[1:] == [
        ("ceiling_lowered", "back_spin"),
        ("feature_removed", PEAK),
    ]
    assert "The noise ceiling of back spin was lowered from" in result.report
    feature = "The kinematic feature peak lead hand speed was removed from"
    assert feature in result.report
    assert "bounded nothing" not in result.report


def test_unchanged_rules_leave_nothing_to_say(tmp_path: Path) -> None:
    result = _second_result(tmp_path, _ceiling(1.5), _ceiling(1.5))
    assert result.scorecard.rule_changes == ()
    assert HEADING not in result.report


def test_a_log_with_other_rules_than_the_study_is_refused(tmp_path: Path) -> None:
    # A ceiling above the noise, so that each seal gives one entry.
    _study(tmp_path, _document(_ceiling(9.5))).seal()
    study = _study(tmp_path, _document())
    sealed = study.seal()
    path = tmp_path / UNBLINDING_LOG_NAME
    log = json.loads(path.read_text(encoding="utf-8"))
    assert [len(seal["rule_changes"]) for seal in log["seals"]] == [0, 2]
    kept = log["seals"][1]

    def refused(seals: list[dict[str, Any]], reason: str) -> None:
        path.write_text(json.dumps(log | {"seals": seals}), encoding="utf-8")
        with pytest.raises(ScoringRefusedError, match=reason):
            study.score(sealed)
        assert study.loads == 0

    first, last = log["seals"]
    refused([first, kept | {"rule_changes": []}], "other changes of the rules")
    # Without the first seal the changes are none, but the second seal names it.
    refused([kept | {"rule_changes": []}], "does not contain the entries")
    ceilings = last["max_noise_sd"]
    as_before = first | {"manifest_digest": kept["manifest_digest"]}
    assert as_before["max_noise_sd"] != ceilings
    refused([first, as_before], "states other rules for this seal")


def _without_own_entry(log: dict[str, Any]) -> None:
    del log["seals"][-1]
    log["openings"] = log["records"] = []


def _without_changes(log: dict[str, Any]) -> None:
    log["seals"][-1]["rule_changes"] = []


def _with_earlier_rules(log: dict[str, Any]) -> None:
    """Give the entry of the seal the rules of the first one, so nothing changed."""
    first, last = log["seals"][0], log["seals"][-1]
    log["seals"][-1] = first | {"manifest_digest": last["manifest_digest"]}


@pytest.mark.parametrize(
    "edit",
    [None, "truncated", _without_own_entry, _without_changes, _with_earlier_rules],
)
def test_a_scorecard_built_on_a_refused_log_is_blocked_and_says_so(
    tmp_path: Path, edit: Callable[[dict[str, Any]], None] | str | None
) -> None:
    result = _second_result(tmp_path, _ceiling(9.5), _ceiling(1.5))
    path = tmp_path / UNBLINDING_LOG_NAME
    text = path.read_text(encoding="utf-8")
    if edit is None:
        path.unlink()
    elif isinstance(edit, str):
        path.write_text(text[: len(text) // 2], encoding="utf-8")
    else:
        log = json.loads(text)
        edit(log)
        path.write_text(json.dumps(log), encoding="utf-8")
    scorecard = build_scorecard(result.scorecard_inputs)
    assert scorecard.verdict is ScorecardVerdict.BLOCKED
    assert scorecard.quantities == () and scorecard.supported_claims == ()
    assert any(re.search("unblinding.log", reason) for reason in scorecard.blockers)
    assert scorecard.rule_changes is None
    assert Scorecard.from_dict(scorecard.to_dict()) == scorecard
    section = render_scorecard_markdown(scorecard).split(HEADING)[1]
    assert "The record of rule changes could not be read" in section


def test_a_scored_card_cannot_lack_the_record_of_changes(tmp_path: Path) -> None:
    result = _second_result(tmp_path, _ceiling(1.5), _ceiling(1.5))
    document = result.scorecard.to_dict() | {"rule_changes": None}
    with pytest.raises(ContractError, match="nothing is scored"):
        Scorecard.from_dict(document)


# --- The records ---------------------------------------------------------------------


def _entry(digest: str, ceilings: Mapping[str, float], **changes: Any) -> SealEntry:
    fields: dict[str, Any] = {
        "study_id": "study",
        "manifest_digest": digest,
        "preregistration_digest": digest,
        "export_digests": (C,),
        "max_noise_sd": ceilings,
        "noise_ceiling_basis": NoiseCeilingBasis.without_pilot(decided=True),
        "kinematic_features": (SPEED,),
    }
    return SealEntry(**(fields | changes))


def test_every_earlier_seal_counts_and_not_only_the_last() -> None:
    first = _entry(A, {"back_spin": 15.0})
    second = _entry(B, {"back_spin": 143.0})
    third = _entry(C, {"back_spin": 143.0}, kinematic_features=(PEAK,))
    found = rule_changes(third, (first, second))
    raised = RuleChange(RuleChangeKind.CEILING_RAISED, "back_spin", 15.0, 143.0)
    assert raised in found and len(found) == len(set(found)) == 5
    assert raised.sentence().startswith(
        "The noise ceiling of back spin was raised from 15 to 143 rad/s after an "
        "earlier seal of this study had reported the noise of its calibration data."
    )


def test_a_renamed_study_with_the_same_exports_is_the_same_study() -> None:
    first = _entry(A, {"back_spin": 15.0})
    now = _entry(B, {"back_spin": 20.0}, study_id="renamed")
    assert [c.kind.value for c in rule_changes(now, (first,))][1:] == ["ceiling_raised"]
    other = _entry(B, {"back_spin": 20.0}, study_id="renamed", export_digests=(A,))
    assert rule_changes(other, (first,)) == ()


def test_added_and_removed_quantities_are_said() -> None:
    first = _entry(A, {"back_spin": 15.0})
    now = _entry(B, {"club_speed": 0.3})
    texts = [change.sentence() for change in rule_changes(now, (first,))[1:]]
    assert "back spin was removed" in texts[0] and "15 rad/s" in texts[0]
    assert "club speed" in texts[1] and "0.3 m/s, was added" in texts[1]


@pytest.mark.parametrize(
    "fields",
    [
        ("ceiling_raised", "back_spin", 143.0, 15.0),
        ("ceiling_lowered", "back_spin", 15.0, 143.0),
        ("ceiling_raised", "back_spin", 15.0, 15.0),
        ("ceiling_raised", "back_spin", None, 15.0),
        ("ceiling_raised", "peak_lead_hand_speed", 1.0, 2.0),
        ("feature_removed", "peak_lead_hand_speed", 1.0, None),
        ("document_changed", "no digest", None, None),
        ("renamed", "back_spin", None, None),
    ],
)
def test_a_change_that_contradicts_itself_is_refused(fields: tuple[Any, ...]) -> None:
    with pytest.raises(ContractError):
        RuleChange(*fields)


def test_a_scorecard_document_needs_the_field(tmp_path: Path) -> None:
    result = _second_result(tmp_path, _ceiling(0.3), _ceiling(1.5))
    document = result.scorecard.to_dict()
    assert Scorecard.from_dict(document) == result.scorecard
    del document["rule_changes"]
    with pytest.raises(ContractError, match="rule_changes"):
        Scorecard.from_dict(document)
