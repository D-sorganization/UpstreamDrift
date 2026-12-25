"""The registered noise ceiling, what the noise is made of, and the baseline (R5).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.noise_basis import null_change_sd
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.study_baseline import (
    feature_spreads,
)
from src.shared.python.prediction_validation.study_noise import (
    admitted_losses,
    null_changes,
)
from src.shared.python.prediction_validation.study_records import (
    ShotExclusion,
    StudyRecords,
)
from src.shared.python.prediction_validation.study_report import baseline_sentence
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    ScorecardVerdict,
    SplitRole,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_NOISE,
    HAND_SPEED_RANGE,
    NULL_CHANGE_SD,
    QUANTITIES,
    SPARE,
    ForgedStudy,
    FourQuantityPlant,
    draw,
    forged_and_scored,
    forged_study,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.test_one_wrong_shot import (
    with_value,
    wrong_model_study,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

FEATURE = "lead_hand_speed_at_impact"
OTHER = "peak_lead_hand_speed"
UNSIGNED = {
    "status": "draft",
    "signed_by": None,
    "signed_on": None,
    "pinned_digest": None,
}


def _signed(
    ceilings: Mapping[str, float | None] | None = None, **regression: Any
) -> PreRegistration:
    """Return the fixture rules, signed, with other ceilings or features."""
    body = rules().to_dict() | {"sign_off": UNSIGNED}
    if ceilings is not None:
        body["paired_study"]["max_noise_sd"] |= ceilings
    body["kinematic_regression"] |= regression
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    return PreRegistration.from_dict(signed)


def _ceilings(multiple: float) -> dict[str, float | None]:
    return {name: multiple * sd for name, sd in NULL_CHANGE_SD.items()}


def _study(directory: Path, document: PreRegistration, **changes: Any) -> ForgedStudy:
    return forged_study(
        directory,
        model=FourQuantityPlant(),
        document=document,
        plan=plan_for(document),
        **changes,
    )


def _basis_section(report: str) -> str:
    return report.split("### Null Change of Every Repeat Block")[1].split("\n#")[0]


# --- The ceiling ---------------------------------------------------------------------


def test_a_quantity_above_its_ceiling_is_blocked_by_name(tmp_path: Path) -> None:
    low = 0.3 * NULL_CHANGE_SD["club_speed"]
    study = _study(tmp_path, _signed({"club_speed": low}))
    result = study.score(study.seal())
    blockers = result.scorecard.quantity_blockers
    assert set(blockers) == {"club_speed"}
    reason = blockers["club_speed"]
    assert f"above the registered ceiling {low:g} m/s" in reason
    assert re.search(r"standard deviation 0\.\d+ m/s of its null changes", reason)
    assert result.scorecard.verdict is not ScorecardVerdict.PASSED
    table = _basis_section(result.report).splitlines()
    first = next(line for line in table if line.startswith("| cal-") or "G1-0" in line)
    cells = [cell.strip() for cell in first.strip("|").split("|")]
    assert cells[1 + list(QUANTITIES).index("club_speed")] == "blocked (0, 0)"
    assert re.fullmatch(r"[+-][\d.e+-]+ \(0, 0\)", cells[2])


def test_noise_above_every_ceiling_stops_the_sealing(tmp_path: Path) -> None:
    study = _study(tmp_path, _signed(_ceilings(0.3)))
    sealed = study.seal()
    assert sealed.manifest is None and len(sealed.blockers) == len(QUANTITIES)
    assert study.loads == 0
    # The noise was reported, so the rules it was reported under are written down.
    (written,) = tmp_path.glob("prediction-*")
    log = json.loads(written.read_text(encoding="utf-8"))
    assert [seal["manifest_digest"] for seal in log["seals"]] == [None]
    assert log["openings"] == log["records"] == []
    # What the noise is made of is calibration data, and a person has to look at it.
    blocks = len(study.inputs.plan.repeat_blocks)
    assert len(sealed.repeat_blocks) == blocks * len(QUANTITIES)


def test_an_open_ceiling_cannot_be_signed_or_loaded_as_signed() -> None:
    body = rules().to_dict() | {"sign_off": UNSIGNED}
    body["paired_study"]["max_noise_sd"]["ball_speed"] = None
    draft = PreRegistration.from_dict(body)
    assert draft.open_noise_ceilings == ("ball_speed",)
    with pytest.raises(PreRegistrationError, match="max_noise_sd is null for"):
        signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    edited = body | {
        "sign_off": {
            "status": "signed",
            "signed_by": "Rowan Achterberg",
            "signed_on": "2026-12-24",
            "pinned_digest": draft.body_digest(),
        }
    }
    with pytest.raises(PreRegistrationError, match="max_noise_sd is null for"):
        PreRegistration.from_dict(edited).verify_pin()


def test_the_committed_draft_leaves_every_ceiling_to_the_owner() -> None:
    draft = load_preregistration()
    assert not draft.is_signed
    assert set(draft.open_noise_ceilings) == set(draft.scored_quantities)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), "0.2", True])
def test_a_ceiling_is_a_positive_number(bad: Any) -> None:
    body = rules().to_dict() | {"sign_off": UNSIGNED}
    body["paired_study"]["max_noise_sd"]["club_speed"] = bad
    with pytest.raises(PreRegistrationError, match="max_noise_sd"):
        PreRegistration.from_dict(body)


def test_a_ceiling_for_every_scored_quantity_and_no_other() -> None:
    body = rules().to_dict() | {"sign_off": UNSIGNED}
    del body["paired_study"]["max_noise_sd"]["club_speed"]
    with pytest.raises(PreRegistrationError, match="max_noise_sd"):
        PreRegistration.from_dict(body)


# --- Mistakes and choices inside the ranges ------------------------------------------


@pytest.mark.parametrize(
    ("value", "blocked"), [(15.0, True), (44.0, False), (54.0, False), (60.0, False)]
)
def test_a_wrong_club_speed_inside_the_range_validates_nothing(
    tmp_path: Path, value: float, blocked: bool
) -> None:
    (tmp_path / "correct").mkdir()
    correct = wrong_model_study(tmp_path / "correct", 60000)
    honest = correct.score(correct.seal()).scorecard
    study = wrong_model_study(tmp_path, 60000)
    with_value(study, value, ("club_speed",))
    card = study.score(study.seal()).scorecard
    assert card.tier_decision.tier is not ClaimTier.VALIDATED
    reason = card.quantity_blockers.get("club_speed")
    assert (reason is not None) == blocked
    if reason is not None:
        assert "above the registered ceiling" in reason
        return
    verdicts = [
        {item.quantity: item.verdict for item in one.quantities}
        for one in (honest, card)
    ]
    assert verdicts[0] == verdicts[1]


def _leave_out_the_calm_shots(study: ForgedStudy) -> None:
    """Exclude two spare shots per visit so that the visits of a block move apart."""
    plan, records = study.inputs.plan, study.inputs.calibration
    value = {(m.shot_id, m.quantity): m.value for m in records.measurements}
    chosen = []
    for block in plan.repeat_blocks:
        for quantity in QUANTITIES:
            visits = [
                sorted(
                    block.shot_ids(plan.reference_shaft_id, visit),
                    key=lambda shot, q=quantity: value[shot, q],
                )
                for visit in (0, 1)
            ]
            means = [np.mean([value[s, quantity] for s in shots]) for shots in visits]
            low, high = visits if means[0] < means[1] else visits[::-1]
            chosen += [
                ShotExclusion(shot, quantity, "missing_quantity")
                for shot in (*low[-SPARE:], *high[:SPARE])
            ]
    gone = {(item.shot_id, item.quantity) for item in chosen}
    left = tuple(m for m in records.measurements if (m.shot_id, m.quantity) not in gone)
    study.change(
        data_manifest=replace(study.inputs.data_manifest, exclusions=tuple(chosen)),
        calibration=replace(records, measurements=left),
    )


def test_chosen_spare_shots_are_counted_and_meet_the_ceiling(tmp_path: Path) -> None:
    honest = _study(tmp_path, _signed(_ceilings(1.5)))
    assert honest.seal().manifest is not None
    chosen = _study(tmp_path / "chosen", _signed(_ceilings(1.5)))
    _leave_out_the_calm_shots(chosen)
    sealed = chosen.seal()
    assert sealed.manifest is None
    assert all("above the registered ceiling" in reason for reason in sealed.blockers)
    # No repeat block is lost, so only these counts show the choice.
    assert {item.excluded for item in sealed.repeat_blocks} == {(SPARE, SPARE)}
    assert all(item.change is not None for item in sealed.repeat_blocks)


def test_the_report_counts_the_excluded_shots_of_each_visit(tmp_path: Path) -> None:
    study = _study(tmp_path, rules())
    plan = study.inputs.plan
    second = plan.repeat_blocks[3].shot_ids(plan.reference_shaft_id, 1)
    dropped = ShotExclusion(second[0], "club_speed", "missing_quantity")
    records = study.inputs.calibration
    study.change(
        data_manifest=replace(study.inputs.data_manifest, exclusions=(dropped,)),
        calibration=replace(
            records,
            measurements=tuple(
                m
                for m in records.measurements
                if (m.shot_id, m.quantity) != (dropped.shot_id, dropped.quantity)
            ),
        ),
    )
    result = study.score(study.seal())
    rows = [
        line
        for line in _basis_section(result.report).splitlines()
        if line.startswith(f"| {plan.repeat_blocks[3].block_id} |")
    ]
    assert len(rows) == 1 and rows[0].count("(0, 1)") == 1
    assert _basis_section(result.report).count("(0, 1)") == 1


@pytest.mark.parametrize(
    ("planned", "admitted"), [(0, 0), (1, 0), (12, 2), (15, 3), (24, 4), (36, 7)]
)
def test_how_many_repeat_blocks_the_registered_yield_lets_go(
    planned: int, admitted: int
) -> None:
    assert admitted_losses(planned, 0.8) == admitted


# --- The regression baseline ---------------------------------------------------------


def _two_features() -> PreRegistration:
    names = [FEATURE, OTHER]
    return _signed(
        features=names,
        feature_units=dict.fromkeys(names, "m/s"),
        feature_ranges=dict.fromkeys(names, HAND_SPEED_RANGE),
    )


def _with_other(records: StudyRecords, constant: bool) -> StudyRecords:
    rng = np.random.default_rng(5)
    kinematics = {
        shot: {
            FEATURE: values[FEATURE],
            OTHER: 10.2 if constant else 10.2 + HAND_SPEED_NOISE * rng.normal(),
        }
        for shot, values in records.kinematics.items()
    }
    units = dict.fromkeys((FEATURE, OTHER), "m/s")
    return replace(records, kinematics=kinematics, kinematic_units=units)


def test_a_constant_calibration_column_leaves_no_baseline(tmp_path: Path) -> None:
    study = _study(tmp_path, _two_features())
    records = study.inputs.calibration
    study.change(calibration=_with_other(records, constant=False))
    assert study.seal().manifest is not None
    broken = _study(tmp_path / "constant", _two_features())
    broken.change(calibration=_with_other(records, constant=True))
    sealed = broken.seal()
    assert sealed.manifest is None and len(sealed.blockers) == len(QUANTITIES)
    for reason in sealed.blockers:
        assert OTHER in reason and FEATURE not in reason
        assert "no regression baseline" in reason


def test_a_constant_held_out_column_leaves_no_baseline(tmp_path: Path) -> None:
    """One cell copied down a column would make the regression predict no change."""
    study = _study(tmp_path, _two_features())
    study.change(calibration=_with_other(study.inputs.calibration, constant=False))
    records = _with_other(study.held_out, constant=True)
    first = records.measurements[0]
    block = f"{first.block_id}/{first.condition_id}/"
    dropped = min(s for s in study.inputs.plan.warm_up_ids if s.startswith(block))
    # A record of a warm-up shot, which needs no kinematics, changes nothing.
    extra = replace(first, measurement_id=f"{dropped}#{first.quantity}")
    study.held_out = replace(records, measurements=(*records.measurements, extra))
    sealed = study.seal()
    result = study.score(sealed)
    assert result.scorecard.verdict is ScorecardVerdict.BLOCKED
    assert "one single value over both visits of each scored pair" in result.report
    assert f"{OTHER} of golfer G1" in result.report
    assert f"{FEATURE} of golfer G1" not in result.report
    varying = _study(tmp_path / "varying", _two_features())
    (tmp_path / "varying").mkdir()
    varying.change(calibration=study.inputs.calibration)
    varying.held_out = _with_other(varying.held_out, constant=False)
    card = varying.score(varying.seal()).scorecard
    assert card.quantities and not card.quantity_blockers


def test_a_coarsely_recorded_feature_keeps_its_spread(tmp_path: Path) -> None:
    """Rounding to a coarse bin must not collapse the spread to zero.

    More than half of a shaft's shots then share one value, so the median
    absolute deviation is zero; the spread that decides how far a held-out
    swing may be must still be the shots' own spread, not zero. The step is
    2.5 standard deviations of the feature, which leaves about four shots in
    five on one value. A step so coarse that fewer than one shot in ten
    leaves that value is reported at the seal instead, because nothing then
    tells variation from wild shots (``test_kinematic_columns.py``).
    """
    study = _study(tmp_path, rules())
    records = study.inputs.calibration
    coarse = {
        shot: {FEATURE: round(values[FEATURE] * 4) / 4}
        for shot, values in records.kinematics.items()
    }
    values, counts = np.unique(
        [row[FEATURE] for row in coarse.values()], return_counts=True
    )
    assert counts.max() > counts.sum() / 2
    centre, spread = feature_spreads(records.measurements, coarse, [FEATURE])["G1"]
    coarse_values = np.array([row[FEATURE] for row in coarse.values()])
    assert spread[0] == pytest.approx(coarse_values.std(), rel=0.25)
    assert spread[0] > 0.0
    assert centre[0] == pytest.approx(coarse_values.mean(), abs=0.05)


@pytest.mark.parametrize("ceiling", [45.0, 1e6])
def test_a_ceiling_wider_than_the_plausible_range_cannot_be_signed(
    ceiling: float,
) -> None:
    """A ceiling at or above the whole plausible range can never block.

    The club_speed range is 15 to 60 m/s, a width of 45 m/s, and the largest
    standard deviation a null change of values in it can take is that width.
    """
    with pytest.raises(PreRegistrationError, match="can never be exceeded"):
        _signed({"club_speed": ceiling})


def test_one_wild_calibration_shot_does_not_widen_the_spread(tmp_path: Path) -> None:
    study = _study(tmp_path, rules())
    records = study.inputs.calibration
    shot = next(iter(records.kinematics))
    values = records.kinematics[shot]
    wild = {**records.kinematics, shot: {FEATURE: 10.0 * values[FEATURE]}}
    honest, other = (
        feature_spreads(records.measurements, kinematics, [FEATURE])["G1"]
        for kinematics in (records.kinematics, wild)
    )
    assert honest[1] == pytest.approx(HAND_SPEED_NOISE, rel=0.1)
    assert other[1] == pytest.approx(honest[1], rel=0.02)
    assert other[0] == pytest.approx(honest[0], abs=0.01 * HAND_SPEED_NOISE)


@pytest.mark.parametrize(
    ("share", "words"),
    [
        (None, "no more than beating no change"),
        (-3.0, "no more than beating no change"),
        (0.0999, "no more than beating no change"),
        (0.1, "explains 10% of the measured changes"),
        (0.42, "explains 42% of the measured changes"),
    ],
)
def test_the_strength_of_the_baseline_is_said_in_words(
    share: float | None, words: str
) -> None:
    assert words in baseline_sentence("club_speed", share)


def test_the_report_says_that_this_baseline_explains_nothing() -> None:
    # The hand speed of the fixture does not depend on the shaft.
    report = forged_and_scored()[2].report
    section = report.split("## Strength of the Kinematic Regression")[1]
    section = section.split("\n#")[0]
    assert section.count("no more than beating no change") == len(QUANTITIES)


def test_what_one_shot_entered_as_zero_did_to_the_noise() -> None:
    """The runbook and the draft say 6.2 times for club speed; now it is refused."""
    document = rules()
    plan = plan_for(document)
    ratios = []
    for seed in range(12):
        calibration = draw(plan, SplitRole.CALIBRATION, ManufacturedPlant(), seed)
        hit = plan.repeat_blocks[seed].shot_ids("ref")[3]
        shots = tuple(
            replace(m, value=0.0) if m.shot_id == hit else m
            for m in calibration.measurements
        )
        noise = null_change_sd(null_changes(plan, shots, "club_speed"))
        ratios.append(noise / NULL_CHANGE_SD["club_speed"])
    assert sum(ratios) / len(ratios) == pytest.approx(6.2, abs=0.15)


GROSS = [(name, value) for name in ("club_speed", "ball_speed") for value in (0.0, 1e6)]


@pytest.mark.parametrize(("name", "value"), GROSS)
def test_a_gross_repeat_block_entry_reaches_no_verdict(
    tmp_path: Path, name: str, value: float
) -> None:
    """The range refuses the entry; if a range admitted it, the ceiling would block it.

    No rule compares the shot with the other shots of its block, so a real mishit is
    never refused for being unlike them.
    """
    study = _study(tmp_path, rules())
    shot = with_value(study, value, (name,))
    with pytest.raises(ContractError) as refused:
        study.seal()
    assert f"{shot}: {name} {value:g} m/s lies outside" in str(refused.value)
    assert not any(tmp_path.glob("prediction-*"))

    body = rules().to_dict() | {"sign_off": UNSIGNED}
    body["plausible_ranges"][name] = {"lowest": -1.0, "highest": 1e7}
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    (tmp_path / "wide").mkdir()
    wide = _study(tmp_path / "wide", PreRegistration.from_dict(signed))
    with_value(wide, value, (name,))
    result = wide.score(wide.seal())
    assert "above the registered ceiling" in result.scorecard.quantity_blockers[name]
    assert name not in {item.quantity for item in result.scorecard.quantities}
    assert result.scorecard.verdict is not ScorecardVerdict.PASSED
