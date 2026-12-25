"""Units and range of the kinematics, and the yield of repeat blocks (review R4).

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

import numpy as np
import pytest

from src.shared.python.prediction_validation import prerequisites
from src.shared.python.prediction_validation.calibration import CalibrationSettings
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.open_data.kinematic_features import (
    FEATURE_UNITS,
)
from src.shared.python.prediction_validation.paired_study import StudyResult
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.sealing import read_unblinding_log
from src.shared.python.prediction_validation.study_baseline import far_features
from src.shared.python.prediction_validation.study_predictions import check_seal
from src.shared.python.prediction_validation.study_records import (
    ShotExclusion,
    StudyRecords,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ClaimTier,
    ScorecardVerdict,
    SplitRole,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_NOISE,
    QUANTITIES,
    ForgedStudy,
    FourQuantityPlant,
    forged_study,
    plan_for,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

FEATURE = "lead_hand_speed_at_impact"


def _study(directory: Path, **changes: Any) -> ForgedStudy:
    return forged_study(directory, model=FourQuantityPlant(), **changes)


def _signed(feature_range: float | None = None, **paired: float) -> PreRegistration:
    """Return the fixture rules with other values for the paired study.

    With ``feature_range`` the plausible range is that wide on both sides of zero, so
    that a slip reaches the check of the distance.
    """
    body = rules().to_dict()
    if feature_range is not None:
        wide = {"lowest": -feature_range, "highest": feature_range}
        body["kinematic_regression"]["feature_ranges"] = {FEATURE: wide}
    body["paired_study"] = {**body["paired_study"], **paired}
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    return PreRegistration.from_dict(signed)


def _any_range(directory: Path, **changes: Any) -> ForgedStudy:
    """Return a study in which no feature value is implausible."""
    return _study(directory, document=_signed(feature_range=1e6), **changes)


def _moved(
    records: StudyRecords, change: Callable[[str, float], float]
) -> StudyRecords:
    """Return ``records`` with ``change(shot, value)`` as every feature value."""
    kinematics = {
        shot: {name: change(shot, value) for name, value in values.items()}
        for shot, values in records.kinematics.items()
    }
    return replace(records, kinematics=kinematics)


def _numbers_of(result: StudyResult, quantity: str) -> list[str]:
    """Return the numbers of the noise line and the section of one quantity."""
    lines = [
        line
        for line in result.report.splitlines()
        if line.startswith(f"- {quantity}: ") and "planned repeat blocks" not in line
    ]
    return [line for line in lines if re.search(r"\d", line)]


# --- Finding 1: units and range ------------------------------------------------------


@pytest.mark.parametrize("role", ["calibration", "held_out"])
def test_a_feature_in_another_unit_is_refused_by_name(
    tmp_path: Path, role: str
) -> None:
    study = _study(tmp_path)
    if role == "calibration":
        wrong = replace(study.inputs.calibration, kinematic_units={FEATURE: "mph"})
        study.change(calibration=wrong)
        with pytest.raises(ContractError, match=f"{FEATURE} is recorded in 'mph'"):
            study.seal()
        return
    sealed = study.seal()
    study.held_out = replace(study.held_out, kinematic_units={FEATURE: "mph"})
    with pytest.raises(ContractError, match=f"{FEATURE} is recorded in 'mph'"):
        study.score(sealed)
    log = read_unblinding_log(tmp_path)
    assert log is not None and log.records == ()


def test_the_unit_is_part_of_what_was_read(tmp_path: Path) -> None:
    records = _study(tmp_path).held_out
    other = replace(records, kinematic_units={FEATURE: "mph"})
    assert other.digest() != records.digest()
    with pytest.raises(ContractError, match="one unit for each"):
        replace(records, kinematic_units={})


@pytest.mark.parametrize("factor", [2.237, 0.0, 1000.0])
def test_a_silent_unit_slip_blocks_every_quantity(
    tmp_path: Path, factor: float
) -> None:
    # Both visits of a block slip alike, so their difference alone looks harmless.
    study = _any_range(tmp_path)
    sealed = study.seal()
    study.held_out = _moved(study.held_out, lambda _, value: factor * value)
    result = study.score(sealed)
    card = result.scorecard
    assert card.verdict is ScorecardVerdict.BLOCKED and card.quantities == ()
    assert card.tier_decision.tier is not ClaimTier.VALIDATED
    assert {reason.split(":")[0] for reason in card.blockers} == set(QUANTITIES)
    assert all(FEATURE in reason and "block" in reason for reason in card.blockers)


def test_one_visit_out_of_range_is_named(tmp_path: Path) -> None:
    study = _study(tmp_path)
    sealed = study.seal()
    block = study.inputs.plan.blocks_of(SplitRole.HELD_OUT)[0]
    shots = set(block.shot_ids("long", 0))
    far = 9.0 * HAND_SPEED_NOISE
    study.held_out = _moved(
        study.held_out, lambda shot, value: value + far * (shot in shots)
    )
    card = study.score(sealed).scorecard
    assert card.verdict is ScorecardVerdict.BLOCKED
    assert all(f"block {block.block_id}, shaft long" in item for item in card.blockers)


@pytest.mark.parametrize("shift", [-5.0, 5.0])
def test_a_shaft_that_shifts_the_swing_by_five_deviations_is_scored(
    tmp_path: Path, shift: float
) -> None:
    study = _study(tmp_path)
    sealed = study.seal()
    study.held_out = _moved(
        study.held_out,
        lambda shot, value: value + shift * HAND_SPEED_NOISE * ("ref" not in shot),
    )
    card = study.score(sealed).scorecard
    assert card.verdict is not ScorecardVerdict.BLOCKED
    assert not card.quantity_blockers


@pytest.mark.parametrize(
    ("factor", "variation", "found"),
    [(0.0, 0.12, True), (0.0, 0.13, False), (2.237, 0.15, True), (2.237, 0.16, False)],
)
def test_how_variable_a_feature_may_be_for_a_slip_to_be_found(
    tmp_path: Path, factor: float, variation: float, found: bool
) -> None:
    study = _study(tmp_path)
    sealed = study.seal().manifest
    assert sealed is not None
    visit = study.held_out.measurements[:1]
    kinematics = {visit[0].shot_id: {FEATURE: factor}}
    spread = (np.array([1.0]), np.array([variation]))
    model = sealed.baseline_regressions["club_speed"]
    limit = rules().paired_study.max_feature_distance
    far = far_features(model, visit, kinematics, spread, limit)
    assert far == ((FEATURE,) if found else ())


#: Studies per scenario, and how many of them are blocked for their kinematics. The
#: draft rationale quotes these counts.
RANGE_STUDIES = 10
SHOT_SD = HAND_SPEED_NOISE
#: The hand speed of 9.5 m/s follows the club speed of about 45 m/s.
FOLLOWS = 0.2


def _follows_the_shaft(records: StudyRecords, rng: np.random.Generator) -> StudyRecords:
    """Let the feature carry each shot's club speed, as one that drives it would."""
    speed = {
        item.shot_id: item.value
        for item in records.measurements
        if item.quantity == "club_speed"
    }
    return _moved(records, lambda shot, _: FOLLOWS * speed[shot] + 0.01 * rng.normal())


def _swings_differ(records: StudyRecords, rng: np.random.Generator) -> StudyRecords:
    """Shift the feature by 3 shot SDs per shaft and 1 per block, both random."""
    names = {tuple(shot.split("/")[:2]) for shot in records.kinematics}
    shafts = {shaft: 3.0 * rng.normal() for shaft in sorted({s for _, s in names})}
    blocks = {block: rng.normal() for block in sorted({b for b, _ in names})}
    return _moved(
        records,
        lambda shot, value: (
            value + SHOT_SD * (blocks[shot.split("/")[0]] + shafts[shot.split("/")[1]])
        ),
    )


def _as_drawn(records: StudyRecords, _: np.random.Generator) -> StudyRecords:
    return records


def _scaled(
    factor: float,
) -> Callable[[StudyRecords, np.random.Generator], StudyRecords]:
    """Return a silent unit slip of the held-out file."""
    return lambda records, _: _moved(records, lambda _shot, value: factor * value)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("honest", "slip", "blocked"),
    [
        (_as_drawn, _scaled(1.0), 0),
        (_swings_differ, _scaled(1.0), 0),
        (_follows_the_shaft, _scaled(1.0), 0),
        (_as_drawn, _scaled(2.237), RANGE_STUDIES),
        (_swings_differ, _scaled(2.237), RANGE_STUDIES),
        (_follows_the_shaft, _scaled(2.237), RANGE_STUDIES),
        (_as_drawn, _scaled(0.0), RANGE_STUDIES),
        (_swings_differ, _scaled(0.0), RANGE_STUDIES),
        (_follows_the_shaft, _scaled(0.0), RANGE_STUDIES),
        # A slip of five percent is no further than a honest shaft can move a swing.
        (_as_drawn, _scaled(1.05), 0),
    ],
)
def test_how_often_the_registered_distance_blocks_a_study(
    tmp_path: Path, honest: Any, slip: Any, blocked: int
) -> None:
    found = 0
    for seed in range(RANGE_STUDIES):
        rng = np.random.default_rng([17175, seed])
        study = _any_range(tmp_path / str(seed), seed=seed)
        study.directory.mkdir()
        study.change(calibration=honest(study.inputs.calibration, rng))
        sealed = study.seal()
        study.held_out = slip(honest(study.held_out, rng), rng)
        card = study.score(sealed).scorecard
        found += card.verdict is ScorecardVerdict.BLOCKED
        assert not card.quantity_blockers  # every quantity shares the feature
    assert found == blocked


# --- Findings 3 and 6: excluded repeat blocks, and no number for what is blocked -----


def _without_repeats(
    directory: Path, count: int, quantities: tuple[str | None, ...]
) -> ForgedStudy:
    """Return a study in which ``count`` repeat blocks lose all shots of a visit."""
    plan = plan_for(rules())
    dropped = [
        (shot, quantity)
        for block in plan.repeat_blocks[:count]
        for shot in block.shot_ids(plan.reference_shaft_id, 0)
        for quantity in quantities
    ]
    study = _study(
        directory,
        plan=plan,
        exclusions=[
            ShotExclusion(
                shot, quantity, "missing_quantity" if quantity else "unregistered_shot"
            )
            for shot, quantity in dropped
        ],
    )
    gone = {
        f"{shot}#{name}"
        for shot, quantity in dropped
        for name in ((quantity,) if quantity else QUANTITIES)
    }
    calibration = study.inputs.calibration
    kept = tuple(
        item for item in calibration.measurements if item.measurement_id not in gone
    )
    shots = {item.shot_id for item in kept}
    study.change(
        calibration=replace(
            calibration,
            measurements=kept,
            kinematics={
                shot: values
                for shot, values in calibration.kinematics.items()
                if shot in shots
            },
        )
    )
    return study


#: One lost block of twelve keeps 11/12, three keep 9/12, below the registered 0.8.
FREEDOM = {"min_null_change_degrees_of_freedom": 2}


def test_too_few_repeat_blocks_for_one_quantity_block_that_quantity(
    tmp_path: Path,
) -> None:
    document = _signed(**FREEDOM)
    study = _without_repeats(tmp_path, 3, ("ball_speed",))
    plan = plan_for(document)
    study.change(
        preregistration=document,
        plan=plan,
        data_manifest=replace(
            study.inputs.data_manifest, plan_digest=plan.body_digest()
        ),
    )
    result = study.score(study.seal())
    card = result.scorecard
    assert set(card.quantity_blockers) == {"ball_speed"}
    reason = card.quantity_blockers["ball_speed"]
    lost = [block.block_id for block in plan.repeat_blocks[:3]]
    assert "0.8" in reason and all(name in reason for name in lost)
    assert {item.quantity for item in card.quantities} == set(QUANTITIES) - {
        "ball_speed"
    }
    assert "ball_speed" not in {claim.quantity for claim in card.supported_claims}
    assert card.verdict is ScorecardVerdict.FAILED
    assert card.tier_decision.tier is not ClaimTier.VALIDATED
    assert _numbers_of(result, "ball_speed") == []
    assert _numbers_of(result, "club_speed")
    for name in lost:
        assert f"- {name}: " in result.report
    assert "missing_quantity (ball_speed)" in result.report
    assert type(card).from_dict(card.to_dict()) == card


def test_too_few_repeat_blocks_for_every_quantity_stop_the_sealing(
    tmp_path: Path,
) -> None:
    sealed = _without_repeats(tmp_path, 3, (None,)).seal()
    assert sealed.manifest is None and sealed.receipts == ()
    assert len(sealed.blockers) == len(QUANTITIES)


def test_the_noise_of_a_blocked_study_is_not_in_its_report(tmp_path: Path) -> None:
    study = _any_range(tmp_path)
    sealed = study.seal()
    study.held_out = _moved(study.held_out, lambda _, value: 0.0)
    report = study.score(sealed).report
    noise = report.split("## Noise of a Measured Change")[1].split("\n#")[0]
    assert "Not reported, because scoring was refused." in noise
    assert not re.search(r"\d", noise)
    assert all(_unit not in noise for _unit in set(SCORED_QUANTITIES.values()))


# --- Finding 9: the design check of the golfer fits ----------------------------------


@pytest.mark.parametrize(
    "looser", [{"linearity_design_tolerance": 0.26}, {"linearity_probe_sds": 1.9}]
)
def test_a_looser_design_check_than_registered_is_refused(
    tmp_path: Path, looser: Mapping[str, float]
) -> None:
    study = _study(tmp_path)
    study.change(settings=replace(study.inputs.settings, **looser))
    with pytest.raises(PreRegistrationError, match="looser than registered"):
        study.seal()


def test_the_report_states_the_design_check_that_was_used(tmp_path: Path) -> None:
    study = _study(tmp_path)
    study.change(
        settings=replace(study.inputs.settings, linearity_design_tolerance=0.2)
    )
    report = study.score(study.seal()).report
    assert "probes at 2 standard deviations (registered: at least 2), " in report
    assert "tolerance 0.2 (registered: at most 0.25)" in report
    assert "Skill of the Kinematic Regression Itself Versus No Change" in report


def test_the_documented_design_check_is_the_default_of_the_library() -> None:
    defaults = CalibrationSettings(initial_guess={"a": 1.0}, bounds={"a": (0.0, 2.0)})
    assert defaults.linearity_probe_sds == 2.0
    assert defaults.linearity_design_tolerance == 0.25


def test_the_draft_states_the_units_that_the_features_are_extracted_in() -> None:
    units = load_preregistration().kinematic_regression.feature_units
    assert dict(units) == {name: FEATURE_UNITS[name] for name in units}


# --- Finding 7: the ledger that judged a plant ---------------------------------------


LedgerEdit = Callable[[dict[str, Any]], None]


def _finding(ledger: Mapping[str, Any], name: str) -> dict[str, Any]:
    (entry,) = (item for item in ledger["prerequisites"] if item["finding"] == name)
    return entry


def _resolve(name: str) -> LedgerEdit:
    """Return an edit that marks a finding resolved with made-up evidence."""

    def edit(ledger: dict[str, Any]) -> None:
        _finding(ledger, name).update(
            status="resolved",
            fix_reference="PR #1",
            merge_sha="ab" * 20,
            tests=["tests/unit/made_up.py"],
        )

    return edit


def _use_ledger(path: Path, patch: pytest.MonkeyPatch, *edits: LedgerEdit) -> None:
    """Make an edited copy of the ledger in use the one that judges plants."""
    ledger = json.loads(prerequisites.DEFAULT_LEDGER_PATH.read_text("utf-8"))
    for edit in edits:
        edit(ledger)
    path.write_text(json.dumps(ledger), encoding="utf-8")
    patch.setattr(prerequisites, "DEFAULT_LEDGER_PATH", path)


def _put_open_finding_on_the_path(ledger: dict[str, Any]) -> None:
    ledger["plant_findings"]["manufactured-test-plant"].append("UD-L-19")


def _ledger_digest(study: ForgedStudy) -> str:
    return study.inputs.sealed_digests()["plant_rules_digest"]


def test_a_seal_made_while_a_finding_was_marked_resolved_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(tmp_path)
    _use_ledger(tmp_path / "honest.json", monkeypatch, _put_open_finding_on_the_path)
    honest = _ledger_digest(study)
    with monkeypatch.context() as patch:
        _use_ledger(tmp_path / "edited.json", patch, _resolve("UD-L-19"))
        sealed = study.seal()
        assert sealed.manifest is not None
        assert sealed.manifest.plant_rules_digest == _ledger_digest(study) != honest
        scored = study.score(sealed)
        assert scored.scorecard.tier_decision.tier is ClaimTier.VALIDATED
    # The seal alone shows it, before anybody asks which findings are open now.
    with pytest.raises(ScoringRefusedError, match="plant_rules_digest"):
        check_seal(study.inputs, sealed.manifest, sealed.receipts)
    for recompute in (False, True):
        with pytest.raises(ScoringRefusedError, match="UD-L-19 is open"):
            study.score(sealed, recompute=recompute)


@pytest.mark.parametrize(
    "evidence", [{"merge_sha": "ab" * 20}, {"tests": ["tests/unit/made_up.py"]}]
)
def test_other_evidence_for_a_resolved_finding_is_another_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence: Mapping[str, Any]
) -> None:
    study = _study(tmp_path)
    with monkeypatch.context() as patch:
        _use_ledger(
            tmp_path / "edited.json",
            patch,
            lambda ledger: _finding(ledger, "UD-A-02").update(evidence),
        )
        sealed = study.seal()
        study.score(sealed)
    for recompute in (False, True):
        with pytest.raises(ScoringRefusedError, match="plant_rules_digest"):
            study.score(sealed, recompute=recompute)


def test_a_change_that_does_not_concern_the_plant_leaves_the_seal_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(tmp_path)
    sealed = study.seal()
    assert sealed.manifest is not None
    digest = sealed.manifest.plant_rules_digest
    _use_ledger(
        tmp_path / "later.json",
        monkeypatch,
        _resolve("UD-C-01"),
        lambda ledger: ledger["refused_plants"].update({"one-more": "Fixture."}),
    )
    result = study.score(sealed)
    assert result.scorecard.plant_rules_digest == digest == _ledger_digest(study)
    assert digest in result.report
