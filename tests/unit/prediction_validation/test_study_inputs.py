"""Noise, baselines and conditions that a paired study takes from its records.

Generated records with a FORGED measured provenance, see
:mod:`paired_study_fixtures`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.prediction_validation import study_predictions
from src.shared.python.prediction_validation.bench_conditions import (
    check_bench_conditions,
    uniform_bending_stiffness,
)
from src.shared.python.prediction_validation.bench_record import (
    stiffness_scale_from_bench,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.outcome_chain import (
    GripDrivenShaftPlant,
)
from src.shared.python.prediction_validation.scorecard import decide_tier
from src.shared.python.prediction_validation.sealing import software_versions
from src.shared.python.prediction_validation.study_baseline import (
    fit_study_regressions,
    regressions_agree,
)
from src.shared.python.prediction_validation.study_noise import (
    null_changes,
    study_noise,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    ScorecardVerdict,
    SplitRole,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    BENCH,
    CONDITIONS,
    N_BLOCKS,
    NOISE,
    SHOTS,
    SPARE,
    WARM_UP,
    draw,
    forged_bench,
    forged_study,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.study_fixtures import sign_plan
from tests.unit.prediction_validation.test_bench_record import EI, MASS, at
from tests.unit.prediction_validation.test_bench_record import record as bench_record
from tests.unit.prediction_validation.test_outcome_chain import make_case
from tests.unit.prediction_validation.test_study_integrity import evidence, reseal

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]
PLAN = plan_for(rules())
RECORDS = draw(PLAN, SplitRole.CALIBRATION, ManufacturedPlant(), seed=5)
SHOTS_OF_CALIBRATION = RECORDS.measurements
REPEAT = PLAN.repeat_blocks[0]


# --- Repeat blocks --------------------------------------------------------------------


def test_the_index_runs_on_in_a_second_visit() -> None:
    size = SHOTS + SPARE + WARM_UP
    assert REPEAT.visits == (("ref", 0), ("ref", 1), ("short", 0))
    assert REPEAT.warm_up_ids("ref", 1) == (f"{REPEAT.block_id}/ref/{size:03d}",)
    ids = [*REPEAT.shot_ids("ref"), *REPEAT.shot_ids("ref", 1)]
    assert len(set(ids)) == 2 * (SHOTS + SPARE)
    assert ids[-1].endswith(f"/{2 * size - 1:03d}")
    assert len(PLAN.repeat_blocks) == N_BLOCKS


@pytest.mark.parametrize(
    ("block", "sequence", "reason"),
    [
        (0, ["ref", "short", "short"], "only the reference shaft"),
        (-1, ["ref", "long", "longer", "ref"], "only in a calibration block"),
        (0, ["ref", "ref", "ref", "short"], "at most 2"),
        (0, [], "non-empty"),
    ],
)
def test_only_the_reference_shaft_of_a_calibration_block_repeats(
    block: int, sequence: list[str], reason: str
) -> None:
    def edit(document: dict[str, Any]) -> None:
        """Replace one sequence."""
        document["blocks"][block]["shaft_sequence"] = sequence

    with pytest.raises(ContractError, match=reason):
        plan_for(rules(), edit)


def test_a_null_change_is_formed_like_a_scored_change() -> None:
    first = null_changes(PLAN, SHOTS_OF_CALIBRATION, "club_speed")[0]
    values = {m.shot_id: m.value for m in SHOTS_OF_CALIBRATION if "club" in m.quantity}
    before, after = (
        np.mean([values[shot] for shot in REPEAT.shot_ids("ref", visit)[:SHOTS]])
        for visit in (0, 1)
    )
    assert (first.block_id, first.n_first, first.n_second) == (
        REPEAT.block_id,
        SHOTS,
        SHOTS,
    )
    assert first.change == pytest.approx(after - before)


def _without(shots: tuple[str, ...]) -> tuple[OutcomeMeasurement, ...]:
    return tuple(m for m in SHOTS_OF_CALIBRATION if m.shot_id not in shots)


def test_a_visit_that_lost_too_many_shots_gives_no_degree_of_freedom() -> None:
    visit = REPEAT.shot_ids("ref", 1)
    spare = study_noise(PLAN, _without(visit[:SPARE]), N_BLOCKS)
    assert spare["club_speed"].degrees_of_freedom == N_BLOCKS
    short = _without(visit[: SPARE + 1])
    assert study_noise(PLAN, short, 2)["club_speed"].degrees_of_freedom == 11
    with pytest.raises(ContractError, match="11 null changes .* asks for 12"):
        study_noise(PLAN, short, N_BLOCKS)
    every = [s for block in PLAN.repeat_blocks for s in block.shot_ids("ref", 1)]
    with pytest.raises(ContractError, match="no repeat block has two valid visits"):
        study_noise(PLAN, _without(tuple(every)), 2)


@pytest.mark.parametrize("quantity", ["club_speed", "ball_speed"])
@pytest.mark.parametrize("bad_value", [0.0, 1e6])
def test_one_implausible_shot_cannot_inflate_the_noise_floor(
    quantity: str, bad_value: float
) -> None:
    """One entered-as-zero (or wild) calibration shot must refuse, not loosen gates."""
    wanted = set(REPEAT.shot_ids("ref", 0))
    target = next(
        m
        for m in SHOTS_OF_CALIBRATION
        if m.quantity == quantity and m.shot_id in wanted
    )
    corrupted = tuple(
        replace(m, value=bad_value)
        if m.shot_id == target.shot_id and m.quantity == quantity
        else m
        for m in SHOTS_OF_CALIBRATION
    )
    with pytest.raises(ContractError, match="implausible"):
        study_noise(PLAN, corrupted, 2)


def test_the_ratio_shows_drift_and_needs_two_blocks_of_a_golfer() -> None:
    quiet = study_noise(PLAN, SHOTS_OF_CALIBRATION, 2)["club_speed"]
    drift = {b.block_id: 3 * i * NOISE["club_speed"] for i, b in enumerate(PLAN.blocks)}
    moved = tuple(
        replace(m, value=m.value + drift[str(m.block_id)]) for m in SHOTS_OF_CALIBRATION
    )
    loud = study_noise(PLAN, moved, 2)["club_speed"]
    assert loud.repeatability_sd == pytest.approx(quiet.repeatability_sd)
    assert quiet.between_block_ratio is not None
    assert loud.between_block_ratio is not None
    assert loud.between_block_ratio > 5 * quiet.between_block_ratio

    single = _one_block_per_golfer()
    records = draw(single, SplitRole.CALIBRATION, ManufacturedPlant(), seed=5)
    found = study_noise(single, records.measurements, 2)["club_speed"]
    assert found.between_block_ratio is None


def _one_block_per_golfer() -> StudyPlan:
    """Return a plan whose golfers have one repeat block each."""
    document = plan_for(rules(("G1", "G2", "G3", "G4"))).to_dict()
    seen: set[str] = set()
    for block in document["blocks"]:
        if block["shaft_sequence"].count("ref") == 2:
            if block["golfer_id"] in seen:
                block["shaft_sequence"] = ["ref", "short"]
            seen.add(block["golfer_id"])
    return StudyPlan.from_dict(sign_plan(document))


# --- The regression baseline ----------------------------------------------------------


def test_golfers_and_shafts_that_differ_do_not_change_the_regression() -> None:
    rule = rules().kinematic_regression
    plain = fit_study_regressions(SHOTS_OF_CALIBRATION, RECORDS.kinematics, rule)
    moved = tuple(
        replace(m, value=m.value + 30.0 * (m.condition_id == "short"))
        for m in SHOTS_OF_CALIBRATION
    )
    again = fit_study_regressions(moved, RECORDS.kinematics, rule)
    assert regressions_agree(plain, again, NOISE)
    held_out = tuple(replace(m, split_role="held_out") for m in moved[:2])
    with pytest.raises(SplitLeakError):
        fit_study_regressions((*moved, *held_out), RECORDS.kinematics, rule)


def test_a_repeated_fit_must_agree_in_every_field() -> None:
    models = evidence().manifest.baseline_regressions
    one = models["club_speed"]

    def agrees(**changes: Any) -> bool:
        """Compare the sealed fits with one that was changed."""
        other = {**models, "club_speed": replace(one, **changes)}
        return regressions_agree(models, other, NOISE)

    assert agrees(coefficients=(one.coefficients[0] + 1e-9,))
    assert not agrees(coefficients=(one.coefficients[0] + 1e-3,))
    assert not agrees(intercept=one.intercept + 1e-3)
    assert not agrees(feature_mean=(one.feature_mean[0] + 1e-3,))
    assert not agrees(ridge_lambda=2.0)
    assert not regressions_agree(models, {"club_speed": one}, NOISE)
    with pytest.raises(ContractError, match="no shot noise"):
        regressions_agree(models, models, {})


def test_an_edited_regression_in_the_seal_is_refused() -> None:
    given = evidence()
    models = dict(given.manifest.baseline_regressions)
    one = models["club_speed"]
    models["club_speed"] = replace(one, coefficients=(one.coefficients[0] - 5.0,))
    with pytest.raises(ScoringRefusedError, match="regression baselines"):
        study_predictions.check_seal(
            given.study, reseal(baseline_regressions=models), given.receipts
        )


def test_another_library_version_does_not_stop_a_study() -> None:
    given = evidence()
    assert dict(given.manifest.software_versions) == software_versions()
    changes: dict[str, Any] = {"software_rung_digest": "ab" * 32}
    with pytest.raises(ScoringRefusedError, match="another software self-check"):
        study_predictions.check_seal(given.study, reseal(**changes), given.receipts)
    changes["software_versions"] = {**software_versions(), "numpy": "0.0.1"}
    study_predictions.check_seal(given.study, reseal(**changes), given.receipts)


def test_the_report_names_noise_and_versions(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    text = study.score(study.seal()).report
    assert "12 degrees of freedom, ratio" in text
    assert "sealed and scored with numpy" in text
    assert f"python {software_versions()['python']}" in text


# --- Conditions against bench records -------------------------------------------------


def _check(
    shaft: str,
    condition: Mapping[str, float],
    plant: Any = None,
) -> None:
    records = {item.shaft_id: item for item in BENCH}
    conditions = {**CONDITIONS, shaft: condition}
    check_bench_conditions(plant or ManufacturedPlant(), "ref", records, conditions)


def test_the_uniform_stiffness_is_the_one_behind_the_frequency() -> None:
    for shaft, condition in CONDITIONS.items():
        ratio = uniform_bending_stiffness(forged_bench(shaft)) / EI
        assert ratio == pytest.approx(condition["shaft_stiffness_scale"], rel=0.01)


@pytest.mark.parametrize(
    ("name", "factor", "reason"),
    [
        ("club_length_m", 1.005, None),
        ("club_length_m", 1.02, "club_length_m"),
        ("shaft_stiffness_scale", 1.08, None),
        ("shaft_stiffness_scale", 1.2, "ratio of shaft_stiffness_scale"),
        ("head_mass_kg", 2.0, None),
    ],
)
def test_a_condition_must_agree_with_its_bench_record(
    name: str, factor: float, reason: str | None
) -> None:
    condition = {**CONDITIONS["long"], name: CONDITIONS["long"][name] * factor}
    if reason is None:
        _check("long", condition)
        return
    with pytest.raises(ContractError, match=f"long: .*{reason}"):
        _check("long", condition)


def test_a_shaft_mass_and_an_unknown_parameter_are_checked() -> None:
    _check("long", {**CONDITIONS["long"], "shaft_mass_kg": MASS})
    with pytest.raises(ContractError, match="shaft_mass_kg is 0.099"):
        _check("long", {**CONDITIONS["long"], "shaft_mass_kg": 1.5 * MASS})
    with pytest.raises(ContractError, match="grip_size has no rule"):
        _check("long", {**CONDITIONS["long"], "grip_size": 1.0})


def test_the_chain_is_checked_with_the_function_that_calibrates_it() -> None:
    plant = GripDrivenShaftPlant(make_case())
    club = plant.case.club
    span = club.length_m - club.grip_length_m
    measured = bench_record(
        at("length", "value", value=club.length_m),
        at("mass", "value", value=club.shaft_mass_kg * club.length_m / span),
    )
    scale = stiffness_scale_from_bench(measured, club, plant.case.flex)

    def check(**changes: float) -> None:
        """Check one condition of the chain."""
        good = {"shaft_stiffness_scale": scale, "shaft_mass_kg": club.shaft_mass_kg}
        check_bench_conditions(
            plant, "ref", {"ref": measured}, {"ref": {**good, **changes}}
        )

    check()
    with pytest.raises(ContractError, match="shaft_stiffness_scale is"):
        check(shaft_stiffness_scale=1.2 * scale)
    with pytest.raises(ContractError, match="exposed span"):
        check(shaft_mass_kg=1.5 * club.shaft_mass_kg)


# --- Tier decision under each_quantity --------------------------------------------------


@pytest.mark.parametrize(
    ("ball_speed", "limited", "eligible"),
    [
        ("failed", False, True),
        ("insufficient_data", False, True),
        ("failed", True, False),
        ("passed", True, True),
    ],
)
def test_one_quantity_without_a_limit_is_enough(
    ball_speed: str, limited: bool, eligible: bool
) -> None:
    decision = decide_tier(
        evidence_rung=EvidenceRung.PAIRED_STUDY,
        signed=True,
        open_prerequisites=(),
        verdict=ScorecardVerdict.FAILED,
        promotion_rule="each_quantity",
        quantity_verdicts={
            "club_speed": ScorecardVerdict.PASSED,
            "ball_speed": ScorecardVerdict(ball_speed),
        },
        quantity_limits={"club_speed": "no unit for G2"} if limited else {},
    )
    assert decision.eligible_for_promotion is eligible
    assert bool(decision.reasons) is not eligible
