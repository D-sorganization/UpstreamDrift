"""Coarse, constant and copied kinematic columns of a paired study (#17187).

A recording step of the size of the golfer's own variation is honest: one frame of a
motion capture, or two decimals typed. A column that one cell was copied into is not.
Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`. The study-level tests use only names that existed before
these rules did, so they can show the faults there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.study_baseline import feature_spreads
from src.shared.python.prediction_validation.study_records import StudyRecords
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    ScorecardVerdict,
    SplitRole,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    HAND_SPEED_RANGE,
    QUANTITIES,
    SHOTS,
    WARM_UP,
    ForgedStudy,
    FourQuantityPlant,
    draw,
    forged_study,
    plan_for,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

SPEED, TIME = "lead_hand_speed_at_impact", "downswing_duration"
UNITS = {SPEED: "m/s", TIME: "s"}
#: Standard deviation, recording step and mean of the downswing duration in seconds.
#: The steps are up to two standard deviations, with the mean on and off a step.
GRID = [
    (0.006, 0.0, 0.25),
    (0.006, 0.01, 0.25),
    (0.006, 0.01, 0.254),
    (0.007, 0.01, 0.25),
    (0.005, 0.01, 0.25),
    (0.005, 0.01, 0.255),
    (1 / 120, 1 / 60, 0.25),
    (1 / 120, 1 / 60, 31 / 120),
    (0.008, 0.01, 0.25),
    (0.01, 0.01, 0.25),
]

Row = Mapping[str, float]


@cache
def document() -> PreRegistration:
    """Return the fixture rules, signed, with the downswing duration as well."""
    body = rules().to_dict()
    body["kinematic_regression"] |= {
        "features": [SPEED, TIME],
        "feature_units": UNITS,
        "feature_ranges": {
            SPEED: HAND_SPEED_RANGE,
            TIME: {"lowest": 0.1, "highest": 1.0},
        },
    }
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    return PreRegistration.from_dict(signed)


def with_time(records: StudyRecords, value: Callable[[str], float]) -> StudyRecords:
    """Return the records with ``value(shot)`` as the downswing duration."""
    kinematics = {
        shot: {SPEED: row[SPEED], TIME: value(shot)}
        for shot, row in records.kinematics.items()
    }
    return replace(records, kinematics=kinematics, kinematic_units=UNITS)


def recorded(
    rng: np.random.Generator, deviation: float, step: float, mean: float
) -> Callable[[str], float]:
    """Return a source of honest values, recorded in steps."""

    def value(_: str) -> float:
        true = mean + deviation * rng.normal()
        return float(round(true / step) * step) if step else true

    return value


def study_with(
    directory: Path, seed: int, deviation: float, step: float, mean: float
) -> ForgedStudy:
    """Return an honest study of a perfect model with such a second feature."""
    rng = np.random.default_rng([seed, 3])
    source = recorded(rng, deviation, step, mean)
    study = forged_study(
        directory,
        model=FourQuantityPlant(),
        seed=seed,
        document=document(),
        plan=plan_for(document()),
    )
    study.change(calibration=with_time(study.inputs.calibration, source))
    study.held_out = with_time(study.held_out, source)
    return study


# --- Coarse steps --------------------------------------------------------------------


@pytest.mark.parametrize(("deviation", "step", "mean"), GRID[1:7:2])
def test_a_coarse_feature_blocks_no_honest_study(
    tmp_path: Path, deviation: float, step: float, mean: float
) -> None:
    study = study_with(tmp_path, 90000, deviation, step, mean)
    card = study.score(study.seal()).scorecard
    assert card.verdict is not ScorecardVerdict.BLOCKED
    assert not card.quantity_blockers


@pytest.mark.slow
@pytest.mark.parametrize(("deviation", "step", "mean"), GRID)
def test_no_honest_study_of_the_grid_is_blocked(
    tmp_path: Path, deviation: float, step: float, mean: float
) -> None:
    """The runbook and the draft state this count."""
    outcomes: Counter[str] = Counter()
    for seed in range(90000, 90014):
        directory = tmp_path / str(seed)
        directory.mkdir()
        study = study_with(directory, seed, deviation, step, mean)
        sealed = study.seal()
        assert sealed.manifest is not None, sealed.blockers
        card = study.score(sealed).scorecard
        outcomes["blocked"] += bool(card.quantity_blockers) or not card.quantities
    assert outcomes["blocked"] == 0


@pytest.mark.parametrize(("deviation", "step", "mean"), GRID)
def test_the_spread_of_a_coarse_feature_is_that_of_the_golfer(
    deviation: float, step: float, mean: float
) -> None:
    """Rounding to steps adds a twelfth of the squared step to the variance."""
    plan = plan_for(document())
    expected = (deviation**2 + step**2 / 12.0) ** 0.5
    for seed in range(5):
        source = recorded(np.random.default_rng(seed), deviation, step, mean)
        records = with_time(
            draw(plan, SplitRole.CALIBRATION, FourQuantityPlant(), seed), source
        )
        found = feature_spreads(records.measurements, records.kinematics, [TIME])
        centre, spread = found["G1"]
        assert spread[0] == pytest.approx(expected, rel=0.2)
        assert centre[0] == pytest.approx(mean, abs=0.3 * deviation)


@pytest.mark.parametrize(("deviation", "step", "mean"), GRID)
@pytest.mark.parametrize("wild", [0.1, 1.0])
def test_wild_shots_do_not_widen_the_spread_of_a_coarse_feature(
    deviation: float, step: float, mean: float, wild: float
) -> None:
    plan = plan_for(document())
    source = recorded(np.random.default_rng(11), deviation, step, mean)
    honest = with_time(
        draw(plan, SplitRole.CALIBRATION, FourQuantityPlant(), 1), source
    )
    shots = [m.shot_id for m in honest.measurements if m.quantity == QUANTITIES[0]]
    hit = set(shots[:: len(shots) // 3][:3])
    assert len(hit) == 3
    wrong = with_time(
        honest, lambda s: wild if s in hit else honest.kinematics[s][TIME]
    )
    before, after = (
        feature_spreads(r.measurements, r.kinematics, [TIME])["G1"][1][0]
        for r in (honest, wrong)
    )
    assert after == pytest.approx(before, rel=0.05)


# --- What the seal already says ------------------------------------------------------


def test_a_feature_without_spread_is_reported_at_the_seal(tmp_path: Path) -> None:
    """Fewer than one shot in ten lies off one value: nothing shows its variation."""
    study = study_with(tmp_path, 90000, 0.002, 0.01, 0.25)
    values = {row[TIME] for row in study.inputs.calibration.kinematics.values()}
    assert len(values) > 1
    sealed = study.seal()
    assert sealed.manifest is None and study.loads == 0
    assert len(sealed.blockers) == len(QUANTITIES)
    for reason in sealed.blockers:
        assert f"{TIME} has one value in most calibration shots of" in reason
        assert "golfer G1" in reason and SPEED not in reason


def test_a_value_copied_into_most_calibration_rows_is_reported_at_the_seal(
    tmp_path: Path,
) -> None:
    """The other rows keep their values, which no recording step explains."""
    study = study_with(tmp_path, 90000, 0.006, 0.0, 0.25)
    records = study.inputs.calibration
    copied = {shot for i, shot in enumerate(sorted(records.kinematics)) if i % 5 < 3}
    study.change(
        calibration=with_time(
            records,
            lambda shot: 0.25 if shot in copied else records.kinematics[shot][TIME],
        )
    )
    sealed = study.seal()
    assert sealed.manifest is None and len(sealed.blockers) == len(QUANTITIES)
    assert all("than its recording step explains" in r for r in sealed.blockers)


def test_one_golfer_of_several_with_a_constant_column_is_named() -> None:
    """The pooled regression keeps the feature, because it varies for the other."""
    from src.shared.python.prediction_validation.study_baseline import (
        fit_study_regressions,
        unusable_features,
    )

    plan = plan_for(document())
    source = recorded(np.random.default_rng(4), 0.006, 0.0, 0.25)
    varying = with_time(
        draw(plan, SplitRole.CALIBRATION, FourQuantityPlant(), 1), source
    )
    names = {m.shot_id: f"other/{m.shot_id}" for m in varying.measurements}
    second = tuple(
        replace(
            m,
            measurement_id=f"{names[m.shot_id]}#{m.quantity}",
            subject_id="G2",
        )
        for m in varying.measurements
    )
    shots = (*varying.measurements, *second)
    rule = document().kinematic_regression
    for copied in (False, True):
        kinematics = dict(varying.kinematics)
        for shot, name in names.items():
            row = varying.kinematics[shot]
            kinematics[name] = {**row, TIME: 0.25} if copied else row
        models = fit_study_regressions(shots, kinematics, rule)
        assert not any(model.dropped_features for model in models.values())
        spreads = feature_spreads(shots, kinematics, rule.features)
        reasons = unusable_features(models, spreads)
        assert set(reasons) == (set(QUANTITIES) if copied else set())
        for reason in reasons.values():
            assert f"{TIME} has one value" in reason
            assert "golfer G2" in reason and "golfer G1" not in reason


# --- Copied held-out columns ---------------------------------------------------------


def _index(shot: str) -> int:
    return int(shot.rsplit("/", 1)[1])


def _block(shot: str) -> str:
    return shot.split("/", 1)[0]


def _spare(shot: str) -> bool:
    """Whether the shot is kept but not among the scored ones."""
    return _index(shot) >= WARM_UP + SHOTS


@pytest.mark.parametrize("form", ["one value", "one spare shot differs", "block mean"])
def test_a_copied_held_out_column_blocks_every_quantity(
    tmp_path: Path, form: str
) -> None:
    study = study_with(tmp_path, 90000, 0.006, 0.0, 0.25)
    records = study.held_out
    spare = next(shot for shot in records.kinematics if _spare(shot))
    means = {
        block: float(
            np.mean(
                [
                    row[TIME]
                    for shot, row in records.kinematics.items()
                    if _block(shot) == block
                ]
            )
        )
        for block in {_block(shot) for shot in records.kinematics}
    }
    forms: dict[str, Callable[[str], float]] = {
        "one value": lambda shot: 0.25,
        "one spare shot differs": lambda shot: 0.26 if shot == spare else 0.25,
        "block mean": lambda shot: means[_block(shot)],
    }
    study.held_out = with_time(records, forms[form])
    card = study.score(study.seal()).scorecard
    assert card.verdict is ScorecardVerdict.BLOCKED and card.quantities == ()
    assert card.tier_decision.tier is not ClaimTier.VALIDATED
    assert {reason.split(":")[0] for reason in card.blockers} == set(QUANTITIES)
    for reason in card.blockers:
        assert f"{TIME} of golfer G1" in reason and SPEED not in reason
        assert "one single value over both visits of each scored pair" in reason


def test_one_pair_that_differs_is_enough() -> None:
    """The limit of the check: it finds a copied column, not a mostly copied one."""
    from src.shared.python.prediction_validation.study_baseline import (
        unchanged_features,
    )

    plan = plan_for(document())
    shots = draw(plan, SplitRole.HELD_OUT, FourQuantityPlant(), 1).measurements
    visits: dict[tuple[str, str], list[OutcomeMeasurement]] = {}
    for item in shots:
        if item.quantity == QUANTITIES[0]:
            key = (_block(item.shot_id), item.condition_id)
            visits.setdefault(key, []).append(item)
    pairs = [
        (own, visits[block, "long"])
        for (block, shaft), own in visits.items()
        if shaft == "ref"
    ]
    assert len(pairs) > 1
    row = {SPEED: 9.5, TIME: 0.25}
    same = {item.shot_id: row for item in shots}
    assert unchanged_features(pairs, same, (SPEED, TIME)) == {"G1": (SPEED, TIME)}
    changed = pairs[0][1][0].shot_id
    one = {**same, changed: {**row, TIME: 0.26}}
    assert unchanged_features(pairs, one, (SPEED, TIME)) == {"G1": (SPEED,)}
