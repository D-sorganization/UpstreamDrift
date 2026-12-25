"""How often an honest feature in coarse steps is blocked, by golfers (#17187).

The registered design has 12 blocks of each kind. With several golfers they are shared
out, so each golfer has fewer calibration shots and fewer scored pairs, and chance does
more. The features here are normal and recorded in steps of 10 ms. The records are
generated and carry a FORGED measured provenance, see :mod:`paired_study_fixtures`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation import study_baseline
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.study_baseline import (
    feature_spreads,
    unchanged_features,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole
from tests.unit.prediction_validation.paired_study_fixtures import (
    SHOTS,
    FourQuantityPlant,
    draw,
    plan_for,
    rules,
)

pytestmark = pytest.mark.unit

TIME: Final = "downswing_duration"
STEP: Final = 0.01
COSTS: Final = "docs/prediction_validation/noise_ceiling_costs.md"
Shots = tuple[OutcomeMeasurement, ...]
Pairs = list[tuple[Shots, Shots]]

#: Studies behind every documented rate, and how many the quick test repeats.
STUDIES: Final = 400
QUICK: Final = 40
#: Standard deviation and mean of the duration in seconds.
GRID: Final = (
    (0.005, 0.25),
    (0.006, 0.25),
    (0.006, 0.254),
    (0.007, 0.25),
    (0.008, 0.25),
)
#: Honest studies of :data:`STUDIES` that are blocked at the seal, by golfers, in the
#: order of the grid. After the seal none is.
BLOCKED: Final[Mapping[int, tuple[int, ...]]] = {
    1: (0, 0, 0, 0, 0),
    4: (0, 0, 2, 0, 7),
    6: (0, 0, 3, 2, 23),
    12: (9, 5, 15, 11, 48),
}

#: The same for one golfer and a standard deviation of a third and a quarter of a step.
SMALL: Final = {0.0033: 14, 0.0025: 400}


@cache
def design(golfers: int) -> tuple[Shots, Pairs]:
    """Return the calibration shots of one quantity and its scored pairs."""
    document = rules(tuple(f"G{index + 1}" for index in range(golfers)))
    plan = plan_for(document)
    calibration, held_out = (
        tuple(
            item
            for item in draw(plan, role, FourQuantityPlant(), 1).measurements
            if item.quantity == "club_speed" and item.shot_id not in plan.warm_up_ids
        )
        for role in (SplitRole.CALIBRATION, SplitRole.HELD_OUT)
    )
    visits: dict[tuple[str, str], list[OutcomeMeasurement]] = defaultdict(list)
    for item in held_out:
        visit = visits[item.block_id, item.condition_id]
        if len(visit) < SHOTS:
            visit.append(item)
    pairs = [
        (tuple(visits[block, plan.reference_shaft_id]), tuple(shots))
        for (block, shaft), shots in visits.items()
        if shaft != plan.reference_shaft_id
    ]
    return calibration, pairs


def recorded(
    rng: np.random.Generator,
    shots: Sequence[OutcomeMeasurement],
    sd: float,
    mean: float,
    step: float = STEP,
) -> dict[str, dict[str, float]]:
    """Return honest values of the feature for the shots, recorded in steps."""
    values = np.round((mean + sd * rng.normal(size=len(shots))) / step) * step
    rows = zip(shots, values.tolist(), strict=True)
    return {shot.shot_id: {TIME: value} for shot, value in rows}


def blocked(
    golfers: int, sd: float, mean: float, seed: int, step: float = STEP
) -> tuple[bool, bool]:
    """Return whether one honest study is blocked at the seal, and after it."""
    calibration, pairs = design(golfers)
    scored = [shot for pair in pairs for shot in pair[1]]
    scored += list({shot.shot_id: shot for pair in pairs for shot in pair[0]}.values())
    rng = np.random.default_rng([seed, golfers, 7])
    known = recorded(rng, calibration, sd, mean, step)
    spreads = feature_spreads(calibration, known, [TIME])
    still = unchanged_features(pairs, recorded(rng, scored, sd, mean, step), [TIME])
    return any(deviation[0] == 0.0 for _, deviation in spreads.values()), bool(still)


@pytest.mark.parametrize("golfers", sorted(BLOCKED))
def test_a_few_honest_studies_stay_within_the_documented_rate(golfers: int) -> None:
    for (sd, mean), documented in zip(GRID, BLOCKED[golfers], strict=True):
        found = [blocked(golfers, sd, mean, seed) for seed in range(QUICK)]
        share = documented / STUDIES
        allowed = share + 4.0 * np.sqrt(share * (1.0 - share) / QUICK)
        assert np.mean([seal for seal, _ in found]) <= allowed, (sd, mean)
        assert not any(later for _, later in found), (sd, mean)


@pytest.mark.slow
@pytest.mark.parametrize("golfers", sorted(BLOCKED))
def test_the_documented_rates_of_honest_studies(golfers: int) -> None:
    for (sd, mean), documented in zip(GRID, BLOCKED[golfers], strict=True):
        found = [blocked(golfers, sd, mean, seed) for seed in range(STUDIES)]
        # Other versions of NumPy may round a quantile the other way.
        count = sum(seal for seal, _ in found)
        assert count == pytest.approx(documented, abs=2), (sd, mean)
        assert not any(later for _, later in found), (sd, mean)


@pytest.mark.parametrize("golfers", sorted(BLOCKED))
def test_a_fine_step_blocks_no_honest_study(golfers: int) -> None:
    for sd, mean in GRID:
        found = [blocked(golfers, sd, mean, seed, 0.001) for seed in range(QUICK)]
        assert not any(seal or later for seal, later in found), (sd, mean)


@pytest.mark.slow
def test_a_feature_far_below_its_step_is_blocked_with_one_golfer_too() -> None:
    # A step of three standard deviations leaves about one shot in ten off the median,
    # and here no shaft moves the feature.
    for sd, documented in SMALL.items():
        found = [blocked(1, sd, 0.25, seed) for seed in range(STUDIES)]
        count = sum(seal for seal, _ in found)
        assert count == pytest.approx(documented, abs=2), sd


def test_the_page_of_the_costs_states_these_rates() -> None:
    page = " ".join((get_repo_root() / Path(COSTS)).read_text("utf-8").split())
    first, last = (f"{100 * count / STUDIES:.1f} %" for count in SMALL.values())
    assert f"3.3 ms blocks {first} of the studies, and one of 2.5 ms {last}" in page
    calibration, _ = design(1)
    for golfers, counts in BLOCKED.items():
        cells = " | ".join(f"{100 * count / STUDIES:.1f} %" for count in counts)
        shots = len(calibration) // golfers
        assert f"| {golfers} | {shots} | {cells} |" in page


# --- One golfer whose variation is far below the step --------------------------------


def _spread(values: Mapping[str, float], shots: Shots) -> float:
    rows = {shot.shot_id: {TIME: values[shot.shot_id]} for shot in shots}
    ((_, deviation),) = feature_spreads(shots, rows, [TIME]).values()
    return float(deviation[0])


def _following_the_shaft(shots: Shots) -> dict[str, float]:
    """Return one value per shaft, with a step between the reference and the others."""
    return {s.shot_id: 0.25 if s.condition_id == "ref" else 0.26 for s in shots}


def test_a_feature_that_only_follows_the_shaft_has_the_spread_of_the_shafts() -> None:
    shots, _ = design(1)
    values = _following_the_shaft(shots)
    plain = float(np.std(list(values.values())))
    assert _spread(values, shots) == pytest.approx(plain)
    # Wild shots do not widen it while they are fewer than one in ten.
    ids = sorted(values)
    chosen = np.random.default_rng(3).choice(ids, len(ids) // 11, replace=False)
    wild = values | dict.fromkeys(chosen.tolist(), 0.9)
    assert _spread(wild, shots) == pytest.approx(plain, rel=0.05)


def test_wild_shots_from_one_in_ten_on_widen_the_spread() -> None:
    shots, _ = design(1)
    values = _following_the_shaft(shots)
    ids = sorted(values)
    assert len(ids) == 432
    chosen = np.random.default_rng(3).choice(ids, 60, replace=False)
    wild = values | dict.fromkeys(chosen.tolist(), 0.9)
    assert _spread(values, shots) == pytest.approx(0.0047, abs=0.0001)
    assert _spread(wild, shots) == pytest.approx(0.224, abs=0.002)


def test_one_value_over_all_shafts_has_no_spread() -> None:
    shots, _ = design(1)
    same = dict.fromkeys((shot.shot_id for shot in shots), 0.1 + 0.15)
    assert _spread(same, shots) == 0.0
    few = dict.fromkeys(list(same)[: len(same) // 11], 0.26)
    assert _spread(same | few, shots) == 0.0


def test_a_cell_copied_into_most_rows_is_not_taken_for_the_shaft() -> None:
    # The rest of the column lies many steps away, so no step explains the value.
    shots, _ = design(1)
    rng = np.random.default_rng(4)
    honest = {shot: row[TIME] for shot, row in recorded(rng, shots, 0.03, 0.25).items()}
    ids = np.array(sorted(honest))
    for share in (0.6, 0.8):
        copied = ids[rng.random(len(ids)) < share].tolist()
        assert _spread(honest | dict.fromkeys(copied, 0.25), shots) == 0.0


#: Standard deviation of the honest cells in steps, and the share of copied cells.
COPIED: Final = ((1.0, 0.6), (2.0, 0.6), (3.0, 0.6), (5.0, 0.6), (1.0, 0.8), (3.0, 0.8))
#: Copied columns of 100 that are found with a limit of 1.5 and of 2.5 steps, by
#: golfers, in that order.
FOUND: Final[Mapping[int, Mapping[float, tuple[int, ...]]]] = {
    1: {1.5: (89, 100, 100, 100, 54, 94), 2.5: (52, 78, 81, 82, 20, 54)},
    12: {1.5: (100, 100, 100, 100, 99, 100), 2.5: (70, 93, 92, 94, 90, 90)},
}


@pytest.mark.slow
@pytest.mark.parametrize("golfers", sorted(FOUND))
def test_a_wider_limit_finds_fewer_copied_columns(
    golfers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    shots, _ = design(golfers)
    shafts = sorted({shot.condition_id for shot in shots})
    for limit, documented in FOUND[golfers].items():
        monkeypatch.setattr(study_baseline, "_ONE_STEP", limit)
        for (sd, share), count in zip(COPIED, documented, strict=True):
            found = 0
            for seed in range(100):
                rng = np.random.default_rng([seed, golfers, 9])
                shift = {shaft: 3.0 * sd * rng.normal() for shaft in shafts}
                moved = np.array([shift[shot.condition_id] for shot in shots])
                noise = sd * rng.normal(size=len(shots))
                cells = np.round(100.0 + moved + noise)
                cells[rng.random(len(shots)) < share] = 100.0
                rows = zip(shots, cells.tolist(), strict=True)
                known = {shot.shot_id: {TIME: value} for shot, value in rows}
                spreads = feature_spreads(shots, known, [TIME]).values()
                found += any(deviation[0] == 0.0 for _, deviation in spreads)
            # The shifts of the shafts are drawn, so 100 columns give a rough share.
            assert found == pytest.approx(count, abs=12), (limit, sd, share)
        if limit > 2.0:
            honest = [
                blocked(golfers, sd, mean, seed)[0]
                for sd, mean in GRID
                for seed in range(100)
            ]
            assert not any(honest)


# --- Equal means by chance -----------------------------------------------------------


def test_equal_means_of_shots_that_vary_are_not_a_copied_column() -> None:
    _, pairs = design(12)
    pair = pairs[0]
    steps = [0, 1, 0, -1, 0, 0, 1, -1, 0, 0]
    rows = {
        shot.shot_id: {TIME: 0.25 + STEP * step}
        for visit, order in zip(pair, (steps, steps[::-1]), strict=True)
        for shot, step in zip(visit, order, strict=True)
    }
    assert unchanged_features([pair], rows, [TIME]) == {}
    one = {shot: {TIME: 0.25} for shot in rows}
    golfer = pair[0][0].subject_id
    assert unchanged_features([pair], one, [TIME]) == {golfer: (TIME,)}
