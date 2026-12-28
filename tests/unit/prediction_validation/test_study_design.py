"""Planning arithmetic of the paired shaft study (MPL-12, #17187).

The standard deviations are arbitrary arguments, not measurements.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.preregistration import (
    DEFAULT_PREREGISTRATION_PATH,
    PreRegistration,
)
from src.shared.python.prediction_validation.study_design import (
    DesignCheck,
    MinimumCheck,
    PairedStudyDesign,
    block_order,
    block_order_digest,
    change_noise_floor,
    clusters,
    detectable_change,
    meets_preregistered_minimums,
    scored_units,
    shots_for_noise_floor,
)

pytestmark = pytest.mark.unit

SHAFTS = ("regular", "stiff", "extra_stiff")
PINNED_ORDER = (
    ("extra_stiff", "regular", "stiff"),
    ("stiff", "extra_stiff", "regular"),
    ("regular", "stiff", "extra_stiff"),
    ("regular", "extra_stiff", "stiff"),
    ("stiff", "regular", "extra_stiff"),
    ("extra_stiff", "stiff", "regular"),
)


def design(**changes: Any) -> PairedStudyDesign:
    fields: dict[str, Any] = {
        "shaft_ids": SHAFTS,
        "blocks": 6,
        "shots_per_shaft_per_block": 5,
        "seed": 3,
    }
    return PairedStudyDesign(**(fields | changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"shaft_ids": SHAFTS[:2]},
        {"shaft_ids": ("regular", "stiff", "stiff")},
        {"shaft_ids": ("regular", "stiff", " ")},
        {"blocks": 0},
        {"blocks": 2.5},
        {"shots_per_shaft_per_block": 0},
        {"shots_per_shaft_per_block": 1},
        {"seed": -1},
        {"calibration_shaft": "ladies"},
    ],
)
def test_design_refuses(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        design(**changes)


def test_calibration_shaft_defaults_to_the_first_and_can_be_named() -> None:
    assert design().calibration_shaft == "regular"
    assert design().held_out_shafts == ("stiff", "extra_stiff")
    assert design(calibration_shaft="stiff").held_out_shafts == (
        "regular",
        "extra_stiff",
    )
    assert PairedStudyDesign.from_dict(design().to_dict()) == design()


@pytest.mark.parametrize("n_shafts", [3, 4, 5])
@pytest.mark.parametrize("blocks", [1, 2, 6, 7, 11])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_blocks_are_complete_and_positions_balanced(
    n_shafts: int, blocks: int, seed: int
) -> None:
    shafts = tuple(f"shaft-{index}" for index in range(n_shafts))
    order = block_order(design(shaft_ids=shafts, blocks=blocks, seed=seed))
    assert len(order) == blocks
    assert all(sorted(block) == sorted(shafts) for block in order)
    allowed = {blocks // n_shafts, math.ceil(blocks / n_shafts)}
    for position in range(n_shafts):
        counts = Counter(block[position] for block in order)
        assert {counts[shaft] for shaft in shafts} <= allowed


def test_order_is_deterministic_and_depends_on_the_seed() -> None:
    assert block_order(design()) == block_order(design())
    # Three shafts allow 12 squares per group; 20 seeds that all agree would
    # mean that the seed is ignored.
    assert len({block_order(design(seed=seed)) for seed in range(20)}) > 1


def test_order_is_pinned_across_library_versions() -> None:
    # A recorded digest must stay valid, so the algorithm may not change.
    assert block_order(design()) == PINNED_ORDER


def test_digest_covers_the_order_and_the_design() -> None:
    base = block_order_digest(design())
    assert base == block_order_digest(design())
    for changes in (
        {"seed": 4},
        {"blocks": 7},
        {"shots_per_shaft_per_block": 6},
        {"calibration_shaft": "stiff"},
    ):
        assert block_order_digest(design(**changes)) != base


def test_unit_and_cluster_counts() -> None:
    assert scored_units(design()) == 12
    assert clusters(design()) == 6
    four = design(shaft_ids=(*SHAFTS, "tour"), blocks=5)
    assert (scored_units(four), clusters(four)) == (15, 5)


def registered(**rule: Any) -> PreRegistration:
    document = json.loads(DEFAULT_PREREGISTRATION_PATH.read_text(encoding="utf-8"))
    document["rungs"]["paired_study"] |= rule
    return PreRegistration.from_dict(document)


def test_minimums_count_blocks_and_block_shaft_pairs() -> None:
    # Two changed shafts per block: 12 units need 6 blocks.
    rules = registered(min_units=12, min_clusters=6)
    enough = meets_preregistered_minimums(design(blocks=6), rules)
    assert enough.ok
    assert {check.name: check.planned for check in enough.checks} == {
        "min_units": 12,
        "min_clusters": 6,
    }
    short = meets_preregistered_minimums(design(blocks=5), rules)
    assert not short.ok
    assert [check.met for check in short.checks] == [False, False]


def test_each_minimum_is_reported_separately() -> None:
    four = design(shaft_ids=(*SHAFTS, "tour"), blocks=5)  # 15 units, 5 blocks
    check = meets_preregistered_minimums(four, registered(min_units=12, min_clusters=6))
    assert {item.name: item.met for item in check.checks} == {
        "min_units": True,
        "min_clusters": False,
    }
    assert not check.ok
    assert DesignCheck.from_dict(check.to_dict()) == check


@pytest.mark.parametrize("rule", [{"scored_unit": "shot"}, {"cluster": "subject"}])
def test_another_counting_rule_is_refused(rule: dict[str, str]) -> None:
    with pytest.raises(PreRegistrationError):
        meets_preregistered_minimums(design(), registered(**rule))


def test_checks_refuse_empty_and_malformed_values() -> None:
    with pytest.raises(ContractError):
        DesignCheck(())
    with pytest.raises(ContractError):
        MinimumCheck("min_units", 0, 3)


def test_noise_floor_by_hand() -> None:
    assert change_noise_floor(3.0, 2) == pytest.approx(3.0)
    assert change_noise_floor(3.0, 8) == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("deviation", "target", "shots"),
    [
        (3.0, 1.5, 8),  # exactly 2 * 2^2
        (3.0, 1.49, 9),  # 2 * (3 / 1.49)^2 = 8.11
        (0.3, 0.1, 18),  # exact in decimals, not in floats
        (1.0, 10.0, 1),
    ],
)
def test_shots_for_noise_floor_by_hand(
    deviation: float, target: float, shots: int
) -> None:
    assert shots_for_noise_floor(deviation, target) == shots
    assert change_noise_floor(deviation, shots) <= target * (1 + 1e-9)
    if shots > 1:
        assert change_noise_floor(deviation, shots - 1) > target


def test_detectable_change_by_hand() -> None:
    # z(0.975) + z(0.8) = 1.959964 + 0.841621; 2 * sqrt(2 / (5 * 10)) = 0.4.
    value = detectable_change(2.0, 5, 10, confidence=0.95, power=0.8)
    assert value == pytest.approx(2.801585 * 0.4, rel=1e-6)


def test_detectable_change_shrinks_with_the_root_of_the_blocks() -> None:
    few = detectable_change(1.0, 5, 6, confidence=0.9, power=0.8)
    many = detectable_change(1.0, 5, 24, confidence=0.9, power=0.8)
    assert few == pytest.approx(2.0 * many)


@pytest.mark.parametrize(
    "call",
    [
        lambda: change_noise_floor(0.0, 5),
        lambda: change_noise_floor(-1.0, 5),
        lambda: change_noise_floor(math.nan, 5),
        lambda: change_noise_floor(1.0, 0),
        lambda: shots_for_noise_floor(1.0, 0.0),
        lambda: shots_for_noise_floor(-1.0, 1.0),
        lambda: detectable_change(1.0, 0, 6, confidence=0.9, power=0.8),
        lambda: detectable_change(1.0, 5, 0, confidence=0.9, power=0.8),
        lambda: detectable_change(0.0, 5, 6, confidence=0.9, power=0.8),
        lambda: detectable_change(1.0, 5, 6, confidence=1.0, power=0.8),
        lambda: detectable_change(1.0, 5, 6, confidence=0.9, power=0.0),
        lambda: detectable_change(1.0, 5, 6, confidence=0.9, power=0.1),
    ],
)
def test_arithmetic_refuses(call: Callable[[], float]) -> None:
    with pytest.raises(ContractError):
        call()
