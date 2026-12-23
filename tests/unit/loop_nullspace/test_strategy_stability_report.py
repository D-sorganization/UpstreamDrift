"""NSX-95 (#12724): the strategy section reports reversals and hold-out status.

The section body composes the per-prior comparisons (:func:`rank_under_priors`),
their reversals, the NSX-91 hold-out check and the S1-S12 catalogue.  Every
catalogue strategy appears as ranked, excluded or not evaluated with a reason,
so a strategy the campaign could not run is never silently missing.
"""

from __future__ import annotations

import pytest

pytest.importorskip("highspy")
pytest.importorskip("clarabel")

from src.shared.python.loop_nullspace.strategy_arms import ArmSpec  # noqa: E402
from src.shared.python.loop_nullspace.strategy_campaign import (  # noqa: E402
    ComparisonMode,
)
from src.shared.python.loop_nullspace.strategy_spec import (  # noqa: E402
    CATALOGUE,
    StrategyId,
)
from src.shared.python.loop_nullspace.strategy_stability import (  # noqa: E402
    HeldOutCheck,
    PairCheck,
    StabilityStatus,
    rank_under_priors,
)
from src.shared.python.loop_nullspace.strategy_stability_report import (  # noqa: E402
    ranking_stability_dict,
)
from tests.unit.loop_nullspace import _strategy_fixtures as sf  # noqa: E402

pytestmark = pytest.mark.unit

OUTCOMES = {"ranked", "excluded", "not_evaluated"}


@pytest.fixture(scope="module")
def ranking():
    specs = (
        ArmSpec(StrategyId.S1, "S1"),
        ArmSpec(StrategyId.S2, "S2 soft", impedance=sf.impedance(k=1.0, d=0.5)),
        ArmSpec(StrategyId.S4, "S4"),
    )
    priors = {
        "strong signal noise": sf.comparison(),
        "weak signal noise": sf.comparison(k=(0.02, 0.04)),
    }
    return rank_under_priors(specs, priors, ComparisonMode.MATCHED_CHS)


def _holdout(status: StabilityStatus) -> HeldOutCheck:
    pair = PairCheck("S1", "S2 soft", -0.2, -0.1, True, status)
    return HeldOutCheck(
        outcome="y", pairs=(pair,), failure_rates={"S1": 0.0, "S2 soft": 0.25}, flags=()
    )


def test_strategy_section_reports_reversals_and_holdout_status_for_all_twelve_strategies(
    ranking,
) -> None:
    body = ranking_stability_dict(ranking, _holdout(StabilityStatus.CONFIRMED))
    assert set(body["priors"]) == set(ranking.reports)
    assert len(body["reversals"]) == len(ranking.reversals) == 1
    rev = body["reversals"][0]
    assert {rev["better_in_first"], rev["better_in_second"]} == {"S1", "S2 soft"}
    assert body["stable_under_priors"] is False

    ids = [row["id"] for row in body["catalogue"]]
    assert ids == [sid.value for sid in CATALOGUE]
    assert len(ids) == 12
    for row in body["catalogue"]:
        assert set(row["by_prior"]) == set(ranking.reports)
        for cell in row["by_prior"].values():
            assert cell["outcome"] in OUTCOMES
            if cell["outcome"] != "ranked":
                assert cell["reason"], (row["id"], cell)
    s1 = next(r for r in body["catalogue"] if r["id"] == StrategyId.S1.value)
    assert all(c["outcome"] == "ranked" for c in s1["by_prior"].values())
    s4 = next(r for r in body["catalogue"] if r["id"] == StrategyId.S4.value)
    assert all(c["outcome"] != "ranked" for c in s4["by_prior"].values())
    s12 = next(r for r in body["catalogue"] if r["id"] == StrategyId.S12.value)
    assert all(c["outcome"] == "not_evaluated" for c in s12["by_prior"].values())

    hold = body["holdout"]
    assert hold["status"] == "stable"
    (pair,) = hold["pairs"]
    assert pair["status"] == "confirmed" and pair["better"] == "S1"
    assert hold["failure_rates"] == {"S1": 0.0, "S2 soft": 0.25}
    assert set(body["failure_rate_by_prior"]) == set(ranking.reports)
    assert body["assumptions"]
    assert "not coaching advice" in body["non_claim"]


def test_a_held_out_reversal_marks_the_section_unstable(ranking) -> None:
    body = ranking_stability_dict(ranking, _holdout(StabilityStatus.REVERSED))
    assert body["holdout"]["status"] == "unstable"
    assert body["holdout"]["reversed_pairs"] == [["S1", "S2 soft"]]


def test_a_missing_holdout_is_reported_as_not_run(ranking) -> None:
    body = ranking_stability_dict(ranking, None)
    assert body["holdout"]["status"] == "not_run"
    assert body["holdout"]["reason"]
    assert body["holdout"]["pairs"] == []


def test_preconditions(ranking) -> None:
    with pytest.raises(TypeError, match="PriorRanking"):
        ranking_stability_dict(object(), None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="HeldOutCheck"):
        ranking_stability_dict(ranking, object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("better", "worse"),
    [("S1", "ghost"), ("ghost", "S1"), ("S1", "S4")],
)
def test_a_holdout_pair_outside_the_served_ranking_is_never_stable(
    ranking, better: str, worse: str
) -> None:
    """A hold-out pair of another campaign says nothing about this ranking (#17112)."""
    pair = PairCheck(better, worse, -0.2, -0.1, True, StabilityStatus.CONFIRMED)
    foreign = HeldOutCheck(outcome="y", pairs=(pair,), failure_rates={}, flags=())
    hold = ranking_stability_dict(ranking, foreign)["holdout"]
    assert hold["status"] == "incomplete"
    assert f"not in the served ranking: {better} over {worse}" in hold["reason"]
    assert "S2 soft" in hold["unchecked"]


def test_a_served_arm_the_holdout_never_saw_is_named(ranking) -> None:
    """A ranked arm in no pair, tally or ``unchecked`` list keeps it incomplete."""
    partial = HeldOutCheck("y", (), {}, (), unchecked=("S1",))
    hold = ranking_stability_dict(ranking, partial)["holdout"]
    assert hold["status"] == "incomplete"
    assert hold["unchecked"] == ["S1", "S2 soft"] and "S2 soft" in hold["reason"]


def test_a_served_pair_the_holdout_skipped_is_not_stable() -> None:
    """Every arm was run, but the check left one ranked pair out."""
    specs = tuple(
        ArmSpec(StrategyId.S2, f"k{k:g}", impedance=sf.impedance(k=k, d=0.5))
        for k in (1.0, 2.0, 4.0)
    )
    priors = {"a": sf.comparison(), "b": sf.comparison()}
    served = rank_under_priors(specs, priors, ComparisonMode.MATCHED_CHS)
    first, second, third = [r.arm.label for r in served.reports["a"].ranked]

    def section(*orders: tuple[str, str]) -> dict:
        ok = StabilityStatus.CONFIRMED
        pairs = tuple(PairCheck(b, w, -0.2, -0.1, True, ok) for b, w in orders)
        return ranking_stability_dict(served, HeldOutCheck("y", pairs, {}, ()))[
            "holdout"
        ]

    hold = section((first, second), (second, third))
    assert hold["status"] == "incomplete"
    assert f"not checked: {first} over {third}" in hold["reason"]
    full = section((first, second), (second, third), (first, third))
    assert full["status"] == "stable" and full["reason"] == ""
