"""NSX-95 (#12724): the strategy section reports reversals and hold-out status.

The section body composes the per-prior comparisons (:func:`rank_under_priors`),
their reversals, the NSX-91 hold-out check and the S1-S12 catalogue.  Every
catalogue strategy appears as ranked, excluded or not evaluated with a reason,
so a strategy the campaign could not run is never silently missing.
"""

from __future__ import annotations

import dataclasses
import json
import math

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
    PriorRanking,
    Reversal,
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


@pytest.mark.parametrize("strategy", ["S3", "S5", "S7", "S8"])
def test_omitted_implemented_strategies_are_not_model_failures(
    ranking, strategy
) -> None:
    body = ranking_stability_dict(ranking, None)
    row = next(r for r in body["catalogue"] if r["id"] == strategy)
    assert row["availability"] == "implemented"
    for cell in row["by_prior"].values():
        assert cell == {
            "outcome": "not_evaluated",
            "label": None,
            "rank": None,
            "reason": "no arm for this strategy in the campaign",
        }


def test_omitted_strategies_without_evaluators_keep_their_catalogue_reason(
    ranking,
) -> None:
    body = ranking_stability_dict(ranking, None)
    rows = {r["id"]: r["by_prior"] for r in body["catalogue"]}
    for prior in ranking.reports:
        assert "NSX-94" in rows["S9"][prior]["reason"]
        assert "joint-torque" not in rows["S9"][prior]["reason"]
        assert "rigid club" in rows["S10"][prior]["reason"]
        assert rows["S4"][prior]["label"] == "S4"
        assert "effort-share" in rows["S4"][prior]["reason"]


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


# ----------------------------------------------------------- uncertainty
def test_pair_and_failure_rate_intervals_reach_the_served_body(ranking) -> None:
    pair = PairCheck(
        "S1",
        "S2 soft",
        -0.2,
        -0.1,
        True,
        StabilityStatus.CONFIRMED,
        paired_sd_diff_ci=(-0.3, -0.1),
        holdout_sd_diff_ci=(-0.15, -0.05),
    )
    check = HeldOutCheck(
        outcome="y",
        pairs=(pair,),
        failure_rates={"S1": 0.0, "S2 soft": 0.25},
        flags=(),
        failure_rate_cis={"S1": (0.0, 0.01), "S2 soft": (0.2, 0.3)},
        ci_level=0.95,
    )
    hold = json.loads(json.dumps(ranking_stability_dict(ranking, check)))["holdout"]
    (served,) = hold["pairs"]
    assert served["paired_sd_diff_ci"] == [-0.3, -0.1]
    assert served["holdout_sd_diff_ci"] == [-0.15, -0.05]
    assert hold["failure_rate_cis"] == {"S1": [0.0, 0.01], "S2 soft": [0.2, 0.3]}
    assert hold["ci_level"] == 0.95


def test_a_missing_interval_is_served_as_null_not_omitted(ranking) -> None:
    hold = ranking_stability_dict(ranking, _holdout(StabilityStatus.CONFIRMED))[
        "holdout"
    ]
    (served,) = hold["pairs"]
    assert served["paired_sd_diff_ci"] is None
    assert served["holdout_sd_diff_ci"] is None
    assert hold["failure_rate_cis"] == {"S1": None, "S2 soft": None}
    not_run = ranking_stability_dict(ranking, None)["holdout"]
    assert set(not_run) == set(hold)


@pytest.mark.parametrize("name", ["paired_sd_diff", "holdout_sd_diff"])
@pytest.mark.parametrize(
    ("interval", "match"),
    [
        ((-0.05, -0.15), "ordered"),
        ((-math.inf, -0.05), "finite"),
        ((-0.15, math.nan), "finite"),
        ((-0.15,), "two bounds"),
        ((-0.05, -0.01), "contain"),
    ],
)
def test_a_malformed_sd_interval_is_refused(name: str, interval, match: str) -> None:
    pair = PairCheck("a", "b", -0.1, -0.1, True, StabilityStatus.INCONCLUSIVE)
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(pair, **{f"{name}_ci": interval})
    with pytest.raises(ValueError, match="without an estimate"):
        if name == "paired_sd_diff":
            dataclasses.replace(
                pair, paired_sd_diff=None, paired_sd_diff_ci=(-0.2, 0.0)
            )
        else:
            dataclasses.replace(
                pair, holdout_sd_diff=None, holdout_sd_diff_ci=(-0.2, 0.0)
            )


@pytest.mark.parametrize(
    ("status", "estimate"),
    [(StabilityStatus.CONFIRMED, -0.1), (StabilityStatus.REVERSED, 0.1)],
)
def test_a_verdict_its_interval_does_not_support_is_refused(status, estimate) -> None:
    with pytest.raises(ValueError, match=status.value):
        PairCheck(
            "a", "b", estimate, estimate, True, status, holdout_sd_diff_ci=(-0.2, 0.2)
        )


@pytest.mark.parametrize(
    ("cis", "match"),
    [
        ({"S1": (0.3, 0.2)}, "ordered"),
        ({"S1": (0.1, math.nan)}, "finite"),
        ({"S1": (0.3, 0.4)}, "contain"),
        ({"S1": (-0.1, 0.4)}, r"\[0, 1\]"),
        ({"ghost": (0.0, 0.4)}, "ghost"),
    ],
)
def test_a_malformed_failure_rate_interval_is_refused(cis, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        HeldOutCheck("y", (), {"S1": 0.25}, (), failure_rate_cis=cis)


@pytest.mark.parametrize("level", [0.0, 1.0, math.nan])
def test_a_confidence_level_outside_the_unit_interval_is_refused(level) -> None:
    with pytest.raises(ValueError, match="ci_level"):
        HeldOutCheck("y", (), {}, (), ci_level=level)


# ------------------------------------------- S8 and the per-arm budget
@pytest.fixture(scope="module")
def s8_ranking() -> PriorRanking:
    """S8's speed cases carry the strong prior's model into both priors."""
    strong, weak = sf.comparison(), sf.comparison(k=(0.02, 0.04))
    alloc = strong.allocation
    assert alloc is not None
    specs = (
        ArmSpec(StrategyId.S1, "S1"),
        ArmSpec(StrategyId.S2, "S2 soft", impedance=sf.impedance(k=1.0, d=0.5)),
        ArmSpec(
            StrategyId.S8,
            "S8",
            speed_cases=(sf.nominal_case(alloc), sf.slow_case(alloc)),
            reference_case="nominal",
            effort_cap=sf.EFFORT_CAP,
        ),
        ArmSpec(StrategyId.S4, "S4"),
    )
    priors = {"strong": strong, "weak": weak}
    return rank_under_priors(specs, priors, ComparisonMode.MATCHED_CHS)


def test_a_fixed_case_s8_arm_cannot_create_a_prior_reversal(s8_ranking) -> None:
    ranks = [
        {r.arm.label: r.rank for r in rep.ranked} for rep in s8_ranking.reports.values()
    ]
    # the raw order of S1 and S8 does flip: only S1 saw the alternative prior
    assert ranks[0]["S1"] < ranks[0]["S8:nominal"]
    assert ranks[1]["S1"] > ranks[1]["S8:nominal"]
    body = ranking_stability_dict(s8_ranking, None)
    (rev,) = body["reversals"]  # the genuine S1 / S2 flip is kept
    assert {rev["better_in_first"], rev["better_in_second"]} == {"S1", "S2 soft"}


def test_a_reversal_naming_a_prior_independent_arm_is_refused(s8_ranking) -> None:
    fake = Reversal("strong", "weak", "S1", "S8:nominal")
    with pytest.raises(ValueError, match="S8:nominal"):
        dataclasses.replace(s8_ranking, reversals=(fake,))


def test_s8_is_flagged_prior_independent_and_never_stable(s8_ranking) -> None:
    flagged = ranking_stability_dict(s8_ranking, None)["prior_independent"]
    assert [row["label"] for row in flagged] == ["S8:nominal", "S8:slow"]
    assert all(row["strategy"] == "S8" and row["reason"] for row in flagged)
    # the only reversal gone, S8 is still an untested part of the ranking
    alone = PriorRanking(
        {"a": s8_ranking.reports["strong"], "b": s8_ranking.reports["strong"]}, ()
    )
    assert ranking_stability_dict(alone, None)["stable_under_priors"] is False


def test_every_arm_has_a_variance_budget_or_a_reason_per_prior(s8_ranking) -> None:
    body = json.loads(json.dumps(ranking_stability_dict(s8_ranking, None)))
    budgets = body["variance_budget_by_prior"]
    assert list(budgets) == list(s8_ranking.reports)
    for prior, table in budgets.items():
        rows = {row["label"]: row for row in table["arms"]}
        arms = [r.arm.label for r in s8_ranking.reports[prior].rows]
        assert list(rows) == arms
        for label in ("S1", "S2 soft"):
            shares = rows[label]["fractions"]
            assert sum(shares.values()) == pytest.approx(1.0, abs=1e-9)
            assert set(shares) <= set(table["classes"]) and not rows[label]["reason"]
        for label in ("S8:nominal", "S8:slow", "S4"):
            assert rows[label]["fractions"] is None and rows[label]["reason"]
        assert "not_implemented" in rows["S4"]["reason"]
    signal = [
        next(r for r in t["arms"] if r["label"] == "S1")["fractions"][
            "signal_dependent"
        ]
        for t in budgets.values()
    ]
    assert signal[0] > signal[1]  # each prior has its own budget
