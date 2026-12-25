"""NSX-95 (#12724): a stability verdict must cover the ranking it speaks for.

"Rankings are stable on hold-out seeds, or the reversal is reported" is only
honest when every ranked arm was checked.  An arm with no Monte Carlo strategy,
a check with no pair, or an arm that is ranked under one prior and excluded under
another must never be summarised as ``stable``.
"""

from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("highspy")
pytest.importorskip("clarabel")

from src.shared.python.loop_nullspace.paired_monte_carlo import (  # noqa: E402
    Strategy,
    wilson_interval,
)
from src.shared.python.loop_nullspace.replay_spec import ReplayMode  # noqa: E402
from src.shared.python.loop_nullspace.strategy_arms import ArmSpec  # noqa: E402
from src.shared.python.loop_nullspace.strategy_campaign import (  # noqa: E402
    ComparisonMode,
    MatchSettings,
    run_comparison,
)
from src.shared.python.loop_nullspace.strategy_evaluators import (  # noqa: E402
    evaluate_arms,
)
from src.shared.python.loop_nullspace.strategy_spec import StrategyId  # noqa: E402
from src.shared.python.loop_nullspace.strategy_stability import (  # noqa: E402
    HeldOutCheck,
    PairCheck,
    PriorRanking,
    StabilityStatus,
    heldout_stability,
    rank_under_priors,
)
from src.shared.python.loop_nullspace.strategy_stability_report import (  # noqa: E402
    ranking_stability_dict,
)
from tests.unit.loop_nullspace import _noise_aware_fixtures as fx  # noqa: E402
from tests.unit.loop_nullspace import _strategy_fixtures as sf  # noqa: E402
from tests.unit.loop_nullspace.test_strategy_campaign import (  # noqa: E402
    INTEGRATOR,
    _scaled_runner,
)

pytestmark = pytest.mark.unit

MATCH = MatchSettings(reference_chs_mps=sf.NOMINAL_CHS)
SPECS = (
    ArmSpec(StrategyId.S1, "S1"),
    ArmSpec(StrategyId.S2, "S2", impedance=sf.impedance()),
)


@pytest.fixture(scope="module")
def arms():
    return evaluate_arms(SPECS, sf.comparison())


def _check(arms, scales: dict[str, float]) -> HeldOutCheck:
    """Hold-out check of ``arms`` with a Monte Carlo runner per ``scales`` label."""
    report = run_comparison(arms, ComparisonMode.MATCHED_CHS, MATCH)
    strategies = {
        name: Strategy(name, _scaled_runner(s), ReplayMode.OPEN_LOOP, INTEGRATOR)
        for name, s in scales.items()
    }
    spec = fx.mc_campaign_spec(fx.strong_spec(), 400, 400)
    return heldout_stability(report, strategies, spec, outcome="y", n_boot=100)


def _ranked_labels(arms) -> list[str]:
    report = run_comparison(arms, ComparisonMode.MATCHED_CHS, MATCH)
    return [r.arm.label for r in report.ranked]


def _prior_ranking(match: MatchSettings | None = None, slow_chs: float = 40.0):
    priors = {
        "nominal": sf.comparison(),
        "other": sf.comparison(chs=slow_chs, k=(0.4, 0.9)),
    }
    return rank_under_priors(SPECS, priors, ComparisonMode.MATCHED_CHS, match)


def test_a_ranked_arm_without_a_holdout_strategy_is_not_stable(arms) -> None:
    extra = dataclasses.replace(
        arms[0], label="unchecked", face_variance=0.999 * arms[0].baseline_variance
    )
    pool = (*arms, extra)
    better, worse = (n for n in _ranked_labels(pool) if n != "unchecked")
    check = _check(pool, {better: 1.0, worse: 2.0})
    assert [p.status for p in check.pairs] == [StabilityStatus.CONFIRMED]
    assert not check.stable
    assert check.unchecked == ("unchecked",)


def test_tied_arms_leave_no_pair_and_are_not_stable(arms) -> None:
    twin = dataclasses.replace(arms[0], label="twin")
    check = _check((arms[0], twin), {"S1": 1.0, "twin": 1.0})
    assert check.pairs == () and not check.stable
    assert check.unchecked == ()


def test_a_fully_covered_confirmed_ranking_stays_stable(arms) -> None:
    better, worse = _ranked_labels(arms)
    check = _check(arms, {better: 1.0, worse: 2.0})
    assert check.stable and check.unchecked == ()


def test_the_campaign_intervals_are_carried_into_the_check(arms) -> None:
    better, worse = _ranked_labels(arms)
    check = _check(arms, {better: 1.0, worse: 2.0})
    (pair,) = check.pairs
    paired, held = pair.paired_sd_diff_ci, pair.holdout_sd_diff_ci
    assert paired[0] <= pair.paired_sd_diff <= paired[1]
    assert held[0] <= pair.holdout_sd_diff <= held[1] < 0.0
    assert paired != held  # each seed set has its own interval
    expected = wilson_interval(0, 400)
    assert check.failure_rate_cis == {better: expected, worse: expected}
    assert check.ci_level == 0.95


def test_an_arm_that_leaves_the_ranking_between_priors_is_reported() -> None:
    result = _prior_ranking(MATCH, slow_chs=30.0)
    # nothing is ranked in both priors, so no pair can reverse
    assert result.reversals == () and not result.stable
    assert {c.label for c in result.membership_changes} == {"S1", "S2"}
    for change in result.membership_changes:
        assert change.ranked_in == ("nominal",)
        assert change.not_ranked_in == ("other",)
    body = ranking_stability_dict(result, None)
    assert body["stable_under_priors"] is False
    assert body["membership_changes"][0]["not_ranked_in"] == ["other"]


def test_a_prior_that_ranks_no_pair_is_not_stable() -> None:
    result = _prior_ranking(MatchSettings(reference_chs_mps=60.0))
    assert result.reversals == () and not result.stable
    assert result.membership_changes == ()


def test_an_arm_missing_from_one_prior_that_still_ranks_pairs(arms) -> None:
    extra = dataclasses.replace(
        arms[0], label="extra", face_variance=0.999 * arms[0].baseline_variance
    )
    reports = {
        name: run_comparison(pool, ComparisonMode.MATCHED_CHS, MATCH)
        for name, pool in (("nominal", (*arms, extra)), ("other", arms))
    }
    result = PriorRanking(reports=reports, reversals=())
    assert not result.stable
    (change,) = result.membership_changes
    assert change.label == "extra" and change.not_ranked_in == ("other",)


def test_a_ranking_with_no_prior_at_all_is_not_stable() -> None:
    # "every prior ranks two arms" over nothing is vacuous, as for an empty check
    assert PriorRanking({}, ()).stable is False


def _section(status: StabilityStatus, unchecked: tuple[str, ...]) -> dict:
    # the order the served ranking has, else the pair is another ranking's (#17112)
    pair = PairCheck("S2", "S1", -0.2, -0.1, True, status)
    check = HeldOutCheck("y", (pair,), {"S1": 0.0}, (), unchecked=unchecked)
    return ranking_stability_dict(_prior_ranking(), check)["holdout"]


def test_the_section_names_the_unchecked_arms() -> None:
    hold = _section(StabilityStatus.CONFIRMED, ("S3",))
    assert hold["status"] == "incomplete"
    assert hold["unchecked"] == ["S3"] and "S3" in hold["reason"]
    # a contradicted pair is a finding, never softened to "incomplete"
    assert _section(StabilityStatus.REVERSED, ("S3",))["status"] == "unstable"
    assert _section(StabilityStatus.CONFIRMED, ())["status"] == "stable"
