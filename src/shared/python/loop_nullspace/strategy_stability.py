"""Ranking stability: alternative priors and held-out seeds (NSX-95, #12724).

A ranking is a prediction conditional on the declared priors, so it is reported
together with the ways it can fail:

* :func:`rank_under_priors` repeats the whole comparison in each alternative
  context (a *prior* is a full :class:`~.strategy_arms.ComparisonContext`: other
  noise amplitudes, mechanisms declared or not, a different baseline swing) and
  lists every pair of arms whose order flips between two priors as a
  :class:`Reversal`.  Nothing is averaged away: a flip is a finding.  An arm on
  fixed cases (S8) never sees the alternative prior, so a flip against it is not
  evidence: it is named in :attr:`PriorRanking.prior_independent` instead.
* :func:`heldout_stability` re-checks the linear ranking against the NSX-91
  paired Monte Carlo campaign run on independent hold-out seeds, using the
  campaign machinery (:func:`~.paired_monte_carlo.run_campaign`,
  :func:`~.paired_statistics.compare_strategies`) unchanged.  A pair is
  ``CONFIRMED`` only when the hold-out reproduces the order with a standard
  deviation difference whose interval excludes zero, ``REVERSED`` when the
  hold-out contradicts it the same way, and ``INCONCLUSIVE`` otherwise.

Both verdicts fail closed on coverage: a ranking is never ``stable`` because a
pair was not compared.  Arms that enter or leave the ranking between priors are
listed as :class:`MembershipChange`, and ranked arms with no Monte Carlo strategy
as :attr:`HeldOutCheck.unchecked`.

Non-claim: conditional on the declared priors; not coaching advice.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.shared.python.loop_nullspace.paired_mc_spec import CampaignSpec
from src.shared.python.loop_nullspace.paired_monte_carlo import (
    CampaignResult,
    Strategy,
    run_campaign,
    tally,
)
from src.shared.python.loop_nullspace.paired_statistics import (
    compare_strategies,
    holdout_consistent,
)
from src.shared.python.loop_nullspace.strategy_arms import (
    ArmResult,
    ArmSpec,
    ComparisonContext,
)
from src.shared.python.loop_nullspace.strategy_campaign import (
    ComparisonMode,
    ComparisonReport,
    MatchSettings,
    run_comparison,
)
from src.shared.python.loop_nullspace.strategy_evaluators import evaluate_arms
from src.shared.python.loop_nullspace.strategy_spec import NON_CLAIM

__all__ = [
    "HeldOutCheck",
    "MembershipChange",
    "PairCheck",
    "PriorRanking",
    "Reversal",
    "StabilityStatus",
    "heldout_stability",
    "rank_under_priors",
]

Interval = tuple[float, float]
_CI_LEVEL = 0.95
# Wilson bounds equal the rate at 0 and 1 only up to round-off
_RATE_ATOL = 1e-12


@dataclass(frozen=True)
class Reversal:
    """Two arms whose order differs between two priors."""

    first_prior: str
    second_prior: str
    better_in_first: str
    better_in_second: str


@dataclass(frozen=True)
class MembershipChange:
    """An arm ranked under some priors only, so its order cannot be compared."""

    label: str
    ranked_in: tuple[str, ...]
    not_ranked_in: tuple[str, ...]


def _ranked_labels(report: ComparisonReport) -> tuple[str, ...]:
    return tuple(r.arm.label for r in report.ranked)


@dataclass(frozen=True)
class PriorRanking:
    """One report per prior and the reversals between them.

    Invariant (``ValueError``): no reversal names a prior-independent arm.
    """

    reports: dict[str, ComparisonReport]
    reversals: tuple[Reversal, ...]
    non_claim: str = NON_CLAIM

    def __post_init__(self) -> None:
        fixed = {arm.label for arm in self.prior_independent}
        for rev in self.reversals:
            named = fixed & {rev.better_in_first, rev.better_in_second}
            if named:
                raise ValueError(
                    f"prior-independent arms cannot reverse: {sorted(named)}"
                )

    @property
    def prior_independent(self) -> tuple[ArmResult, ...]:
        """Attempted arms that never saw the priors, one per label."""
        rows = (row for rep in self.reports.values() for row in rep.rows)
        fixed = {
            arm.label: arm
            for arm in (row.arm for row in rows)
            if arm.prior_independent and arm.status.attempted
        }
        return tuple(fixed.values())

    @property
    def membership_changes(self) -> tuple[MembershipChange, ...]:
        """Arms ranked under at least one prior but not under all of them."""
        ranked = {name: _ranked_labels(rep) for name, rep in self.reports.items()}
        labels = dict.fromkeys(lab for labs in ranked.values() for lab in labs)
        changes = (
            MembershipChange(
                label,
                tuple(name for name, labs in ranked.items() if label in labs),
                tuple(name for name, labs in ranked.items() if label not in labs),
            )
            for label in labels
        )
        return tuple(c for c in changes if c.not_ranked_in)

    @property
    def stable(self) -> bool:
        """Every prior ranks the same two or more arms and no pair changes order.

        A ranked prior-independent arm was not tested, so it is never ``stable``.
        """
        fixed = {arm.label for arm in self.prior_independent}
        return (
            bool(self.reports)
            and not self.reversals
            and not any(fixed & {*_ranked_labels(r)} for r in self.reports.values())
            and not self.membership_changes
            and all(len(_ranked_labels(rep)) >= 2 for rep in self.reports.values())
        )


def _testable_ranks(report: ComparisonReport) -> dict[str, int | None]:
    """Ranks of the arms that saw the prior of ``report``."""
    return {r.arm.label: r.rank for r in report.ranked if not r.arm.prior_independent}


def _reversals(reports: Mapping[str, ComparisonReport]) -> tuple[Reversal, ...]:
    out: list[Reversal] = []
    names = list(reports)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            rank_a = _testable_ranks(reports[first])
            rank_b = _testable_ranks(reports[second])
            shared = [lab for lab in rank_a if lab in rank_b]
            for j, x in enumerate(shared):
                for y in shared[j + 1 :]:
                    d_a = rank_a[x] - rank_a[y]  # type: ignore[operator]
                    d_b = rank_b[x] - rank_b[y]  # type: ignore[operator]
                    if d_a * d_b < 0:
                        better_first, better_second = (x, y) if d_a < 0 else (y, x)
                        out.append(Reversal(first, second, better_first, better_second))
    return tuple(out)


def rank_under_priors(
    specs: Sequence[ArmSpec],
    priors: Mapping[str, ComparisonContext],
    mode: ComparisonMode,
    settings: MatchSettings | None = None,
) -> PriorRanking:
    """Evaluate and rank ``specs`` in every prior context, then list reversals.

    Preconditions (``ValueError``): at least two priors.  ``settings`` defaults to
    each prior's own clubhead speed (matched effort needs explicit settings).
    Postcondition: ``reversals`` contains every pair ranked in both of two priors
    whose strict order is opposite (ties are not reversals), except pairs with a
    prior-independent arm, which was not tested under the alternative prior.
    """
    if len(priors) < 2:
        raise ValueError("rank_under_priors needs at least two priors")
    reports: dict[str, ComparisonReport] = {}
    for name, ctx in priors.items():
        arms = evaluate_arms(specs, ctx)
        cfg = settings or MatchSettings(reference_chs_mps=ctx.chs_mps)
        reports[name] = run_comparison(arms, mode, cfg)
    return PriorRanking(reports=reports, reversals=_reversals(reports))


# ----------------------------------------------------------------- held-out
class StabilityStatus(str, Enum):
    """Verdict on one ordered pair against the hold-out seeds."""

    CONFIRMED = "confirmed"
    INCONCLUSIVE = "inconclusive"
    REVERSED = "reversed"


def _check_interval(name: str, interval: Interval, value: float, atol: float) -> None:
    """``ValueError`` unless finite, ordered and containing its estimate."""
    if len(interval) != 2:
        raise ValueError(f"{name} needs two bounds, got {interval!r}")
    low, high = interval
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name} must be finite, got {interval!r}")
    if low > high:
        raise ValueError(f"{name} must be ordered, got {interval!r}")
    if not low - atol <= value <= high + atol:
        raise ValueError(f"{name} {interval!r} must contain its estimate {value!r}")


@dataclass(frozen=True)
class PairCheck:
    """``better`` is ranked above ``worse`` by the linear model.

    ``*_sd_diff`` is ``SD(better) - SD(worse)`` of the Monte Carlo outcome (the
    linear order predicts it negative) on the paired and the hold-out seed sets;
    ``*_sd_diff_ci`` is its bootstrap interval, ``None`` when not supplied.

    Invariants (``ValueError``): an interval is finite, ordered and contains its
    estimate; a decisive ``status`` has a hold-out interval on its side of zero.
    """

    better: str
    worse: str
    paired_sd_diff: float | None
    holdout_sd_diff: float | None
    holdout_agrees: bool
    status: StabilityStatus
    paired_sd_diff_ci: Interval | None = None
    holdout_sd_diff_ci: Interval | None = None

    def __post_init__(self) -> None:
        for name in ("paired_sd_diff", "holdout_sd_diff"):
            value, interval = getattr(self, name), getattr(self, f"{name}_ci")
            if interval is None:
                continue
            if value is None:
                raise ValueError(f"{name}_ci is given without an estimate")
            _check_interval(f"{name}_ci", interval, value, 0.0)
        if self.holdout_sd_diff_ci is None:
            return
        low, high = self.holdout_sd_diff_ci
        if (self.status is StabilityStatus.CONFIRMED and not high < 0.0) or (
            self.status is StabilityStatus.REVERSED and not low > 0.0
        ):
            raise ValueError(
                f"a {self.status.value} pair needs a hold-out interval that "
                f"excludes zero on its side, got {self.holdout_sd_diff_ci!r}"
            )


@dataclass(frozen=True)
class HeldOutCheck:
    """Pair checks, per-arm hold-out failure rates and the campaign flags.

    ``unchecked`` names the ranked arms that had no Monte Carlo strategy.
    ``failure_rate_cis`` holds the Wilson interval of each rate, and ``ci_level``
    is the confidence level of every interval of the check (pairs included).

    Invariants (``ValueError``): each rate interval belongs to a reported rate, is
    finite, ordered, within [0, 1] and contains it; ``ci_level`` is in (0, 1).
    """

    outcome: str
    pairs: tuple[PairCheck, ...]
    failure_rates: dict[str, float]
    flags: tuple[str, ...]
    non_claim: str = NON_CLAIM
    unchecked: tuple[str, ...] = ()
    failure_rate_cis: dict[str, Interval] = field(default_factory=dict)
    ci_level: float | None = None

    def __post_init__(self) -> None:
        for label, interval in self.failure_rate_cis.items():
            if label not in self.failure_rates:
                raise ValueError(f"failure-rate interval of unknown arm {label!r}")
            name = f"failure-rate interval of {label!r}"
            _check_interval(name, interval, self.failure_rates[label], _RATE_ATOL)
            if interval[0] < 0.0 or interval[1] > 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {interval!r}")
        if self.ci_level is not None and not 0.0 < self.ci_level < 1.0:
            raise ValueError(f"ci_level must be in (0, 1), got {self.ci_level}")

    @property
    def reversals(self) -> tuple[PairCheck, ...]:
        """The pairs whose hold-out order reverses the linear ranking."""
        return tuple(p for p in self.pairs if p.status is StabilityStatus.REVERSED)

    @property
    def complete(self) -> bool:
        """At least one pair was checked and no ranked arm was left out."""
        return bool(self.pairs) and not self.unchecked

    @property
    def confirmed(self) -> bool:
        """No checked pair is reversed or inconclusive (says nothing on coverage)."""
        return all(p.status is StabilityStatus.CONFIRMED for p in self.pairs)

    @property
    def stable(self) -> bool:
        """The check is complete and every pair is confirmed on the hold-out."""
        return self.complete and self.confirmed


def _check_pair(
    spec: CampaignSpec,
    camp: CampaignResult,
    better: str,
    worse: str,
    outcome: str,
    **kw: Any,
) -> PairCheck:
    paired = compare_strategies(spec, camp.paired, better, worse, **kw)
    hold = compare_strategies(spec, camp.holdout, better, worse, **kw)
    first, second = paired.outcomes.get(outcome), hold.outcomes.get(outcome)
    agrees = holdout_consistent(paired, hold).get(outcome, False)
    status = StabilityStatus.INCONCLUSIVE
    if second is not None:
        low, high = second.sd_diff_ci
        if second.sd_diff < 0.0 and high < 0.0 and agrees:
            status = StabilityStatus.CONFIRMED
        elif second.sd_diff > 0.0 and low > 0.0:
            status = StabilityStatus.REVERSED
    return PairCheck(
        better,
        worse,
        None if first is None else first.sd_diff,
        None if second is None else second.sd_diff,
        bool(agrees),
        status,
        paired_sd_diff_ci=None if first is None else first.sd_diff_ci,
        holdout_sd_diff_ci=None if second is None else second.sd_diff_ci,
    )


def heldout_stability(
    report: ComparisonReport,
    strategies: Mapping[str, Strategy],
    spec: CampaignSpec,
    *,
    outcome: str,
    n_boot: int = 1000,
    seed: int = 0,
) -> HeldOutCheck:
    """Check the linear ranking of ``report`` against paired and hold-out MC.

    ``strategies`` maps an arm label to the NSX-91 :class:`Strategy` that runs
    that arm in an independent forward model (the inverse-crime check of the
    campaign applies).  Arms without a strategy are not checked and are listed
    in ``unchecked``, which keeps the result from being ``stable``.

    Preconditions (``ValueError``): two or more ranked arms with a strategy, each
    ``Strategy.name`` equal to its label, ``outcome`` a channel of ``spec``.
    Postconditions: every pair of differently ranked checked arms is reported,
    reversals included; the per-arm failure rate and its Wilson interval are the
    hold-out tally; every interval has the level ``ci_level``.
    """
    names = [r.arm.label for r in report.ranked if r.arm.label in strategies]
    ranks = {r.arm.label: r.rank for r in report.ranked}
    if len(names) < 2:
        raise ValueError(
            "heldout_stability needs two ranked arms with a Monte Carlo strategy"
        )
    for name in names:
        if strategies[name].name != name:
            raise ValueError(
                f"strategy for {name!r} is named {strategies[name].name!r}"
            )
    if outcome not in [o.name for o in spec.outcomes]:
        raise ValueError(f"unknown outcome {outcome!r}")
    camp = run_campaign(spec, [strategies[n] for n in names])
    kw = {"n_boot": n_boot, "seed": seed, "ci_level": _CI_LEVEL}
    pairs = tuple(
        _check_pair(spec, camp, better, worse, outcome, **kw)
        for i, better in enumerate(names)
        for worse in names[i + 1 :]
        if ranks[better] != ranks[worse]
    )
    tallies = {n: tally(camp.holdout.records[n], _CI_LEVEL) for n in names}
    return HeldOutCheck(
        outcome=outcome,
        pairs=pairs,
        failure_rates={n: t.failure_rate for n, t in tallies.items()},
        flags=camp.flags,
        unchecked=tuple(n for n in _ranked_labels(report) if n not in strategies),
        failure_rate_cis={n: t.failure_rate_ci for n, t in tallies.items()},
        ci_level=_CI_LEVEL,
    )
