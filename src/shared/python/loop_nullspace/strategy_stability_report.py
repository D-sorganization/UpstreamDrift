"""Strategy-section body with reversals and hold-out status (NSX-95, #12724).

Pure serialisation of values :mod:`.strategy_stability` already computed: the
comparison under each prior, the pairs that flip between priors, the NSX-91
hold-out check with its intervals, the variance budget of every arm by input
class and the S1-S12 catalogue coverage.  No ranking, statistic or
strategy mathematics happens here.

Every catalogue strategy is listed per prior as ``ranked``, ``excluded`` (an
attempted arm that admission rejected) or ``not_evaluated`` (no arm, or an arm
that was not attempted), and every non-ranked cell carries a reason, so a
strategy the campaign could not run is never silently missing from the report.

Non-claim: rankings are conditional on the declared priors and are not coaching
advice until externally validated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from src.shared.python.loop_nullspace.report_serialization import json_float
from src.shared.python.loop_nullspace.sensitivity_sections import comparison_dict
from src.shared.python.loop_nullspace.strategy_arms import ArmResult
from src.shared.python.loop_nullspace.strategy_campaign import (
    ComparisonReport,
    Exclusion,
    RankedArm,
    variance_budget_table,
)
from src.shared.python.loop_nullspace.strategy_spec import (
    CATALOGUE,
    StrategyEntry,
    StrategyId,
)
from src.shared.python.loop_nullspace.strategy_stability import (
    HeldOutCheck,
    Interval,
    MembershipChange,
    PairCheck,
    PriorRanking,
    Reversal,
)

__all__ = ["ranking_stability_dict"]

_NO_ARM = "no arm for this strategy in the campaign"
_NO_HOLDOUT = "no Monte Carlo hold-out check was supplied for this campaign"
_NO_PAIR = "no pair of differently ranked arms was checked on the hold-out seeds"
_FIXED_CASES = (
    "the arm's speed cases carry their own model, so it was not evaluated under "
    "the alternative priors; its order against other arms is no reversal evidence"
)
_TOTAL_ONLY = "the evaluator reports the total variance only, with no input-class split"
_NO_TOTAL = "the budget total is not positive, so shares are undefined"


def _num(value: float | None) -> float | None:
    return None if value is None else json_float(value)


def _interval(value: Interval | None) -> list[float | None] | None:
    return None if value is None else [json_float(x) for x in value]


def _no_budget_reason(arm: ArmResult) -> str:
    if not arm.status.evaluated:
        status = arm.status.value
        return f"{status}: {arm.reason}" if arm.reason else status
    return _NO_TOTAL if arm.budget else _TOTAL_ONLY


def _budget_dict(report: ComparisonReport) -> dict[str, Any]:
    """Input-class shares of every arm in ``report``, or why it has none."""
    arms = [row.arm for row in report.rows]
    table = variance_budget_table(arms)
    return {
        "classes": list(table.classes),
        "arms": [
            {
                "label": arm.label,
                "fractions": table.rows.get(arm.label),
                "reason": "" if arm.label in table.rows else _no_budget_reason(arm),
            }
            for arm in arms
        ],
    }


def _entry_reason(entry: StrategyEntry) -> str:
    reasons = [r.reason for r in entry.representations if r.reason]
    return "; ".join(reasons) or _NO_ARM


def _row_cell(row: RankedArm) -> dict[str, Any]:
    arm = row.arm
    if row.rank is not None:
        return {"outcome": "ranked", "label": arm.label, "rank": row.rank, "reason": ""}
    exclusion = row.exclusion
    outcome = (
        "not_evaluated"
        if exclusion is None or exclusion is Exclusion.NOT_ATTEMPTED
        else "excluded"
    )
    detail = exclusion.value if exclusion is not None else arm.status.value
    reason = f"{detail}: {arm.reason}" if arm.reason else detail
    return {"outcome": outcome, "label": arm.label, "rank": None, "reason": reason}


def _strategy_cell(report: ComparisonReport, entry: StrategyEntry) -> dict[str, Any]:
    """Best cell for ``entry`` in one report: ranked, then excluded, then not run."""
    rows = [r for r in report.rows if r.arm.strategy is entry.id]
    if not rows:
        return {
            "outcome": "not_evaluated",
            "label": None,
            "rank": None,
            "reason": _entry_reason(entry),
        }
    cells = [_row_cell(r) for r in rows]
    order = {"ranked": 0, "excluded": 1, "not_evaluated": 2}
    return min(cells, key=lambda c: (order[c["outcome"]], c["rank"] or 0))


def _catalogue_rows(reports: Mapping[str, ComparisonReport]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sid, entry in CATALOGUE.items():
        rows.append(
            {
                "id": StrategyId(sid).value,
                "name": entry.name,
                "availability": entry.availability.value,
                "by_prior": {
                    prior: _strategy_cell(report, entry)
                    for prior, report in reports.items()
                },
            }
        )
    return rows


def _reversal_dict(rev: Reversal) -> dict[str, str]:
    return {
        "first_prior": rev.first_prior,
        "second_prior": rev.second_prior,
        "better_in_first": rev.better_in_first,
        "better_in_second": rev.better_in_second,
    }


def _membership_dict(change: MembershipChange) -> dict[str, Any]:
    return {
        "label": change.label,
        "ranked_in": list(change.ranked_in),
        "not_ranked_in": list(change.not_ranked_in),
    }


def _pair_dict(pair: PairCheck) -> dict[str, Any]:
    return {
        "better": pair.better,
        "worse": pair.worse,
        "paired_sd_diff": _num(pair.paired_sd_diff),
        "holdout_sd_diff": _num(pair.holdout_sd_diff),
        "paired_sd_diff_ci": _interval(pair.paired_sd_diff_ci),
        "holdout_sd_diff_ci": _interval(pair.holdout_sd_diff_ci),
        "holdout_agrees": bool(pair.holdout_agrees),
        "status": pair.status.value,
    }


def _holdout_status(check: HeldOutCheck) -> str:
    """``unstable`` outranks ``incomplete``: a contradicted pair is a finding."""
    if not check.confirmed:
        return "unstable"
    return "stable" if check.complete else "incomplete"


def _coverage_reason(check: HeldOutCheck) -> str:
    """Why the hold-out does not cover the whole ranking (empty when it does)."""
    reasons = [] if check.pairs else [_NO_PAIR]
    if check.unchecked:
        arms = ", ".join(check.unchecked)
        reasons.append(f"ranked arms without a Monte Carlo strategy: {arms}")
    return "; ".join(reasons)


def _ranked_pairs(report: ComparisonReport) -> list[tuple[str, str]]:
    """Every ``(better, worse)`` pair of differently ranked arms in ``report``."""
    ranks = {r.arm.label: r.rank for r in report.ranked if r.rank is not None}
    return [(a, b) for a in ranks for b in ranks if ranks[a] < ranks[b]]


def _with_unseen_arms(ranking: PriorRanking, check: HeldOutCheck) -> HeldOutCheck:
    """``check`` with every served arm it never mentions added to ``unchecked``."""
    seen = {label for p in check.pairs for label in (p.better, p.worse)}
    seen.update(check.failure_rates, check.unchecked)
    served = dict.fromkeys(
        row.arm.label for rep in ranking.reports.values() for row in rep.ranked
    )
    unseen = tuple(label for label in served if label not in seen)
    return replace(check, unchecked=(*check.unchecked, *unseen))


def _pair_gaps(ranking: PriorRanking, check: HeldOutCheck) -> list[str]:
    """Where the checked pairs and the served ranking disagree (empty if nowhere).

    A pair no prior ranks in that order belongs to another ranking.  A hold-out
    speaks for one prior's order, so skipped pairs are those of the prior it
    covers best; pairs of ``unchecked`` arms are already accounted for there.
    """
    checked = {(p.better, p.worse): None for p in check.pairs}
    by_prior = [_ranked_pairs(rep) for rep in ranking.reports.values()]
    foreign = [p for p in checked if not any(p in pairs for pairs in by_prior)]
    skipped = min(
        (
            [p for p in pairs if p not in checked and not {*p} & {*check.unchecked}]
            for pairs in by_prior
        ),
        key=len,
        default=[],
    )
    return [
        f"{label}: {', '.join(f'{a} over {b}' for a, b in pairs)}"
        for label, pairs in (
            ("pairs not in the served ranking", foreign),
            ("ranked pairs not checked", skipped),
        )
        if pairs
    ]


def _served_holdout_dict(
    ranking: PriorRanking, holdout: HeldOutCheck | None
) -> dict[str, Any]:
    """The hold-out body, checked against the ranking it is served with.

    A gap lowers ``stable`` to ``incomplete``; it never raises a verdict.
    """
    if holdout is None:
        return _holdout_dict(None)
    check = _with_unseen_arms(ranking, holdout)
    body = _holdout_dict(check)
    gaps = _pair_gaps(ranking, check)
    if gaps:
        body["reason"] = "; ".join(filter(None, (body["reason"], *gaps)))
        if body["status"] == "stable":
            body["status"] = "incomplete"
    return body


def _holdout_dict(check: HeldOutCheck | None) -> dict[str, Any]:
    if check is None:
        return {
            "status": "not_run",
            "reason": _NO_HOLDOUT,
            "outcome": None,
            "pairs": [],
            "reversed_pairs": [],
            "unchecked": [],
            "failure_rates": {},
            "failure_rate_cis": {},
            "ci_level": None,
            "flags": [],
        }
    return {
        "status": _holdout_status(check),
        "reason": _coverage_reason(check),
        "outcome": check.outcome,
        "pairs": [_pair_dict(p) for p in check.pairs],
        "reversed_pairs": [[p.better, p.worse] for p in check.reversals],
        "unchecked": list(check.unchecked),
        "failure_rates": {k: json_float(v) for k, v in check.failure_rates.items()},
        "failure_rate_cis": {
            k: _interval(check.failure_rate_cis.get(k)) for k in check.failure_rates
        },
        "ci_level": check.ci_level,
        "flags": list(check.flags),
    }


def _assumptions(reports: Mapping[str, ComparisonReport]) -> list[str]:
    seen: dict[str, None] = {}
    for report in reports.values():
        seen.update(dict.fromkeys(report.assumptions))
    return list(seen)


def ranking_stability_dict(
    ranking: PriorRanking, holdout: HeldOutCheck | None
) -> dict[str, Any]:
    """The ranked strategy report with reversals, hold-out and catalogue coverage.

    Preconditions (``TypeError``): ``ranking`` is a :class:`PriorRanking` and
    ``holdout`` is a :class:`HeldOutCheck` or ``None`` (reported as
    ``not_run`` with a reason, never as stable).

    Postconditions: ``catalogue`` lists every :data:`CATALOGUE` strategy in
    catalogue order with one cell per prior, each ``ranked``, ``excluded`` or
    ``not_evaluated``, and every non-ranked cell has a non-empty reason;
    ``reversals`` lists every flip of :attr:`PriorRanking.reversals` and
    ``membership_changes`` every arm ranked under some priors only.  The hold-out
    ``status`` is ``incomplete`` when a ranked arm was not checked or no pair was,
    unless a checked pair already makes it ``unstable``.  The same holds when the
    checked pairs are not those of the served ranking; ``reason`` names them.
    ``variance_budget_by_prior`` lists every arm with shares summing to one or a
    reason, ``prior_independent`` the arms the priors did not test, and an interval
    that was not supplied is ``None``, never omitted.
    """
    if not isinstance(ranking, PriorRanking):
        raise TypeError(f"ranking must be a PriorRanking, got {type(ranking)!r}")
    if holdout is not None and not isinstance(holdout, HeldOutCheck):
        raise TypeError(
            f"holdout must be a HeldOutCheck or None, got {type(holdout)!r}"
        )
    reports = ranking.reports
    return {
        "priors": {prior: comparison_dict(rep) for prior, rep in reports.items()},
        "reversals": [_reversal_dict(r) for r in ranking.reversals],
        "membership_changes": [_membership_dict(c) for c in ranking.membership_changes],
        "prior_independent": [
            {"label": a.label, "strategy": a.strategy.value, "reason": _FIXED_CASES}
            for a in ranking.prior_independent
        ],
        "stable_under_priors": bool(ranking.stable),
        "holdout": _served_holdout_dict(ranking, holdout),
        "catalogue": _catalogue_rows(reports),
        "failure_rate_by_prior": {
            prior: json_float(rep.failure_rate) for prior, rep in reports.items()
        },
        "variance_budget_by_prior": {
            prior: _budget_dict(rep) for prior, rep in reports.items()
        },
        "assumptions": _assumptions(reports),
        "non_claim": ranking.non_claim,
    }
