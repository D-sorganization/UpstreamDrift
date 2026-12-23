"""Strategy-section body with reversals and hold-out status (NSX-95, #12724).

Pure serialisation of values :mod:`.strategy_stability` already computed: the
comparison under each prior, the pairs that flip between priors, the NSX-91
hold-out check and the S1-S12 catalogue coverage.  No ranking, statistic or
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
from src.shared.python.loop_nullspace.strategy_campaign import (
    ComparisonReport,
    Exclusion,
    RankedArm,
)
from src.shared.python.loop_nullspace.strategy_spec import (
    CATALOGUE,
    StrategyEntry,
    StrategyId,
)
from src.shared.python.loop_nullspace.strategy_stability import (
    HeldOutCheck,
    MembershipChange,
    PairCheck,
    PriorRanking,
    Reversal,
)

__all__ = ["ranking_stability_dict"]

_NO_ARM = "no arm for this strategy in the campaign"
_NO_HOLDOUT = "no Monte Carlo hold-out check was supplied for this campaign"
_NO_PAIR = "no pair of differently ranked arms was checked on the hold-out seeds"


def _num(value: float | None) -> float | None:
    return None if value is None else json_float(value)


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
        "flags": list(check.flags),
    }


def _assumptions(reports: Mapping[str, ComparisonReport]) -> list[str]:
    seen: dict[str, None] = {}
    for report in reports.values():
        seen.update(dict.fromkeys(report.assumptions))
    return list(seen)


def _against_served(ranking: PriorRanking, check: HeldOutCheck) -> dict[str, Any]:
    """The hold-out body, limited to what ``check`` says about the served ranking.

    A pair counts only if some served prior ranks ``better`` above ``worse``.
    Served arms covered by no such pair join ``unchecked``.  A gap or a foreign
    pair can lower ``stable`` to ``incomplete``, never raise a verdict.
    """
    ranks = [
        {r.arm.label: r.rank for r in rep.ranked if r.rank is not None}
        for rep in ranking.reports.values()
    ]
    served = dict.fromkeys(label for by_label in ranks for label in by_label)
    foreign = [
        f"{p.better} over {p.worse}"
        for p in check.pairs
        if not any(
            p.better in r and p.worse in r and r[p.better] < r[p.worse] for r in ranks
        )
    ]
    covered = {
        label
        for p in check.pairs
        if f"{p.better} over {p.worse}" not in foreign
        for label in (p.better, p.worse)
    }
    missed = tuple(
        label for label in served if label not in covered | set(check.unchecked)
    )
    body = _holdout_dict(replace(check, unchecked=(*check.unchecked, *missed)))
    if foreign:
        note = f"pairs not in the served ranking: {', '.join(foreign)}"
        body["reason"] = "; ".join(r for r in (body["reason"], note) if r)
        if body["status"] == "stable":
            body["status"] = "incomplete"
    return body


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
    unless a checked pair already makes it ``unstable``.  A pair the served
    ranking does not hold is named in ``reason`` and never yields ``stable``.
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
        "stable_under_priors": bool(ranking.stable),
        "holdout": (
            _holdout_dict(None)
            if holdout is None
            else _against_served(ranking, holdout)
        ),
        "catalogue": _catalogue_rows(reports),
        "failure_rate_by_prior": {
            prior: json_float(rep.failure_rate) for prior, rep in reports.items()
        },
        "assumptions": _assumptions(reports),
        "non_claim": ranking.non_claim,
    }
