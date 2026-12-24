"""Static Markdown and JSON rendering of a scorecard (epic #17175, MPL-10)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from src.shared.python.prediction_validation.scorecard import (
    GateResult,
    QuantityResult,
    Scorecard,
)
from src.shared.python.prediction_validation.scoring import QuantityMetrics
from src.shared.python.prediction_validation.vocabulary import (
    ClaimTier,
    EvidenceRung,
    ScorecardVerdict,
)

__all__ = ["render_scorecard_json", "render_scorecard_markdown"]

_COUNT_UNITS = frozenset({"units", "clusters"})
_SYNTHETIC_NOTICE = (
    "> **Synthetic data.** These units were generated, not measured. "
    "This scorecard supports no claim."
)


def render_scorecard_json(scorecard: Scorecard) -> str:
    """Return the scorecard as JSON with sorted keys and a final newline."""
    document = scorecard.to_dict()
    return json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _title(name: str) -> str:
    return name.replace("_", " ").title()


def _text(value: str) -> str:
    """Keep free text on one line and inside its table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def _number(value: float, unit: str) -> str:
    if unit in _COUNT_UNITS:
        return f"{value:.0f} {unit}"
    return f"{value:.4g} {unit}".rstrip()


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(cells) + " |" for cells in lines]


def _limit(gate: GateResult) -> str:
    if isinstance(gate.threshold, tuple):
        low, high = gate.threshold
        return f"from {low:.0f} to {_number(high, gate.unit)}"
    relation = {
        "min_units": "at least",
        "min_clusters": "at least",
        "min_yield": "at least",
        "accuracy": "at most",
        "interval_sharpness": "at most",
    }.get(gate.name, "above")
    return f"{relation} {_number(gate.threshold, gate.unit)}"


def _gate_rows(gates: Sequence[GateResult]) -> list[list[str]]:
    return [
        [
            _title(gate.name),
            _limit(gate),
            _number(gate.measured, gate.unit),
            "pass" if gate.passed else "FAIL",
            _text(gate.reason),
        ]
        for gate in gates
    ]


def _metric_rows(metrics: QuantityMetrics, unit: str) -> list[list[str]]:
    sign = metrics.sign_agreement
    coverage = metrics.coverage
    agreement = (
        "no eligible unit"
        if sign.fraction is None
        else f"{sign.fraction:.1%} of {sign.n_eligible} eligible units"
    )
    rows = [
        ["Root-Mean-Square Error", _number(metrics.rmse, unit)],
        ["Mean Absolute Error", _number(metrics.mae, unit)],
        ["Bias (Model Minus Measured)", _number(metrics.bias, unit)],
        ["Noise Floor", _number(metrics.noise_floor, unit)],
        ["Sign Agreement", agreement],
        [
            "Interval Coverage",
            f"{coverage.empirical:.1%} (nominal {coverage.nominal:.1%})",
        ],
    ]
    rows.append(
        ["Median Interval Width", f"{metrics.interval_sharpness:.3g} times shot noise"]
    )
    for item in metrics.comparisons:
        name = _title(item.baseline)
        reduction = item.mse_reduction
        skill = "undefined" if item.skill is None else f"{item.skill:.3f}"
        rows.append([f"Skill Versus {name}", skill])
        rows.append(
            [
                f"Squared-Error Reduction Versus {name}",
                f"{_number(reduction.estimate, f'({unit})^2')}, "
                f"{reduction.confidence:.0%} interval {reduction.low:.4g} to "
                f"{_number(reduction.high, f'({unit})^2')}",
            ]
        )
    return rows


def _quantity_section(result: QuantityResult) -> list[str]:
    lines = [
        f"## {_title(result.quantity)}",
        "",
        f"Verdict: **{result.verdict.value}** ({result.n_units} units in "
        f"{result.n_clusters} clusters).",
        "",
        *_table(
            ["Gate", "Threshold", "Measured", "Result", "Rule"],
            _gate_rows(result.gates),
        ),
        "",
    ]
    if result.metrics is None:
        return [*lines, "There is too little data to compute any metric.", ""]
    return [
        *lines,
        *_table(["Metric", "Value"], _metric_rows(result.metrics, result.unit)),
        "",
    ]


def _identity_section(scorecard: Scorecard) -> list[str]:
    rows = [
        ["Protocol", _text(scorecard.protocol_id)],
        ["Pre-Registration Signed", "yes" if scorecard.signed else "no"],
        ["Evidence Rung", scorecard.evidence_rung.value],
        ["Promotion Rule", scorecard.promotion_rule],
        ["Plant", _text(f"{scorecard.plant_id} {scorecard.plant_version}")],
        ["Population", _text(scorecard.population)],
        ["Pre-Registration Digest", f"`{scorecard.preregistration_digest}`"],
        ["Resolved Protocol Digest", f"`{scorecard.protocol_digest}`"],
        ["Split Digest", f"`{scorecard.split_digest}`"],
        ["Data Digest", f"`{scorecard.data_digest}`"],
        ["Datasets", _text(", ".join(scorecard.dataset_ids)) or "none"],
        ["Scored Interventions", str(len(scorecard.intervention_digests))],
    ]
    return ["## Identity", "", *_table(["Field", "Value"], rows), ""]


def _decision_section(scorecard: Scorecard) -> list[str]:
    decision = scorecard.tier_decision
    lines = ["## Tier Decision", ""]
    if not decision.eligible_for_promotion:
        reasons = [f"- {_text(reason)}" for reason in decision.reasons]
        return [
            *lines,
            f"The claim tier stays **{decision.tier.value}** because:",
            "",
            *reasons,
            "",
        ]
    claims = [
        f"- {_title(claim.quantity)}: root-mean-square error at most "
        f"{_number(claim.tolerance, claim.tolerance_unit)} for "
        f"{_text(claim.population)}, assuming {claim.adaptation_assumption.value}"
        for claim in scorecard.supported_claims
        if claim.tier is ClaimTier.VALIDATED
        and claim.tolerance is not None
        and claim.tolerance_unit is not None
    ]
    kept = [
        _title(claim.quantity)
        for claim in scorecard.supported_claims
        if claim.tier is not ClaimTier.VALIDATED
    ]
    note = [
        f"Not validated, and still **{ClaimTier.EXPERIMENTAL.value}** under the "
        f"registered rule `{scorecard.promotion_rule}`: {', '.join(kept)}.",
        "",
        *(f"- {_text(reason)}" for reason in scorecard.quantity_limits.values()),
        "",
    ]
    return [
        *lines,
        f"The evidence is eligible for the tier **{decision.tier.value}**:",
        "",
        *claims,
        "",
        *(note if kept else []),
    ]


def render_scorecard_markdown(scorecard: Scorecard) -> str:
    """Return the scorecard as Markdown.

    A blocked scorecard shows only its identity and the reasons. A synthetic one
    always starts with a notice that it supports no claim.
    """
    lines = ["# Prediction Scorecard", ""]
    if scorecard.evidence_rung is EvidenceRung.SYNTHETIC:
        lines += [_SYNTHETIC_NOTICE, ""]
    lines += [f"Overall verdict: **{scorecard.verdict.value}**.", ""]
    if scorecard.verdict is ScorecardVerdict.BLOCKED:
        lines += [
            "## Blockers",
            "",
            "Scoring was refused. No number is reported.",
            "",
            *(f"- {_text(blocker)}" for blocker in scorecard.blockers),
            "",
        ]
    for result in scorecard.quantities:
        lines += _quantity_section(result)
    lines += _decision_section(scorecard)
    lines += _identity_section(scorecard)
    return "\n".join(lines).rstrip("\n") + "\n"
