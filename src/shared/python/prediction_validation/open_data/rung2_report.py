"""Static Markdown report of an open-data run (MPL-10)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.shared.python.prediction_validation.open_data.rung2_records import (
    MISSING_QUANTITY,
    TOO_FEW_CALIBRATION_VALUES,
    Rung2Result,
)

__all__ = ["render_rung2_markdown"]


def _title(name: str) -> str:
    return name.replace("_", " ").title()


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    cells = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(row)} |" for row in cells] + [""]


def _scope_section(result: Rung2Result) -> list[str]:
    computed = ["- Shot-to-shot repeatability, from calibration swings only."]
    missing = ["- No physics-model prediction, error or skill: the model is blocked."]
    if result.baseline_benchmark is None:
        missing.append(
            "- No baseline comparison: held-out data was not read, because "
            f"{'; '.join(result.held_out_blockers)}."
        )
    else:
        computed.append(
            "- A comparison of the two baselines on held-out swings, for "
            f"{len(result.baseline_benchmark)} of "
            f"{len(result.protocol.scored_quantities)} quantities."
        )
    missing.append("- No equipment effect: the dataset has no equipment change.")
    return [
        "## What Was Computed",
        "",
        *computed,
        "",
        "## What Was Not Computed",
        "",
        *missing,
        "",
    ]


def _benchmark_section(result: Rung2Result) -> list[str]:
    lines = ["## Baseline Comparison", ""]
    if result.baseline_benchmark is None:
        return [*lines, "Not computed. No held-out number is reported.", ""]
    lines += [
        "Each unit is one held-out swing minus its participant's calibration "
        "mean. Positive skill means the kinematic regression beats predicting "
        "no change. It is the bar for a future physics model. The noise floor is "
        "the standard error of one held-out shot, which is not averaged, against "
        "the calibration mean. Its shot-to-shot spread includes real differences "
        "between swings, so a baseline that predicts them can fall below it.",
        "",
    ]
    rows = []
    for item in result.baseline_benchmark:
        skill = item.regression_skill
        reduction = item.mse_reduction
        rows.append(
            [
                _title(item.quantity),
                f"{item.n_units} in {item.n_clusters}",
                f"{result.noise_floors[item.quantity]:.4g} {item.unit}",
                f"{item.no_change.rmse:.4g} {item.unit}",
                f"{item.kinematic_regression.rmse:.4g} {item.unit}",
                "undefined" if skill is None else f"{skill:.3f}",
                f"{reduction.low:.4g} to {reduction.high:.4g} ({item.unit})^2",
            ]
        )
    if result.baseline_benchmark:
        confidence = result.baseline_benchmark[0].mse_reduction.confidence
        header = (
            "Quantity",
            "Swings in Participants",
            "Noise Floor",
            "No-Change RMS Error",
            "Regression RMS Error",
            "Regression Skill",
            f"Squared-Error Reduction, {confidence:.0%} Interval",
        )
        lines += _table(header, rows)
    if result.benchmark_refusals:
        lines += ["Quantities that could not be compared:", ""]
        lines += [
            f"- {_title(name)}: {reason}"
            for name, reason in result.benchmark_refusals.items()
        ]
        lines.append("")
    return lines


def _reading_section(result: Rung2Result) -> list[str]:
    if result.held_out_digest is None:
        text = "Not applicable: no held-out outcome was read."
    elif result.exploratory:
        text = (
            "**Exploratory reading.** The log in the run directory holds "
            f"{result.earlier_other_readings} earlier reading(s) of held-out "
            "outcomes under another exclusion list, prediction seal or dataset "
            "manifest, so these numbers may reflect choices made after the "
            "outcomes were seen."
        )
    else:
        text = (
            "No earlier reading under another exclusion list, prediction seal or "
            "dataset manifest is logged in the run directory. A deleted log or "
            "another directory would not show here."
        )
    return ["## Earlier Readings", "", text, ""]


def _data_section(result: Rung2Result) -> list[str]:
    read = result.held_out_digest is not None
    scope = "both roles" if read else "calibration swings only"
    swings = [
        [name, str(count), str(result.held_out_swings[name])]
        for name, count in result.calibration_swings.items()
    ]
    exclusions = [[rule, str(n)] for rule, n in result.excluded_shots.items()]
    return [
        "## Swings per Participant",
        "",
        "Held-out outcomes were read."
        if read
        else "Held-out counts come from the split plan; no held-out outcome was read.",
        "",
        *_table(["Participant", "Calibration", "Held Out"], swings),
        "## Exclusions",
        "",
        f"`{MISSING_QUANTITY}` counts pairs of swing and quantity ({scope}), and "
        f"`{TOO_FEW_CALIBRATION_VALUES}` counts pairs of participant and quantity. "
        "The other rules count swings.",
        "",
        *_table(["Rule", "Count"], exclusions),
    ]


def render_rung2_markdown(result: Rung2Result) -> str:
    """Return a static report of what was and was not computed."""
    card = result.model_scorecard
    signed = "yes" if result.protocol.signed else "no"
    identity = [
        ["Protocol", result.protocol.protocol_id],
        ["Pre-Registration Signed", signed],
        ["Pre-Registration Digest", f"`{result.preregistration_digest}`"],
        ["Split Digest", f"`{result.split_digest}`"],
        ["Manifest Digest", f"`{result.manifest_digest}`"],
        ["Declared Exclusion List Digest", f"`{result.exclusion_digest}`"],
        ["Calibration Set Digest", f"`{result.calibration_digest}`"],
        [
            "Sealed Prediction Digest",
            "not computed"
            if result.sealed_predictions is None
            else f"`{result.sealed_predictions.digest()}`",
        ],
        [
            "Held-Out Set Digest",
            "not read"
            if result.held_out_digest is None
            else f"`{result.held_out_digest}`",
        ],
    ]
    tier = card.tier_decision.tier
    lines = [
        "# Open-Data Rung Report",
        "",
        "> **This report supports no claim.** Every equipment claim stays "
        f"{tier.value}.",
        "",
        *_scope_section(result),
        "## Model Scorecard",
        "",
        f"Verdict: **{card.verdict.value}**. No number is reported.",
        "",
        *(f"- {blocker}" for blocker in card.blockers),
        "",
        *_reading_section(result),
        *_benchmark_section(result),
        *_data_section(result),
        "## Identity",
        "",
        *_table(["Field", "Value"], identity),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"
