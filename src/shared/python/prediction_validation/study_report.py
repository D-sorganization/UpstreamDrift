"""Markdown report of a paired study (epic #17175, MPL-12)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.shared.python.prediction_validation.comparability import (
    ExcludedPair,
    ExclusionCode,
    count_by_code,
)
from src.shared.python.prediction_validation.repeat_blocks import NullChangeNoise
from src.shared.python.prediction_validation.report import render_scorecard_markdown
from src.shared.python.prediction_validation.scorecard import Scorecard
from src.shared.python.prediction_validation.sealing import (
    UnblindingRecord,
    software_versions,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import StudyDataManifest
from src.shared.python.prediction_validation.vocabulary import SCORED_QUANTITIES

__all__ = ["ReportFacts", "render_study_report"]


@dataclass(frozen=True, kw_only=True)
class ReportFacts:
    """What the driver of a study knows besides its records.

    Attributes:
        planned_pairs: Pairs the plan has, over all scored quantities.
        exports_hashed: Whether the raw export files were hashed again.
        failed_openings: Loads of the held-out data under this seal that ended
            without a reading.
        noise: Noise of a measured change by scored quantity.
        sealed_versions: Software versions of the seal.
    """

    planned_pairs: int
    exports_hashed: bool
    failed_openings: int
    noise: Mapping[str, NullChangeNoise]
    sealed_versions: Mapping[str, str]


def _software(sealed: Mapping[str, str]) -> str:
    """Name the sealed versions and those that differ now."""
    current = software_versions()
    names = ", ".join(f"{name} {number}" for name, number in sealed.items())
    changed = [f"{n} {current[n]}" for n in sealed if current[n] != sealed[n]]
    if not changed:
        return f"sealed and scored with {names}"
    return (
        f"sealed with {names}; scored with {', '.join(changed)}. The predictions "
        "were computed again and agree within the declared tolerance"
    )


def _noise_section(noise: Mapping[str, NullChangeNoise]) -> list[str]:
    """Return the noise of each quantity with the between-block diagnostic."""
    rows = [
        f"- {name}: {item.repeatability_sd:.4g} {SCORED_QUANTITIES[name]} per shot, "
        f"{item.degrees_of_freedom} degrees of freedom, ratio "
        + (
            "not available"
            if item.between_block_ratio is None
            else f"{item.between_block_ratio:.2f}"
        )
        for name, item in noise.items()
    ]
    return [
        "## Noise of a Measured Change",
        "",
        "From the change between two visits to the reference shaft inside each repeat "
        "block. The ratio is the spread between blocks over this noise. It is a "
        "diagnostic and enters no limit: well above one means that conditions "
        "drifted from block to block, which cancels in a measured change.",
        "",
        *rows,
    ]


def render_study_report(
    plan: StudyPlan,
    data_manifest: StudyDataManifest,
    scorecard: Scorecard,
    unblinding: UnblindingRecord,
    excluded: Sequence[ExcludedPair],
    facts: ReportFacts,
) -> str:
    """Return the scorecard report with the study's own sections after it.

    Args:
        plan: Study plan.
        data_manifest: Raw exports and excluded shots.
        scorecard: Scorecard of the paired-study rung.
        unblinding: Log entry of the reading that was scored.
        excluded: Pairs that were not scored.
        facts: What the driver found out besides.
    """
    exports = len(data_manifest.exports)
    deviations = {
        "visits outside their planned epoch": len(data_manifest.relocated_visits),
        "shots claimed by more than one record": len(data_manifest.ambiguous_shots),
    }
    hashed = (
        f"The {exports} raw export files were hashed again and match the manifest."
        if facts.exports_hashed
        else f"The {exports} raw export files themselves were not hashed again."
    )
    grouped: dict[tuple[str, str, ExclusionCode], list[str]] = {}
    for pair in excluded:
        key = (pair.block_id, pair.shaft_id, pair.code)
        grouped.setdefault(key, []).append(pair.quantity)
    lines = [
        render_scorecard_markdown(scorecard),
        "## Study",
        "",
        f"- Study: {' '.join(plan.study_id.split())}",
        f"- Evidence use: **{unblinding.evidence_use.value}**",
        f"- Sealed manifest: `{unblinding.manifest_digest}`",
        f"- Study plan: `{plan.body_digest()}`",
        f"- Held-out data: `{unblinding.held_out_digest}`",
        f"- Earlier loads under this seal that failed: {facts.failed_openings}",
        f"- Software: {_software(facts.sealed_versions)}",
        "",
        *_noise_section(facts.noise),
        "",
        "## Excluded Pairs",
        "",
        f"{len(excluded)} of {facts.planned_pairs} planned pairs were not scored. The reason was "
        "fixed from metadata before any change was computed.",
        "",
        *(f"- {code.value}: {n}" for code, n in count_by_code(excluded).items()),
        "",
        *(
            f"- {block}, {shaft}: {code.value} ({', '.join(names)})"
            for (block, shaft, code), names in grouped.items()
        ),
        *([""] if excluded else []),
        "## Excluded Shots",
        "",
        "Declared at collection time, before unblinding:",
        "",
        *(f"- {rule}: {n}" for rule, n in data_manifest.counts().items()),
        *(f"- {name}: {n}" for name, n in deviations.items()),
        "",
        "## What Was Checked and What Cannot Be",
        "",
        "Every planned shot is present or excluded by a registered rule, and every "
        "record names a raw export whose digest was written down at collection. "
        f"{hashed} Records that were invented consistently, together with their "
        "exports, cannot be told from measured ones by software, and neither can "
        "held-out data that was opened elsewhere before sealing, a deleted log, a "
        "second attempt in a new directory or a plant that runs other models than "
        "its stages name.",
        "",
    ]
    return "\n".join(lines)
