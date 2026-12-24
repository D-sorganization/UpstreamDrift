"""Scored units of a paired study, derived from its plan and records (MPL-12).

A change is formed only inside one block: the held-out shaft's mean minus the
reference shaft's mean, each over the first planned number of valid shots. Which
pairs qualify is settled by :mod:`~.comparability` from the plan, the receipts and
the data manifest, all fixed by the seal; :func:`pair_exclusion` does not see the
records. The cluster comes from the plan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    KinematicRegression,
    no_change_prediction,
)
from src.shared.python.prediction_validation.comparability import (
    ExcludedPair,
    ExclusionCode,
    PairMetadata,
    VisitMetadata,
    exclusion_code,
)
from src.shared.python.prediction_validation.measurement import (
    OutcomeMeasurement,
    measured_change,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.study_baseline import (
    within_block_change,
)
from src.shared.python.prediction_validation.study_plan import (
    BLOCK_CLUSTER,
    BlockPlan,
    StudyPlan,
)
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    VisitKey,
    VisitRecords,
)

__all__ = [
    "ComparablePair",
    "comparable_pairs",
    "pair_exclusion",
    "scored_unit",
]

Visits = Mapping[VisitKey, VisitRecords]


@dataclass(frozen=True)
class ComparablePair:
    """One comparable pair: equally many shots on both shafts of a block."""

    block: BlockPlan
    receipt: PredictionReceipt
    reference: tuple[OutcomeMeasurement, ...]
    held_out: tuple[OutcomeMeasurement, ...]


def _visit_metadata(
    plan: StudyPlan,
    manifest: StudyDataManifest,
    block: BlockPlan,
    shaft: str,
    quantity: str,
) -> VisitMetadata:
    """Return what the seal says about the comparability of one visit."""
    shots = block.shot_ids(shaft)
    epoch, instrument = manifest.measured_in(plan, block, shaft)
    return VisitMetadata(
        n_valid=sum(not manifest.excludes(shot, quantity) for shot in shots),
        is_ambiguous=any(manifest.is_ambiguous(shot) for shot in shots),
        epoch_id=epoch,
        instrument_id=instrument,
    )


def pair_exclusion(
    plan: StudyPlan,
    manifest: StudyDataManifest,
    receipt: PredictionReceipt,
    block: BlockPlan,
    shaft: str,
    quantity: str,
) -> ExclusionCode | None:
    """Return why a planned pair may not be scored, from sealed facts alone.

    Args:
        plan: Signed study plan.
        manifest: Data manifest that the seal pins.
        receipt: Sealed answer for the block's golfer and the shaft.
        block: Scored block.
        shaft: Held-out shaft.
        quantity: Scored quantity.
    """
    instrument = plan.instrument_of(block)
    # The plan cannot hold a shaft without a bench record digest; the check is
    # kept so that the decision does not rest on that.
    benched = {item.shaft_id for item in plan.shafts if item.bench_record_digest}
    reference = plan.reference_shaft_id
    return exclusion_code(
        PairMetadata(
            receipt_status=receipt.status,
            has_bench_record={reference, shaft} <= benched,
            observation=instrument.channels[quantity].observation,
            epoch_id=block.epoch_id,
            instrument_id=instrument.instrument_id,
            shots_needed=plan.scored_shots_per_shaft,
            reference=_visit_metadata(plan, manifest, block, reference, quantity),
            held_out=_visit_metadata(plan, manifest, block, shaft, quantity),
        )
    )


def comparable_pairs(
    plan: StudyPlan,
    manifest: StudyDataManifest,
    receipts: Sequence[PredictionReceipt],
    visits: Visits,
    protocol: ScoringProtocol,
) -> tuple[tuple[ComparablePair, ...], tuple[ExcludedPair, ...]]:
    """Sort every planned pair into comparable and excluded.

    ``visits`` supplies the shots of the comparable pairs and decides nothing.
    """
    answers = dict(zip(plan.targets, receipts, strict=True))
    needed = plan.scored_shots_per_shaft
    pairs, excluded = [], []
    for block in plan.scored_blocks:
        for shaft in plan.held_out_shaft_ids:
            receipt = answers[block.golfer_id, shaft]
            for quantity in protocol.scored_quantities:
                code = pair_exclusion(plan, manifest, receipt, block, shaft, quantity)
                if code is not None:
                    excluded.append(
                        ExcludedPair(
                            block.golfer_id, block.block_id, shaft, quantity, code
                        )
                    )
                    continue
                reference = visits[block.block_id, plan.reference_shaft_id, 0, quantity]
                held_out = visits[block.block_id, shaft, 0, quantity]
                shots = (reference.values[:needed], held_out.values[:needed])
                pairs.append(ComparablePair(block, receipt, *shots))
    return tuple(pairs), tuple(excluded)


def scored_unit(
    pair: ComparablePair,
    regressions: Mapping[str, KinematicRegression],
    kinematics: Mapping[str, Mapping[str, float]],
    protocol: ScoringProtocol,
    *,
    in_range: bool = True,
) -> ScoredUnit:
    """Return the unit of one pair, clustered by the registered rule.

    Args:
        pair: Shots of both visits.
        regressions: Sealed kinematic regression by quantity.
        kinematics: Features of the held-out shots, the only thing about them that
            the regression sees.
        protocol: Resolved rules.
        in_range: Whether the regression was fitted for swings like these. If not,
            the unit has no regression baseline, and its quantity cannot be scored.
    """
    block = pair.block
    by_block = protocol.cluster == BLOCK_CLUSTER
    measured = measured_change(pair.reference, pair.held_out)
    baselines = {NO_CHANGE: no_change_prediction()}
    if in_range:
        baselines[KINEMATIC_REGRESSION] = within_block_change(
            regressions[measured.quantity], pair.reference, pair.held_out, kinematics
        )
    return ScoredUnit(
        receipt=pair.receipt,
        measured=measured,
        cluster_id=block.block_id if by_block else block.golfer_id,
        baseline_changes=baselines,
    )
