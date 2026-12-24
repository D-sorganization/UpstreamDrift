"""Scored units of a paired study, derived from its plan and records (MPL-12).

A change is formed only inside one block: the held-out shaft's mean minus the
reference shaft's mean, each over the first planned number of valid shots. Which
pairs qualify is settled by :mod:`~.comparability` from metadata alone, before
any change exists. The cluster comes from the plan.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    KinematicRecord,
    KinematicRegression,
    fit_kinematic_regression,
    kinematic_regression_change,
    no_change_prediction,
)
from src.shared.python.prediction_validation.comparability import (
    ExcludedPair,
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
from src.shared.python.prediction_validation.study_plan import (
    BLOCK_CLUSTER,
    BlockPlan,
    StudyPlan,
)
from src.shared.python.prediction_validation.study_records import (
    StudyRecords,
    VisitKey,
    VisitRecords,
)

__all__ = [
    "ComparablePair",
    "RegressionBaseline",
    "comparable_pairs",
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


def _visit_metadata(visit: VisitRecords) -> VisitMetadata:
    """Reduce a visit to what may decide its comparability."""
    records = [record for matches in visit.shots for record in matches]
    return VisitMetadata(
        n_valid=len(visit.values),
        is_ambiguous=visit.is_ambiguous,
        epoch_ids=frozenset(str(record.epoch_id) for record in records),
        instrument_ids=frozenset(str(record.instrument_id) for record in records),
    )


def comparable_pairs(
    plan: StudyPlan,
    receipts: Sequence[PredictionReceipt],
    visits: Visits,
    protocol: ScoringProtocol,
) -> tuple[tuple[ComparablePair, ...], tuple[ExcludedPair, ...]]:
    """Sort every planned pair into comparable and excluded, from metadata."""
    answers = dict(zip(plan.targets, receipts, strict=True))
    needed = plan.scored_shots_per_shaft
    # The plan cannot hold a shaft without a bench record digest; the check is
    # kept so that the decision does not rest on that.
    benched = {shaft.shaft_id for shaft in plan.shafts if shaft.bench_record_digest}
    pairs, excluded = [], []
    for block in plan.scored_blocks:
        channels = plan.instrument_of(block).channels
        for shaft in plan.held_out_shaft_ids:
            receipt = answers[block.golfer_id, shaft]
            for quantity in protocol.scored_quantities:
                reference = visits[block.block_id, plan.reference_shaft_id, quantity]
                held_out = visits[block.block_id, shaft, quantity]
                code = exclusion_code(
                    PairMetadata(
                        receipt_status=receipt.status,
                        has_bench_record={plan.reference_shaft_id, shaft} <= benched,
                        observation=channels[quantity].observation,
                        epoch_id=block.epoch_id,
                        instrument_id=plan.instrument_of(block).instrument_id,
                        shots_needed=needed,
                        reference=_visit_metadata(reference),
                        held_out=_visit_metadata(held_out),
                    )
                )
                if code is None:
                    shots = (reference.values[:needed], held_out.values[:needed])
                    pairs.append(ComparablePair(block, receipt, *shots))
                else:
                    excluded.append(
                        ExcludedPair(
                            block.golfer_id, block.block_id, shaft, quantity, code
                        )
                    )
    return tuple(pairs), tuple(excluded)


class RegressionBaseline:
    """Kinematic regression of each quantity, fitted on calibration shots only."""

    def __init__(
        self,
        reference_shaft_id: str,
        calibration: tuple[OutcomeMeasurement, ...],
        kinematics: Mapping[str, Mapping[str, float]],
        held_out: StudyRecords,
        features: Sequence[str],
        protocol: ScoringProtocol,
    ) -> None:
        """Fit one regression per scored quantity.

        Args:
            reference_shaft_id: Shaft every change is measured against.
            calibration: Valid calibration records of all golfers.
            kinematics: Features of the calibration shots.
            held_out: Held-out records, whose kinematics are the inputs.
            features: Registered kinematic features.
            protocol: Resolved rules.
        """
        self._reference = reference_shaft_id
        self._calibration = calibration
        self._held_out_kinematics = held_out.kinematics
        self._models: dict[str, KinematicRegression] = {
            quantity: fit_kinematic_regression(
                [
                    KinematicRecord(m, kinematics[m.shot_id])
                    for m in calibration
                    if m.quantity == quantity
                ],
                features,
                protocol.ridge_lambda,
            )
            for quantity in protocol.scored_quantities
        }

    def change(self, shots: Sequence[OutcomeMeasurement]) -> float:
        """Return the predicted change for the held-out shots of one pair.

        The reference mean is the golfer's calibration mean. The block's own
        reference mean is part of the measured change, so using it would show the
        baseline its answer.
        """
        first = shots[0]
        model = self._models[first.quantity]
        reference = [
            m.value
            for m in self._calibration
            if (m.subject_id, m.condition_id, m.quantity)
            == (first.subject_id, self._reference, first.quantity)
        ]
        kinematics = self._held_out_kinematics
        rows = [
            [kinematics[shot.shot_id][name] for name in model.feature_names]
            for shot in shots
        ]
        return kinematic_regression_change(model, rows, statistics.fmean(reference))


def scored_unit(
    pair: ComparablePair, baseline: RegressionBaseline, protocol: ScoringProtocol
) -> ScoredUnit:
    """Return the unit of one pair, clustered by the registered rule."""
    block = pair.block
    by_block = protocol.cluster == BLOCK_CLUSTER
    return ScoredUnit(
        receipt=pair.receipt,
        measured=measured_change(pair.reference, pair.held_out),
        cluster_id=block.block_id if by_block else block.golfer_id,
        baseline_changes={
            NO_CHANGE: no_change_prediction(),
            KINEMATIC_REGRESSION: baseline.change(pair.held_out),
        },
    )
