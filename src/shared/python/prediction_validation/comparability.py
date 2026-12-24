"""Which measured pairs may be compared, decided without any outcome (MPL-12).

:func:`exclusion_code` receives metadata only. No field of :class:`PairMetadata`
can carry a measured value or a residual, so a pair cannot be dropped because it
disagrees with the prediction. The decision is taken before a change is formed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from src.shared.python.prediction_validation.study_plan import Observation
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    PredictionStatus,
    require_enum,
    require_text,
)

__all__ = [
    "ExcludedPair",
    "ExclusionCode",
    "PairMetadata",
    "VisitMetadata",
    "count_by_code",
    "exclusion_code",
]


class ExclusionCode(StrEnum):
    """Why a planned pair is not scored."""

    STATUS_NOT_USABLE = "status_not_usable"
    MISSING_BENCH_RECORD = "missing_bench_record"
    DERIVED_QUANTITY = "derived_quantity"
    AMBIGUOUS_SHOT_MATCH = "ambiguous_shot_match"
    EPOCH_CROSSING = "epoch_crossing"
    TOO_FEW_VALID_SHOTS = "too_few_valid_shots"


@dataclass(frozen=True)
class VisitMetadata:
    """One visit to a shaft without its outcomes.

    Attributes:
        n_valid: Shots with a usable record.
        is_ambiguous: Whether two records claim one shot.
        epoch_ids: Epochs the records name.
        instrument_ids: Instruments the records name.
    """

    n_valid: int
    is_ambiguous: bool
    epoch_ids: frozenset[str]
    instrument_ids: frozenset[str]


@dataclass(frozen=True)
class PairMetadata:
    """A held-out and a reference visit of one block, without their outcomes.

    Attributes:
        receipt_status: Status of the sealed prediction.
        has_bench_record: Whether the plan has a bench record for both shafts.
        observation: How the epoch's instrument reports the quantity.
        epoch_id: Planned epoch of the block.
        instrument_id: Planned instrument of that epoch.
        shots_needed: Shots each mean is taken over.
        reference: Visit to the reference shaft.
        held_out: Visit to the held-out shaft.
    """

    receipt_status: PredictionStatus
    has_bench_record: bool
    observation: Observation
    epoch_id: str
    instrument_id: str
    shots_needed: int
    reference: VisitMetadata
    held_out: VisitMetadata


def exclusion_code(pair: PairMetadata) -> ExclusionCode | None:
    """Return the first reason not to score the pair, or ``None``.

    Records of another instrument count as an epoch crossing, because changing
    the instrument starts a new epoch.
    """
    visits = (pair.reference, pair.held_out)
    if pair.receipt_status is not PredictionStatus.PREDICTED:
        return ExclusionCode.STATUS_NOT_USABLE
    if not pair.has_bench_record:
        return ExclusionCode.MISSING_BENCH_RECORD
    if pair.observation is not Observation.DIRECT:
        return ExclusionCode.DERIVED_QUANTITY
    if any(visit.is_ambiguous for visit in visits):
        return ExclusionCode.AMBIGUOUS_SHOT_MATCH
    if any(
        visit.epoch_ids - {pair.epoch_id} or visit.instrument_ids - {pair.instrument_id}
        for visit in visits
    ):
        return ExclusionCode.EPOCH_CROSSING
    if any(visit.n_valid < pair.shots_needed for visit in visits):
        return ExclusionCode.TOO_FEW_VALID_SHOTS
    return None


@dataclass(frozen=True)
class ExcludedPair(ContractRecord):
    """One planned pair that was not scored, and why."""

    golfer_id: str
    block_id: str
    shaft_id: str
    quantity: str
    code: ExclusionCode

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        for name in ("golfer_id", "block_id", "shaft_id", "quantity"):
            require_text(getattr(self, name), name)
        self._normalise(code=require_enum(ExclusionCode, self.code, "code"))


def count_by_code(pairs: Iterable[ExcludedPair]) -> dict[ExclusionCode, int]:
    """Return the number of excluded pairs per code, zeros included."""
    counts = Counter(pair.code for pair in pairs)
    return {code: counts[code] for code in ExclusionCode}
