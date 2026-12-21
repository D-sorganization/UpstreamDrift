"""Closed-loop null-space analysis for the golf swing (NSX epic #12593)."""

from src.shared.python.loop_nullspace import balance_swing_intervention
from src.shared.python.loop_nullspace.nsx_r2_rank_gauge_verifier import (
    ConstraintGaugeComparison,
    ConstraintRowGaugePair,
    GaugeShiftInputs,
    MultiplierGaugeReport,
    NsxR2RankGaugeContractError,
    R2FourWayDecomposition,
    compare_constraint_row_gauges,
    decompose_r2_four_way_nullspace,
    verify_multiplier_gauge_invariance,
)
from src.shared.python.loop_nullspace.variability_conditioning import (
    ConditionedCovarianceResult,
    ConditionedUcmPartition,
    CovarianceConditioningError,
    CyclicOrInvalidInputError,
    MultiSwingAggregationSummary,
    SwingEnsembleAlignmentError,
    VariabilityConditioningError,
    aggregate_multiswing_variability,
    condition_sample_covariance,
    partition_conditioned_ucm,
)

__all__ = [
    "ConditionedCovarianceResult",
    "ConditionedUcmPartition",
    "ConstraintGaugeComparison",
    "ConstraintRowGaugePair",
    "CovarianceConditioningError",
    "CyclicOrInvalidInputError",
    "GaugeShiftInputs",
    "MultiSwingAggregationSummary",
    "MultiplierGaugeReport",
    "NsxR2RankGaugeContractError",
    "R2FourWayDecomposition",
    "SwingEnsembleAlignmentError",
    "VariabilityConditioningError",
    "aggregate_multiswing_variability",
    "balance_swing_intervention",
    "compare_constraint_row_gauges",
    "condition_sample_covariance",
    "decompose_r2_four_way_nullspace",
    "partition_conditioned_ucm",
    "verify_multiplier_gauge_invariance",
]
