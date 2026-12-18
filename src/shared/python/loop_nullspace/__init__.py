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

__all__ = [
    "ConstraintGaugeComparison",
    "ConstraintRowGaugePair",
    "GaugeShiftInputs",
    "MultiplierGaugeReport",
    "NsxR2RankGaugeContractError",
    "R2FourWayDecomposition",
    "balance_swing_intervention",
    "compare_constraint_row_gauges",
    "decompose_r2_four_way_nullspace",
    "verify_multiplier_gauge_invariance",
]
