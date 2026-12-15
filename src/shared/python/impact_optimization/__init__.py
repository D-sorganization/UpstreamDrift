"""Impact-condition optimisation contracts (SHOW-C, epic #14556)."""

from src.shared.python.impact_optimization.impact_target import (
    ImpactTarget,
    ImpactWeights,
    MeasuredImpact,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
    load_limits,
)
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactSolution,
    solve_impact_trajectory,
)
from src.shared.python.impact_optimization.trust_region import TrustRegion
from src.shared.python.impact_optimization.trust_region_acceptance import (
    MatchedSwingAcceptanceReport,
    MatchedSwingAcceptanceSpec,
    ReducedSwingModel,
    TrustRegionTargetReport,
    TrustRegionTargetSpec,
    optimize_impact_targets_in_trust_region,
    optimize_impact_targets_on_matched_swing,
)

__all__ = [
    "ImpactSolution",
    "ImpactTarget",
    "ImpactWeights",
    "MatchedSwingAcceptanceReport",
    "MatchedSwingAcceptanceSpec",
    "MeasuredImpact",
    "PhysiologicalEnvelope",
    "ReducedSwingModel",
    "TrustRegion",
    "TrustRegionTargetReport",
    "TrustRegionTargetSpec",
    "load_limits",
    "optimize_impact_targets_in_trust_region",
    "optimize_impact_targets_on_matched_swing",
    "solve_impact_trajectory",
]
