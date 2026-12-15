"""Perturbation analysis package for upstream drift.

Unified platform utilities for conducting Monte Carlo sensitivity
analysis on engine dynamics.
"""

from .config import PerturbationAnalyzer, PerturbationConfig, PerturbationSummary
from .articulated_mujoco_trial_adapter import (
    ArticulatedMujocoTrialAdapter,
    ArticulatedMujocoTrialConfig,
    ArticulatedMujocoTrialResult,
    MujocoVariationBinding,
    NamedJointTorque,
)
from .cross_engine_trial_parity import (
    CrossEngineCompatibilityError,
    CrossEngineParityMetrics,
    CrossEngineTolerances,
    compare_cross_engine_trials,
)
from .cross_engine_runner import CanonicalCrossEngineReport
from .dataset_v1 import (
    ADOPTION_METRIC_ID,
    PERTURBATION_DATASET_SCHEMA_ID,
    AnchorPin,
    CoefficientVector,
    PerturbationRow,
    ResidualReport,
    SwingPerturbationDataset,
    TorqueBounds,
    adoption_success_per_simulator_call,
    require_verified_perturbation_wave,
    training_eligible_rows,
)
from .intervention_planner import (
    INTERVENTION_PLANNER_ID,
    CoefficientAxis,
    CoefficientChange,
    InterventionPlan,
    accept_after_native_replay,
    plan_torque_intervention,
)
from .canonical_trial_executor import (
    TrialEvidenceCollector,
    execute_batched_variation,
    execute_serial_variation,
)
from .canonical_trial_campaign import (
    CanonicalVariationCampaignResult,
    execute_batched_variation_campaign,
    execute_serial_variation_campaign,
)
from .double_pendulum_trial_adapter import (
    DoublePendulumTrialAdapter,
    DoublePendulumTrialConfig,
    DoublePendulumTrialResult,
)
from .disturbance import DisturbanceSpec, InjectionStage, Spectrum
from .noise import generate_noise
from .outcome_dispersion import (
    OutcomeDispersion,
    compute_outcome_dispersion,
    wrap_angle,
)
from .perturbation_base import CanonicalPerturbationBatch
from .robustness_score import compute_robustness_score
from .statistics import (
    CV_NEAR_ZERO_MEAN,
    CV_UNDEFINED_REASON,
    MetricStatistics,
    compute_metric_statistics,
    safe_cv,
)
from .tools_variation_adapter import (
    ToolsVariationCapabilities,
    ToolsVariationCompatibilityError,
    ToolsVariationGateway,
    ToolsVariationUnavailableError,
    load_tools_variation_gateway,
    probe_tools_variation,
)
from .trial_evidence import (
    CanonicalTrialEvidence,
    ClosestApproach,
    ImpactObservation,
    SampledInput,
    TrialTrace,
)
from .trial_evidence_bundle import (
    TrialEvidenceBundleSummary,
    load_trial_evidence_bundle,
    validate_trial_evidence_bundle,
    write_trial_evidence_bundle,
)

__all__ = [
    "PerturbationAnalyzer",
    "PerturbationConfig",
    "PerturbationSummary",
    "CanonicalPerturbationBatch",
    "ArticulatedMujocoTrialAdapter",
    "ArticulatedMujocoTrialConfig",
    "ArticulatedMujocoTrialResult",
    "MujocoVariationBinding",
    "NamedJointTorque",
    "generate_noise",
    "DisturbanceSpec",
    "InjectionStage",
    "Spectrum",
    "OutcomeDispersion",
    "compute_outcome_dispersion",
    "wrap_angle",
    "compute_robustness_score",
    "MetricStatistics",
    "compute_metric_statistics",
    "safe_cv",
    "CV_NEAR_ZERO_MEAN",
    "CV_UNDEFINED_REASON",
    "ToolsVariationCapabilities",
    "ToolsVariationCompatibilityError",
    "ToolsVariationGateway",
    "ToolsVariationUnavailableError",
    "load_tools_variation_gateway",
    "probe_tools_variation",
    "CanonicalTrialEvidence",
    "ClosestApproach",
    "ImpactObservation",
    "SampledInput",
    "TrialTrace",
    "TrialEvidenceBundleSummary",
    "load_trial_evidence_bundle",
    "validate_trial_evidence_bundle",
    "write_trial_evidence_bundle",
    "TrialEvidenceCollector",
    "execute_batched_variation",
    "execute_serial_variation",
    "CanonicalVariationCampaignResult",
    "execute_batched_variation_campaign",
    "execute_serial_variation_campaign",
    "DoublePendulumTrialAdapter",
    "DoublePendulumTrialConfig",
    "DoublePendulumTrialResult",
    "CrossEngineCompatibilityError",
    "CanonicalCrossEngineReport",
    "CrossEngineParityMetrics",
    "CrossEngineTolerances",
    "compare_cross_engine_trials",
    "PERTURBATION_DATASET_SCHEMA_ID",
    "ADOPTION_METRIC_ID",
    "AnchorPin",
    "CoefficientVector",
    "PerturbationRow",
    "ResidualReport",
    "TorqueBounds",
    "adoption_success_per_simulator_call",
    "require_verified_perturbation_wave",
    "training_eligible_rows",
    "SwingPerturbationDataset",
    "INTERVENTION_PLANNER_ID",
    "CoefficientAxis",
    "CoefficientChange",
    "InterventionPlan",
    "accept_after_native_replay",
    "plan_torque_intervention",
]
