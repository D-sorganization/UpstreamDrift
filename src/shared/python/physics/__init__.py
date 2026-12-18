"""Physics engines, aerodynamics, terrain, and impact models."""

from src.shared.python.physics.contact_reaction_decomposition import (
    ContactReactionDecomposition,
    ContactReactionInputs,
    ReactionPredictionMetrics,
    decompose_contact_reaction,
    evaluate_reaction_prediction,
)
from src.shared.python.physics.dimple_geometry import DimpleGeometry, dimple_adjusted_cd
from src.shared.python.physics.mud_ball import (
    MudBallAdjustment,
    mud_ball_aero_adjustments,
)
from src.shared.python.physics.swing_ball_flight_pipeline import (
    FlightSimulatorProtocol,
    PipelineResult,
    SwingBallFlightPipeline,
    SwingState,
)
from src.shared.python.physics.swing_optimizer import (
    ClubPreset,
    FlightTarget,
    OptimizationControls,
    SwingOptimizationDiagnostics,
    SwingOptimizationResult,
    SwingOptimizer,
)
from src.shared.python.physics.impact_interval_handoff import (
    ContactPlaybackFrame,
    UD_IMPACT_PLAYBACK_SCHEMA,
    UD_PRE_IMPACT_BUNDLE_FORMAT,
    export_impact_run_playback_summary,
    export_pre_impact_kernel_bundle,
    interpolate_contact_trajectory_frames,
)
from src.shared.python.physics.water_hazard import (
    WaterEntryResult,
    water_entry_kinematics,
)
from src.shared.python.physics.cross_engine_parity_contract import (
    CanonicalBodyInertiaV1,
    CrossEngineParityContractError,
    ParityToleranceSpecV1,
    ParityVerdictV1,
    canonicalize_quaternion_wxyz,
    evaluate_cross_engine_parity,
    verify_spatial_inertia_spd,
)
from src.shared.python.physics.induced_accel_gravity_audit import (
    CANONICAL_FRAME_ID,
    GRAVITY_Z_UP_MPS2,
    InducedAccelAuditError,
    InducedAccelAuditVerdict,
    InducedAccelFrameError,
    InducedAccelInputError,
    InducedAccelMassMatrixError,
    InducedAccelRolloutInputs,
    InducedAccelSample,
    TwoLinkPendulumParams,
    audit_induced_accel_pointwise,
    audit_induced_accel_rollout,
    two_link_analytic_decomposition,
)

__all__: list[str] = [
    "ContactReactionDecomposition",
    "ContactReactionInputs",
    "ReactionPredictionMetrics",
    "decompose_contact_reaction",
    "evaluate_reaction_prediction",
    "mud_ball_aero_adjustments",
    "MudBallAdjustment",
    "water_entry_kinematics",
    "WaterEntryResult",
    "DimpleGeometry",
    "dimple_adjusted_cd",
    # Swing-to-flight pipeline (Issue #5337)
    "FlightSimulatorProtocol",
    "PipelineResult",
    "SwingBallFlightPipeline",
    "SwingState",
    # Inverse swing optimization (Issue #7220)
    "ClubPreset",
    "FlightTarget",
    "OptimizationControls",
    "SwingOptimizationDiagnostics",
    "SwingOptimizationResult",
    "SwingOptimizer",
    # Impact interval handoff and pre-impact bundle export (Issues #9549, #9703)
    "ContactPlaybackFrame",
    "UD_IMPACT_PLAYBACK_SCHEMA",
    "UD_PRE_IMPACT_BUNDLE_FORMAT",
    "export_impact_run_playback_summary",
    "export_pre_impact_kernel_bundle",
    "interpolate_contact_trajectory_frames",
    # Cross-engine parity contracts (#15794)
    "CanonicalBodyInertiaV1",
    "CrossEngineParityContractError",
    "ParityToleranceSpecV1",
    "ParityVerdictV1",
    "canonicalize_quaternion_wxyz",
    "evaluate_cross_engine_parity",
    "verify_spatial_inertia_spd",
    # Induced-acceleration gravity-sign & 2-link pendulum audit (#15008)
    "CANONICAL_FRAME_ID",
    "GRAVITY_Z_UP_MPS2",
    "InducedAccelAuditError",
    "InducedAccelAuditVerdict",
    "InducedAccelFrameError",
    "InducedAccelInputError",
    "InducedAccelMassMatrixError",
    "InducedAccelRolloutInputs",
    "InducedAccelSample",
    "TwoLinkPendulumParams",
    "audit_induced_accel_pointwise",
    "audit_induced_accel_rollout",
    "two_link_analytic_decomposition",
]
