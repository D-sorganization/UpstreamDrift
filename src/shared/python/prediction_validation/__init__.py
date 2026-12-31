"""Measured Prediction Loop: records and gates for scored what-if predictions.

Contract layer of epic #17175. A declared intervention yields a prediction
receipt; a scorecard later compares it with held-out measurements. Importing this
package is headless and loads no physics engine, plotting or GUI library.

This facade exports the record contracts only. The pipeline is imported by
module, so that a caller loads no more than it uses:

- ``preregistration``, ``protocol``, ``sign_off``, ``signer_names``,
  ``split``: the pinned rules.
- ``prerequisites``: the audit findings that block a plant.
- ``calibration``, ``prediction``: fit on calibration data, then predict.
- ``manufactured_plant``, ``synthetic_study``, ``synthetic_validation``: the
  software rung.
- ``outcome_chain``, ``bench_record``, ``cross_engine``: the shaft plant.
- ``baselines``, ``scoring``, ``gate_statistics``, ``scorecard``, ``report``:
  the gates and the published verdict.
- ``open_data``: the MultiSenseGolf rung.
- ``study_design``, ``study_plan``, ``study_records``, ``sealing``,
  ``paired_study``: the paired study, sealed before it is unblinded.
"""

from src.shared.python.prediction_validation.claim_record import (
    ClaimRecord,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    PredictionValidationError,
    PrerequisiteError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.intervention import (
    InterventionSpec,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    MeasuredChange,
    OutcomeMeasurement,
    measured_change,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    PredictionPlant,
    checked_nuisance_parameters,
    plant_identity,
)
from src.shared.python.prediction_validation.receipt import (
    HistoricalError,
    NoiseModel,
    PredictedChange,
    PredictionReceipt,
    PromotionEvidence,
    StageProvenance,
)
from src.shared.python.prediction_validation.schema_validation import (
    SCHEMA_BASE_URI,
    load_schema,
    schemas_dir,
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import (
    ADMITTED_ADAPTATION_ASSUMPTIONS,
    DECLARED_PRIOR,
    LEAST_SQUARES_FIT,
    PARAMETER_SOURCES,
    PROMOTING_RUNGS,
    SCORED_QUANTITIES,
    SYNTHETIC_DATASET_ID,
    AdaptationAssumption,
    ClaimTier,
    ContractRecord,
    EvidenceRung,
    PredictionStatus,
    ScorecardVerdict,
    SplitMode,
    SplitRole,
    is_scorable_quantity,
    is_synthetic_dataset,
    record_digest,
    require_count,
    require_enum,
    require_finite,
    require_finite_mapping,
    require_parameter_source,
    require_scorable,
    require_scored_unit,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "ADMITTED_ADAPTATION_ASSUMPTIONS",
    "DECLARED_PRIOR",
    "LEAST_SQUARES_FIT",
    "MIN_SHOTS_PER_CONDITION",
    "PARAMETER_SOURCES",
    "PROMOTING_RUNGS",
    "SCHEMA_BASE_URI",
    "SCORED_QUANTITIES",
    "SYNTHETIC_DATASET_ID",
    "AdaptationAssumption",
    "ClaimRecord",
    "ClaimTier",
    "ContractError",
    "ContractRecord",
    "EvidenceRung",
    "HistoricalError",
    "InterventionSpec",
    "MeasuredChange",
    "NoiseModel",
    "OutcomeMeasurement",
    "ParameterEstimate",
    "PreRegistrationError",
    "PredictedChange",
    "PredictionPlant",
    "PredictionReceipt",
    "PredictionStatus",
    "PredictionValidationError",
    "PrerequisiteError",
    "PromotionEvidence",
    "ScorecardVerdict",
    "ScoringRefusedError",
    "SplitLeakError",
    "SplitMode",
    "SplitRole",
    "StageProvenance",
    "checked_nuisance_parameters",
    "is_scorable_quantity",
    "is_synthetic_dataset",
    "load_schema",
    "measured_change",
    "measurement_set_digest",
    "plant_identity",
    "record_digest",
    "require_count",
    "require_enum",
    "require_finite",
    "require_finite_mapping",
    "require_parameter_source",
    "require_scorable",
    "require_scored_unit",
    "require_sha256",
    "require_text",
    "require_text_tuple",
    "schemas_dir",
    "validate_document",
]
