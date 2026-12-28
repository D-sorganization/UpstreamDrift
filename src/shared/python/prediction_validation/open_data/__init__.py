"""Access tooling for the CC0 MultiSenseGolf open dataset (MPL-8, #17183).

Locates a local copy outside the repository, pins its files with a manifest,
turns its annotation table into outcome records and states what it cannot
support. No dataset content is committed. Stream reading and kinematic features
live in sibling modules; import those by their full path.
"""

from src.shared.python.prediction_validation.open_data.dataset_root import (
    MULTISENSE_REGISTRY_ID,
    MULTISENSE_RIGHTS_STATUS,
    DatasetRootError,
    require_external_root,
    resolve_multisense_root,
)
from src.shared.python.prediction_validation.open_data.identifiability import (
    CLUB_DELIVERY_QUANTITIES,
    ColumnAudit,
    IdentifiabilityEntry,
    MissingColumnsError,
    audit_observed_columns,
    expected_annotation_columns,
    multisense_identifiability_audit,
    physics_plant_blockers,
)
from src.shared.python.prediction_validation.open_data.manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    FileEntry,
    ManifestReport,
    build_manifest,
    manifest_digest,
    read_manifest,
    verify_manifest,
    write_manifest,
)
from src.shared.python.prediction_validation.open_data.outcomes import (
    NATURAL_CONDITION_ID,
    load_outcome_measurements,
    swing_unit_id,
    swing_units_by_subject,
    unregistered_swings,
)

__all__ = [
    "CLUB_DELIVERY_QUANTITIES",
    "MANIFEST_FILENAME",
    "MULTISENSE_REGISTRY_ID",
    "MULTISENSE_RIGHTS_STATUS",
    "NATURAL_CONDITION_ID",
    "ColumnAudit",
    "DatasetManifest",
    "DatasetRootError",
    "FileEntry",
    "IdentifiabilityEntry",
    "ManifestReport",
    "MissingColumnsError",
    "audit_observed_columns",
    "build_manifest",
    "expected_annotation_columns",
    "load_outcome_measurements",
    "manifest_digest",
    "multisense_identifiability_audit",
    "physics_plant_blockers",
    "read_manifest",
    "require_external_root",
    "resolve_multisense_root",
    "swing_unit_id",
    "swing_units_by_subject",
    "unregistered_swings",
    "verify_manifest",
    "write_manifest",
]
