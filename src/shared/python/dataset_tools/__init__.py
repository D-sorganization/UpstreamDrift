"""Dataset tooling package — compact swing dataset loader and helpers.

The compactor script (``scripts/compact_swing_dataset.py``) emits a pair
of parquet files conforming to ``COMPACT_DATASET_SCHEMA.md``. This
package hosts the typed loader and the canonical column constants that
both the compactor and the loader share — keeping the contract in one
place (DRY).
"""

from __future__ import annotations

from src.shared.python.dataset_tools.canonical import (
    CANONICAL_JOINTS,
    COEFFICIENT_LETTERS,
    SCHEMA_VERSION,
)
from src.shared.python.dataset_tools.load_compact import (
    CompactSwingDataset,
    load_compact_swing_dataset,
)
from src.shared.python.dataset_tools.registry import (
    CI_DENYLIST_EXTENSIONS,
    CI_DENYLIST_FILENAMES,
    GOLDEN_SWING_SHA256,
    HELD_CONTENT_INVENTORY,
    HELD_CONTENT_PREFIXES,
    ArtifactRecord,
    ArtifactSink,
    DatasetNotFoundError,
    DatasetRegistry,
    DatasetSpec,
    DenylistViolationError,
    HeldDatasetError,
    LocalOnlyError,
    UnknownDatasetError,
    build_default_registry,
    find_denylist_violations,
    find_held_content_violations,
    find_hold_inventory_drift,
    golden_swing,
    golden_swing_sha256,
)

__all__ = [
    "CANONICAL_JOINTS",
    "CI_DENYLIST_EXTENSIONS",
    "CI_DENYLIST_FILENAMES",
    "COEFFICIENT_LETTERS",
    "GOLDEN_SWING_SHA256",
    "HELD_CONTENT_INVENTORY",
    "HELD_CONTENT_PREFIXES",
    "ArtifactRecord",
    "ArtifactSink",
    "CompactSwingDataset",
    "DatasetNotFoundError",
    "DatasetRegistry",
    "DatasetSpec",
    "DenylistViolationError",
    "HeldDatasetError",
    "LocalOnlyError",
    "SCHEMA_VERSION",
    "UnknownDatasetError",
    "build_default_registry",
    "find_denylist_violations",
    "find_held_content_violations",
    "find_hold_inventory_drift",
    "golden_swing",
    "golden_swing_sha256",
    "load_compact_swing_dataset",
]
