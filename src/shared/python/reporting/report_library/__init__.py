"""Report library WP1 headless core (#18326).

Stable read interface for clients: ``list_features`` / ``get_feature``
from :mod:`.registry`, and ``dispatch`` (one versioned request/result
schema) from :mod:`.core`.
"""

from .core import (
    OPERATIONS,
    REPORT_DATA_CONTRACT_VERSION,
    SCHEMA_VERSION,
    ConsentRequiredError,
    ImmutablePackageError,
    LedgerError,
    ReportLibraryError,
    ReportLibrarySchemaError,
    VarianceToleranceError,
    build_package,
    dispatch,
    read_ledger,
    validate_options,
    verify_package,
)
from .registry import (
    FeatureEntry,
    UnknownFeatureError,
    get_feature,
    list_features,
)

__all__ = [
    "OPERATIONS",
    "REPORT_DATA_CONTRACT_VERSION",
    "SCHEMA_VERSION",
    "ConsentRequiredError",
    "FeatureEntry",
    "ImmutablePackageError",
    "LedgerError",
    "ReportLibraryError",
    "ReportLibrarySchemaError",
    "UnknownFeatureError",
    "VarianceToleranceError",
    "build_package",
    "dispatch",
    "get_feature",
    "list_features",
    "read_ledger",
    "validate_options",
    "verify_package",
]
