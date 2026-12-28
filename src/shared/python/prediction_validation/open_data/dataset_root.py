"""Locate the local MultiSenseGolf copy, which must live outside the repository.

The dataset is never committed. Its location comes from the dataset registry
(environment variable ``MULTISENSE_GOLF_ROOT``); there is no default path, so an
unconfigured machine fails instead of reading something unintended.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.errors import ContractError

__all__ = [
    "MULTISENSE_REGISTRY_ID",
    "MULTISENSE_RIGHTS_STATUS",
    "DatasetRootError",
    "require_external_root",
    "resolve_multisense_root",
]

#: Id of the raw local copy in the dataset registry.
MULTISENSE_REGISTRY_ID: Final = "multisense_golf_raw"
#: Rights status the annotation importer records for its source reference.
MULTISENSE_RIGHTS_STATUS: Final = "public_redistributable"


class DatasetRootError(ContractError):
    """The dataset root is unset, missing, or overlaps the repository."""


def require_external_root(root: str | Path) -> Path:
    """Return ``root`` resolved, if it is a directory apart from the repository.

    Raises:
        DatasetRootError: If the path is a URL, is not an existing directory,
            lies inside the repository, or contains the repository.
    """
    # Imported on use: the contract module loads NumPy.
    from src.shared.python.motion_datasets.multisense_contract import (
        MultiSenseSchemaError,
        validate_clean_room_mount_path,
    )

    repo_root = get_repo_root().resolve()
    try:
        resolved = validate_clean_room_mount_path(root, repo_root=repo_root)
    except MultiSenseSchemaError as exc:
        raise DatasetRootError(str(exc)) from exc
    if repo_root.is_relative_to(resolved):
        raise DatasetRootError(
            f"dataset root {resolved} must not contain the repository"
        )
    if not resolved.is_dir():
        raise DatasetRootError(f"dataset root is not a directory: {resolved}")
    return resolved


def resolve_multisense_root() -> Path:
    """Resolve the configured MultiSenseGolf directory.

    Raises:
        DatasetRootError: If the variable is unset or the path is unusable.
    """
    from src.shared.python.dataset_tools.registry import (
        DatasetNotFoundError,
        LocalOnlyError,
        build_default_registry,
    )

    try:
        configured = build_default_registry().resolve(MULTISENSE_REGISTRY_ID)
    except (DatasetNotFoundError, LocalOnlyError) as exc:
        raise DatasetRootError(str(exc)) from exc
    return require_external_root(configured)
