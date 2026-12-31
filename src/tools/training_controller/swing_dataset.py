"""Adds a compact swing dataset folder to the dashboard's dataset library."""

from __future__ import annotations

from pathlib import Path

from src.shared.python.training import Dataset, DatasetRegistry

# The pair that ``train_inverse_cvae`` reads (COMPACT_DATASET_SCHEMA.md).
SWING_DATASET_FILES = ("trials.parquet", "timesteps.parquet")


def add_swing_dataset(registry: DatasetRegistry, folder: Path) -> Dataset:
    """Register ``folder`` and return its entry; a known folder is not added twice.

    Raises:
        ValueError: When the folder lacks one of :data:`SWING_DATASET_FILES`.
    """
    folder = folder.resolve()
    missing = [name for name in SWING_DATASET_FILES if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"{folder} has no {' or '.join(missing)}")
    for known in registry.list():
        if known.path == folder:
            return known
    dataset = Dataset(
        dataset_id=str(folder),
        name=folder.name or str(folder),
        path=folder,
        format="parquet",
        size_bytes=sum((folder / n).stat().st_size for n in SWING_DATASET_FILES),
    )
    registry.register(dataset)
    return dataset
