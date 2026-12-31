"""Exporters must tolerate channels the finalizer dropped (#18264)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.data_io.dataset_generator import DatasetGenerator
from src.shared.python.data_io.dataset_generator.config import GeneratorConfig
from src.shared.python.data_io.dataset_generator.models import TrainingDataset
from src.shared.python.engine_core.mock_engine import MockPhysicsEngine

pytestmark = pytest.mark.unit


def _dataset_without_applied_controls() -> tuple[DatasetGenerator, TrainingDataset]:
    engine = MockPhysicsEngine(num_joints=2)

    def _boom() -> np.ndarray:
        raise RuntimeError("applied control unreadable")

    engine.get_applied_control = _boom  # type: ignore[attr-defined]
    generator = DatasetGenerator(engine)
    config = GeneratorConfig(num_samples=1, duration=0.02, timestep=0.01, seed=1)
    dataset = generator.generate(config)
    assert dataset.samples[0].torques is None
    return generator, dataset


def test_csv_export_omits_unavailable_torque_columns(tmp_path: Path) -> None:
    generator, dataset = _dataset_without_applied_controls()
    out = generator.export_to_csv(dataset, tmp_path / "csv")
    header = (out / "sample_000000.csv").read_text().splitlines()[0].split(",")
    assert "q_0" in header
    assert not [name for name in header if name.startswith("tau_")]


def test_sqlite_export_stores_null_for_unavailable_torques(tmp_path: Path) -> None:
    generator, dataset = _dataset_without_applied_controls()
    out = generator.export_to_sqlite(dataset, tmp_path / "data.db")
    conn = sqlite3.connect(out)
    try:
        rows = conn.execute(
            "SELECT positions_json, torques_json FROM frames"
        ).fetchall()
    finally:
        conn.close()
    assert rows
    for positions, torques in rows:
        assert len(json.loads(positions)) == 2
        assert torques is None


def test_hdf5_export_omits_unavailable_torques(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    generator, dataset = _dataset_without_applied_controls()
    out = generator.export_to_hdf5(dataset, tmp_path / "data.hdf5")
    with h5py.File(out, "r") as handle:
        sample = handle["samples/sample_000000"]
        assert "positions" in sample
        assert "torques" not in sample
