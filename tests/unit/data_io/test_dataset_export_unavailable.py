"""Exporters must tolerate channels the finalizer dropped (#18264)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.data_io.dataset_generator import DatasetGenerator
from src.shared.python.data_io.dataset_generator.config import (
    ControlProfile,
    GeneratorConfig,
)
from src.shared.python.data_io.dataset_generator.labels import (
    ActuationKind,
    ChannelAvailability,
)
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


class _NoAppliedControlEngine(MockPhysicsEngine):
    """Engine with no readable applied control (getter absent)."""

    get_applied_control = None  # type: ignore[assignment]


def _generate_with(engine: MockPhysicsEngine):
    generator = DatasetGenerator(engine)
    config = GeneratorConfig(
        num_samples=1,
        duration=0.02,
        timestep=0.01,
        seed=1,
        record_drift_control=True,
        control_profiles=[
            ControlProfile(
                name="constant",
                profile_type="constant",
                parameters={"magnitude": 2.0},
            )
        ],
    )
    return generator.generate(config).samples[0]


def test_engine_without_get_applied_control_is_not_labelled_applied() -> None:
    sample = _generate_with(_NoAppliedControlEngine(num_joints=2))

    assert sample.requested_controls is not None
    np.testing.assert_allclose(sample.requested_controls, 2.0)
    assert sample.applied_controls is None
    assert sample.torques is None
    evidence = sample.channel_evidence["applied_controls"]
    assert evidence.availability is ChannelAvailability.UNAVAILABLE
    assert sample.actuation_kind is ActuationKind.UNAVAILABLE
    # Control accelerations derive from the applied tau; with no applied
    # control they must not be computed from the requested copy.
    assert sample.control_accelerations is None
    # Drift is independent of tau and stays available.
    assert sample.drift_accelerations is not None


def test_failed_get_applied_control_drops_control_accelerations() -> None:
    engine = MockPhysicsEngine(num_joints=2)

    def _boom() -> np.ndarray:
        raise RuntimeError("applied control unreadable")

    engine.get_applied_control = _boom  # type: ignore[attr-defined]
    sample = _generate_with(engine)

    assert sample.applied_controls is None
    assert sample.torques is None
    assert sample.actuation_kind is ActuationKind.UNAVAILABLE
    assert sample.control_accelerations is None


def test_engine_with_get_applied_control_keeps_control_accelerations() -> None:
    sample = _generate_with(MockPhysicsEngine(num_joints=2))

    assert sample.applied_controls is not None
    assert sample.control_accelerations is not None
    assert sample.actuation_kind is ActuationKind.APPLIED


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
