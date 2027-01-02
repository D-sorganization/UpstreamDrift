"""Safe NPZ loading for #14756 triage step 3.

Candidate archives must never be opened with ``allow_pickle=True``: an
object array in an untrusted ``.npz`` would execute arbitrary code on load.
Plain numeric arrays and plain-text (unicode) string arrays load as before.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.visualization.simulation_viewer import (
    SimulationData,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_allocate_module() -> object:
    spec = importlib.util.spec_from_file_location(
        "allocate_swing_torques_14756",
        REPO_ROOT / "scripts" / "allocate_swing_torques.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_candidate(path: Path, *, object_labels: bool) -> Path:
    labels: np.ndarray = (
        np.asarray(["hip", "knee"], dtype=object)
        if object_labels
        else np.asarray(["hip", "knee"])
    )
    np.savez(
        path,
        time_s=np.asarray([0.0, 0.1]),
        q=np.zeros((2, 4)),
        v=np.zeros((2, 4)),
        labels=labels,
        coordinate_order=np.asarray(["root_x", "root_y"]),
    )
    return path


def test_from_npz_loads_plain_numeric_and_text_candidate(tmp_path: Path) -> None:
    path = _write_candidate(tmp_path / "candidate.npz", object_labels=False)

    data = SimulationData.from_npz(path)

    assert data.labels == ["hip", "knee"]
    assert data.coordinate_order == ["root_x", "root_y"]
    assert data.q.shape == (2, 4)


def test_from_npz_refuses_object_array_archive(tmp_path: Path) -> None:
    path = _write_candidate(tmp_path / "candidate.npz", object_labels=True)

    with pytest.raises(ValueError, match="allow_pickle=False"):
        SimulationData.from_npz(path)


def test_allocate_candidate_loader_refuses_object_array_archive(tmp_path: Path) -> None:
    module = _load_allocate_module()
    path = _write_candidate(tmp_path / "candidate.npz", object_labels=True)

    with pytest.raises(ValueError, match="allow_pickle=False"):
        module.load_candidate_npz(path)  # type: ignore[attr-defined]


def test_allocate_candidate_loader_loads_plain_candidate(tmp_path: Path) -> None:
    module = _load_allocate_module()
    path = _write_candidate(tmp_path / "candidate.npz", object_labels=False)

    loaded = module.load_candidate_npz(path)  # type: ignore[attr-defined]

    assert loaded["time_s"].shape == (2,)
    assert loaded["q"].shape == (2, 4)
