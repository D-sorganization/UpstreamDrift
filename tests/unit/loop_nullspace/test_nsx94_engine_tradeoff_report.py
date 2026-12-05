"""NSX-94 (#12723): committed cross-engine co-contraction trade-off report.

The evidence file is produced offline when MuJoCo and OpenSim are available;
default CI validates the schema and harness invariants without those engines.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.loop_nullspace.nsx94_tradeoff_report import (
    DEFAULT_EVIDENCE_PATH,
    build_tradeoff_report,
    load_tradeoff_report,
    validate_tradeoff_report,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


def test_nsx94_cocontraction_tradeoff_reported_for_muscle_engines() -> None:
    """Acceptance: MyoSuite and OpenSim trade-off curves in the evidence bundle."""
    assert DEFAULT_EVIDENCE_PATH.is_file(), (
        f"missing evidence artifact: {DEFAULT_EVIDENCE_PATH.relative_to(ROOT)}"
    )
    doc = load_tradeoff_report()
    validate_tradeoff_report(doc)
    engines = {entry["engine"] for entry in doc["entries"]}
    assert engines == {"opensim", "myosuite"}
    assert doc["validation_status"] == "UNVALIDATED"
    for entry in doc["entries"]:
        assert entry["sweep_status"] == "COMPUTED"
        assert len(entry["levels"]) >= 3
        noise = np.asarray(entry["joint_torque_noise_variance_N2m2"], dtype=np.float64)
        stiffness = np.asarray(
            entry["joint_stiffness_trace_Nm_per_rad"], dtype=np.float64
        )
        assert noise.shape == stiffness.shape == (len(entry["levels"]),)
        assert np.all(np.isfinite(noise)) and np.all(np.isfinite(stiffness))
        assert entry["noise_monotone_increasing"]
        assert entry["stiffness_monotone_increasing"]
        assert float(entry["torque_residual_max"]) < 1e-12


def test_harness_rejects_missing_engine() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"] = [e for e in bad["entries"] if e["engine"] != "myosuite"]
    with pytest.raises(ValueError, match="myosuite"):
        validate_tradeoff_report(bad)


def test_harness_rejects_not_qualified_entries() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"].append(
        {
            "engine": "fixture",
            "sweep_status": "NOT_QUALIFIED",
            "levels": [0.0, 1.0, 2.0],
            "joint_torque_noise_variance_N2m2": [1.0, 2.0, 3.0],
            "joint_stiffness_trace_Nm_per_rad": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        validate_tradeoff_report(bad)


def test_harness_rejects_non_monotone_trace() -> None:
    doc = load_tradeoff_report()
    bad = copy.deepcopy(doc)
    bad["entries"][0]["noise_monotone_increasing"] = False
    with pytest.raises(ValueError, match="monotone"):
        validate_tradeoff_report(bad)


@pytest.mark.requires_opensim
def test_regenerated_opensim_entry_matches_schema() -> None:
    from tests.helpers.opensim_support import require_opensim

    require_opensim()
    doc = build_tradeoff_report(engines=("opensim",))
    assert len(doc["entries"]) == 1
    validate_tradeoff_report(
        {
            **doc,
            "entries": doc["entries"]
            + [
                e
                for e in load_tradeoff_report()["entries"]
                if e["engine"] == "myosuite"
            ],
        }
    )


@pytest.mark.requires_mujoco
def test_regenerated_myosuite_entry_matches_schema() -> None:
    pytest.importorskip("mujoco")
    doc = build_tradeoff_report(engines=("myosuite",))
    assert len(doc["entries"]) == 1
    validate_tradeoff_report(
        {
            **doc,
            "entries": doc["entries"]
            + [
                e for e in load_tradeoff_report()["entries"] if e["engine"] == "opensim"
            ],
        }
    )


_PINNED_FIXTURE = "pinned-myoelbow-1dof6muscles"


def _myosuite_entry(doc: dict) -> dict:
    return next(e for e in doc["entries"] if e["engine"] == "myosuite")


def test_myosuite_entry_comes_from_the_pinned_myosuite_model() -> None:
    """R11: the committed ``myosuite`` row is the pinned MyoSuite elbow."""
    entry = _myosuite_entry(load_tradeoff_report())
    assert entry["fixture"] == _PINNED_FIXTURE
    sha = entry["model_sha256"]
    assert isinstance(sha, str) and len(sha) == 64
    int(sha, 16)
    assert isinstance(entry["engine_version"], str) and entry["engine_version"]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("fixture", "mjcf-antagonist-elbow", "pinned"),
        ("model_sha256", "not-a-hash", "model_sha256"),
        ("engine_version", "", "engine_version"),
    ],
)
def test_harness_rejects_a_myosuite_stand_in(
    field: str, value: str, match: str
) -> None:
    """A hand-written MJCF stand-in never satisfies the ``myosuite`` row."""
    bad = copy.deepcopy(load_tradeoff_report())
    _myosuite_entry(bad)[field] = value
    with pytest.raises(ValueError, match=match):
        validate_tradeoff_report(bad)


def test_producer_fails_closed_without_the_pinned_model(tmp_path: Path) -> None:
    """No silent fallback: a missing ``myo_sim`` checkout raises."""
    pytest.importorskip("mujoco")
    from src.shared.python.loop_nullspace import nsx94_tradeoff_report as report

    with pytest.raises(FileNotFoundError, match="myo_sim"):
        report.myosuite_elbow_model_path(tmp_path)
