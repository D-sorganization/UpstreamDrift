"""Characterize the bounded solver-convergence audit on synthetic MAT inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

import scripts.audit_solver_convergence_9967 as audit

pytestmark = pytest.mark.unit

_FRAMES, _MARKERS = 307, 25


def _write_inputs(
    root: Path, offsets_m: list[float], *, frames_last: bool
) -> np.ndarray:
    """Write a replay and a convergence MAT whose configs offset every marker."""
    rng = np.random.default_rng(3)
    markers = rng.normal(size=(_FRAMES, _MARKERS, 3))
    state = rng.normal(size=(_FRAMES, 54))
    sio.savemat(
        str(root / "pinocchio_replay.mat"),
        {
            "time_s": np.arange(_FRAMES) / 360.0,
            "markers_m": markers,
            "native_state": state,
            "target_m": markers,
            "valid": np.ones((_FRAMES, _MARKERS)),
        },
    )
    cell = np.empty((len(offsets_m), 1), dtype=object)
    for i, offset in enumerate(offsets_m):
        q = state[:, :27].T if frames_last else state[:, :27]
        qd = state[:, 27:].T if frames_last else state[:, 27:]
        cell[i, 0] = {
            "name": f"cfg{i}",
            "solver": "ode15s",
            "reltol": "1e-6",
            "abstol": "1e-8",
            "maxstep": "1/1440",
            "elapsed_s": 1.0,
            "prediction": markers + offset,
            "q": q,
            "qd": qd,
            "qdd": q,
            "tau": q,
        }
    sio.savemat(
        str(root / "solver_convergence_simscape_results.mat"),
        {"audit_results": {"configs": cell}},
    )
    return markers


@pytest.mark.parametrize("frames_last", [False, True])
def test_audit_measures_offsets_and_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames_last: bool
) -> None:
    """A uniform marker offset shows up in every metric; equal states agree."""
    offsets = [0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    _write_inputs(tmp_path, offsets, frames_last=frames_last)
    monkeypatch.setattr(audit, "EVIDENCE_DIR", tmp_path)

    report = audit.run_convergence_audit()

    assert json.loads((tmp_path / "SOLVER_CONVERGENCE_AUDIT.json").read_text()) == (
        report
    )
    loose, reference = report["configurations"][0], report["configurations"][-1]
    expected_mm = 2.0 * np.sqrt(3.0)
    cross = loose["cross_engine_vs_pinocchio"]
    assert cross["max_euclidean_discrepancy_mm"] == pytest.approx(expected_mm)
    assert cross["max_coord_discrepancy_mm"] == pytest.approx(2.0)
    assert loose["metrics_vs_target"]["whole_rms_mm"] == pytest.approx(expected_mm)
    assert loose["first_divergence_time_s"]["time_to_1.0mm_s"] == 0.0
    assert loose["first_divergence_time_s"]["time_to_5.0mm_s"] is None
    assert reference["self_convergence_vs_refined_simscape"][
        "max_euclidean_discrepancy_mm"
    ] == pytest.approx(0.0)
    agreement = report["audit_summary"]["acceleration_agreement_t055s"]
    assert agreement == {
        "max_coordinate_state_difference_rad_m": 0.0,
        "max_velocity_state_difference_rad_s": 0.0,
    }


def test_audit_requires_both_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing MAT input stops the audit before anything is written."""
    monkeypatch.setattr(audit, "EVIDENCE_DIR", tmp_path)
    with pytest.raises(AssertionError, match="Missing Simscape convergence MAT"):
        audit.run_convergence_audit()
    assert not (tmp_path / "SOLVER_CONVERGENCE_AUDIT.json").exists()
