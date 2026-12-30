"""Strict shooting audit contracts (#18050)."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching import shooting_audit as audit

pytestmark = pytest.mark.unit
BUNDLE = Path(__file__).resolve().parents[3] / Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def test_grf_requires_measurements():
    forces = np.zeros((4, 3))
    assert audit.grf(forces, None, 700) == "unverified"
    assert audit.grf(forces, forces, 700) == 0
    with pytest.raises(ValueError):
        audit.grf(forces, forces[:1], 700)


def test_root_command_before_simulator_can_mask_it():
    for bad in (1e-30, np.nan):
        effort = np.zeros((8, 47))
        effort[-1, 5] = bad
        with pytest.raises(ValueError):
            audit.check_commands(effort)


def test_native_pair():
    pytest.importorskip("mujoco")
    report = audit.run(BUNDLE, 8, None)
    for name in ("tracking", "polynomial"):
        row = report[name]
        assert row["completed_steps"] == 8
        assert row["grf_bw"] == "unverified"
        assert len(row["peak_frames"]) == 4
        assert row["trajectory_sha256"]
    assert report["pd_rms_nm"] > 0
    assert report["balance_rms_nm"] > 0


def test_native_rejects_helper_and_invalid_budget():
    pytest.importorskip("mujoco")
    b = audit.InputBundle.load(BUNDLE)
    sim = audit.plant(b)
    sim.adapter.data.xfrc_applied[-1, 0] = 1
    with pytest.raises(ValueError, match="helper"):
        sim.acceleration(b.q0, b.v0, np.zeros_like(b.q0))
    with pytest.raises(ValueError, match="impact"):
        audit.run(BUNDLE, b.steps + 1, None)


def test_divergence_cannot_certify_impact(monkeypatch):
    pytest.importorskip("mujoco")
    original = audit.FullBodySimulator.step

    def interrupted(self, t, *args):
        if t >= 0.003:
            raise FloatingPointError
        return original(self, t, *args)

    monkeypatch.setattr(audit.FullBodySimulator, "step", interrupted)
    row = audit.run(BUNDLE, 8, None)["polynomial"]
    assert row["completed_steps"] == 3
    assert not row["reached_impact"]
    assert row["speed_fraction"] == "unverified"
    assert "diverged" in row["failed"]


def test_support_needs_independent_outline():
    from src.shared.python.motion_matching.contact_law import ContactSample

    zero = np.zeros(3)
    point = ContactSample(0, 0, zero, np.array([0.0, 0.0, 1.0]), zero)
    foot = {"heel_l": point}
    margins: list[float] = []
    audit.contact(foot, margins)
    assert not margins
    # Star order: read as a polygon, the centre would count as outside.
    angle = np.arange(5) * 0.8 * np.pi
    hull = np.column_stack([np.cos(angle), np.sin(angle)])
    audit.contact(foot, margins, [hull, hull])
    audit.contact(foot, margins, [hull + 3, hull])
    assert margins[0] > 0 > margins[1]
