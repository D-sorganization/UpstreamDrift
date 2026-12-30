"""Strict shooting audit contracts (#18050)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching import shooting_audit as audit

pytestmark = pytest.mark.unit
BUNDLE = Path(__file__).resolve().parents[3] / Path(
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def test_inputs():
    f = np.zeros((4, 3))
    assert audit.rms([1e200, -1e200]) == 1e200
    assert audit.grf(f, None, 700) == "unverified"
    assert audit.grf(f, f, 700) == 0
    assert audit.grf(f.tolist(), f, 700) == 0
    for bad in (True, False, np.nan, np.inf, -np.inf, 0, -1.0, "700", None, [1.0]):
        with pytest.raises(audit.ShootingAuditInputError):
            audit.positive(bad)
    for bad in (True, np.nan, np.inf, -np.inf, "bad", None, []):
        with pytest.raises(audit.ShootingAuditInputError):
            audit.finite(bad)
    bad_grf: tuple[tuple[Any, Any], ...] = (
        (f[:1], 700),
        (f, 0),
        (f, -10.0),
        (f, True),
        (f, np.nan),
        (f, np.inf),
        (f, "700"),
    )
    for m, w in bad_grf:
        with pytest.raises(ValueError):
            audit.grf(f, m, w)
    z = np.zeros((1, 7))
    for x in (
        np.eye(7),
        z + np.nan,
        z + np.inf,
        z[:0],
        z.astype(bool),
        np.zeros((1, 8)),
    ):
        with pytest.raises(ValueError):
            audit.check_commands(x, 7)


def test_public_functions_have_docstrings():
    for name in (
        "finite",
        "positive",
        "rms",
        "grf",
        "check_commands",
        "plant",
        "schedules",
        "contact",
        "sample",
        "shoot",
        "run",
        "main",
    ):
        doc = getattr(audit, name).__doc__
        assert isinstance(doc, str) and doc.strip(), f"{name} missing docstring"


def test_native_pair(monkeypatch):
    pytest.importorskip("mujoco")
    shoot = audit.shoot

    def readonly(b, commands, *args):
        commands.flags.writeable = False
        env, _, measured, soles = args
        with pytest.raises(audit.ShootingAuditInputError):
            shoot(b, commands, env, 0, measured, soles)
        target = b.target_q.copy()
        target[8] = target[7]
        with pytest.raises(audit.ShootingAuditInputError, match="positive"):
            shoot(replace(b, target_q=target), commands, *args)
        return shoot(b, commands, *args)

    monkeypatch.setattr(audit, "shoot", readonly)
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
    assert row["diverged"] and row["expected_steps"] == 8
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
    with pytest.raises(audit.ShootingAuditGeometryError):
        audit.contact(foot, margins, [np.zeros((3, 2))])
    assert margins[0] > 0 > margins[1]


def test_pickle(tmp_path, monkeypatch):
    import sys

    path = tmp_path / "soles.npy"
    np.save(path, np.array([None]))
    monkeypatch.setattr(sys, "argv", ["x", "b", "8", "--worker", "--soles", str(path)])
    with pytest.raises(audit.ShootingAuditSecurityError):
        audit.main()
