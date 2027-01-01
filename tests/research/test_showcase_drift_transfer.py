"""Reproduce the two-arm showcase without opening any recorded data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.research import render_drift_transfer as render
from scripts.research import showcase_drift_transfer as show
from scripts.research.drift_phase_inputs import load_phases
from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


def test_private_run_binds_motion_and_work_to_the_same_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    monkeypatch.setattr(render, "schedule", lambda t: [0, len(t) // 2, len(t) - 1])
    root = tmp_path / "show"
    assert show.main(["--out", str(root)]) == 0
    receipt = json.loads((root / "run.json").read_bytes())
    assert receipt["impact_kind"] == "synthetic reference"
    assert receipt["lead_side"] == "left"
    for name, pin in receipt["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == pin
    phases = load_phases(root / "phases.json", receipt["files"]["phases.json"])
    a, b = phases
    assert a["time_s"][0] == receipt["marks_s"]["top"]
    assert a["time_s"][-1] == b["time_s"][0] == receipt["marks_s"]["horizontal"]
    assert b["time_s"][-1] == pytest.approx(receipt["marks_s"]["impact"] - 0.020)
    meta = json.loads((root / "render/manifest.json").read_bytes())
    assert meta["input_sha256"] == receipt["files"]["phases.json"]
    with np.load(root / "achieved.npz", allow_pickle=False) as data:
        q = data["q"]
        t = data["time_s"]
        assert len(t) == len(a["time_s"]) + len(b["time_s"]) - 1
        assert q.shape == data["qdot"].shape == (len(t), 7)
        assert data["torques_nm"].shape == (len(t), 6)
        k = len(a["time_s"]) - 1
        params = arm.TwoArmParams(**receipt["parameters"])
        for frame in meta["timeline"]:
            index = frame["sample"] + (k if frame["phase"] else 0)
            assert frame["time_s"] == t[index]
        for index in (k - 1, k):
            points = arm.kinematics(q[index], params)
            assert bool(points["left_hand"][1] > points["left_shoulder"][1]) == (
                index == k - 1
            )
    with Image.open(root / "render/work.png") as im:
        assert im.size == (render.WIDTH + show.PANEL_WIDTH, render.HEIGHT * 2)
        for section, phase in enumerate(phases):
            right = im.crop(
                (
                    show.PANEL_WIDTH,
                    section * render.HEIGHT,
                    im.width,
                    (section + 1) * render.HEIGHT,
                )
            )
            np.testing.assert_array_equal(
                np.asarray(right), np.asarray(render.draw(phase, section, -1))
            )
    with pytest.raises(FileExistsError):
        show.main(["--out", str(root)])


def test_panel_refuses_wrong_frame_clock() -> None:
    times = np.array([0.0, 0.01, 0.02])
    params = arm.TwoArmParams.publication_default()
    q = params.consistent_configuration(np.array([0.0, -0.5]), 0.16)
    panel = show.MotionPanel(times, np.tile(q, (3, 1)), params, 1)
    assert panel(0, 1, 0.01).tobytes() == panel(1, 0, 0.01).tobytes()
    with pytest.raises(ValueError, match="time"):
        panel(1, 0, 0.02)
    with pytest.raises(ValueError, match="sample"):
        panel(0, 2, 0.02)


def test_output_guard_precedes_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(show, "example", lambda: pytest.fail("must check path first"))
    with pytest.raises(ValueError, match="outside"):
        show.main(["--out", str(Path(show.__file__).with_name("media"))])
