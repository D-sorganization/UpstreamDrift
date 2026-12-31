"""The offline viewer module repeats the kinetics library exactly (#17936)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.motion_capture import swinglab_kinetics as sk

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
REPO = Path(__file__).parents[3]


def _arc(angles: np.ndarray, radius: float) -> np.ndarray:
    """Points on a circle tilted 50 degrees; angle zero is the lowest point."""
    tilt = np.radians(50.0)
    slope = np.outer(np.cos(angles), [0.0, np.cos(tilt), np.sin(tilt)])
    return radius * (np.outer(np.sin(angles), [1.0, 0.0, 0.0]) - slope)


def test_viewer_module_agrees_with_the_library() -> None:
    """The offline page carries the same presets, window, planes and wrench."""
    node = shutil.which("node")
    assert node, "Node is required to compare the viewer module"
    angles = np.linspace(-2.6, 2.6, 120) + 0.05 * np.sin(np.linspace(0, 5, 120))
    club, grip = _arc(angles, 1.7), _arc(0.9 * angles, 0.6) + [0.02, 0, 0.01]
    script = """
import { readFileSync } from 'node:fs';
import { CLUB_PRESETS, clubKinetics, shaftWindow } from './src/motion_capture/swinglab_viewer/kinetics.mjs';
import { localPlanes } from './src/motion_capture/swinglab_viewer/planes.mjs';
const { club, grip } = JSON.parse(readFileSync(0, 'utf8'));
const planes = localPlanes(club, 240), rows = clubKinetics(club, grip, planes, 240, CLUB_PRESETS.driver);
console.log(JSON.stringify({ presets: CLUB_PRESETS, window: shaftWindow(club, grip, 60), planes, rows }));
"""
    payload = json.dumps({"club": club.tolist(), "grip": grip.tolist()})
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=payload,
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    page = json.loads(result.stdout)
    assert page["presets"].keys() == sk.CLUB_PRESETS.keys()
    for name, preset in sk.CLUB_PRESETS.items():
        shown = page["presets"][name]
        assert shown["massKg"] == pytest.approx(preset.mass_kg, abs=1e-6)
        assert shown["comOffsetM"] == pytest.approx(preset.com_offset_m, abs=1e-6)
        assert shown["moi"] == pytest.approx(preset.principal_moi_kg_m2, abs=1e-6)
    assert tuple(page["window"]) == sk.shaft_horizontal_window(club, grip, seed=60)
    planes = sk.osculating_planes(club, 240.0)
    wrench = sk.club_net_wrench(club, grip, 240.0, sk.CLUB_PRESETS["driver"])
    parts = sk.decompose_force(wrench.force_n, planes.velocity_mps, planes.normal)
    for i in (2, 40, 75, 117):
        assert np.allclose(page["planes"][i]["normal"], planes.normal[i], atol=1e-9)
        row = page["rows"][i]
        assert np.allclose(row["force"], wrench.force_n[i], atol=0.01)
        assert np.allclose(row["couple"], wrench.couple_nm[i], atol=0.01)
        sizes = [np.linalg.norm(part[i]) for part in parts]
        shown = np.abs([row["tangential"], row["radial"], row["normal"]])
        assert np.allclose(shown, sizes, atol=0.01)
