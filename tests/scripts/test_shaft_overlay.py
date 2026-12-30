"""Video 09 impact geometry in metres. No private render assets required."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.shaft_overlay import register_curves, rendered_chains

pytestmark = pytest.mark.unit


def test_registration() -> None:
    # Frame 114, course coordinates from independent Blender cap measurements.
    mesh = np.array(
        [
            [0.76899553, 0.01264190, 0.84536380],
            [0.51918440, 0.03747371, 0.57794694],
            [0.38201504, 0.03904831, 0.42752729],
            [0.24583247, 0.03401451, 0.27628979],
            [0.11057755, 0.02568988, 0.12436671],
            [0.10150990, 0.02504212, 0.11401014],
        ]
    )
    senior = np.array(
        [
            [0.71650874, 0.01911894, 0.87682537],
            [0.51514595, 0.01956911, 0.58039555],
            [0.37808434, 0.02113671, 0.43001085],
            [0.24203251, 0.01610200, 0.27879224],
            [0.10688348, 0.00778068, 0.12690664],
            [0.03968296, 0.00343941, 0.05063705],
        ]
    )
    # Exercise both transverse components with distinct synthetic flex deltas.
    curves = np.tile(senior, (5, 1, 1))
    curves[:, 2:] += np.array([3, 2, 1, 0, 4])[:, None, None] * np.array(
        [0.0002, 0.001, -0.0001]
    )
    result = register_curves(mesh, curves)
    np.testing.assert_allclose(result[3], mesh, rtol=0, atol=1e-6)
    axis = mesh[-1] - mesh[-2]
    for curve, raw in zip(result, curves, strict=True):
        np.testing.assert_allclose(curve[0], mesh[0], rtol=0, atol=1e-6)
        assert abs((curve[-1] - mesh[-1]) @ axis / np.linalg.norm(axis)) < 1e-6
        np.testing.assert_allclose(
            curve[1:-1] - mesh[1:-1], raw[1:-1] - senior[1:-1], atol=1e-9
        )
    curves[0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="grip"):
        register_curves(mesh, curves)


def test_mesh_caps_follow_blender_transforms(tmp_path: Path) -> None:
    names = ["0_grip", "0_shaft", *(f"{7 + i}_shaft_link{i}" for i in range(4))]
    geoms = []
    for name in names:
        verts = [
            [x, y, z]
            for z in (-0.03, 0.07)
            for x, y in [(0, 0.01), (0.01, 0), (-0.01, 0), (0, -0.01)]
        ]
        geoms.append({"name": "visual_vmesh_" + name, "verts": verts})
    (tmp_path / "static_fitting.json").write_text(
        json.dumps({"geoms": geoms}), encoding="utf-8"
    )
    positions = np.zeros((1, 6, 3))
    positions[0, :, 2] = 0.03 + 0.1 * np.arange(6)
    rotations = np.tile(np.eye(3), (1, 6, 1, 1))
    rotations[0, 2] = np.diag([1, -1, -1])
    positions[0, 2, 2] += 0.04
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    path = tmp_path / "mesh_fitting.npz"
    np.savez(path, us=[476.068], X=positions, R=rotations)
    _, chains = rendered_chains(tmp_path, rotation, np.array([0.0, 0.0, 0.1]))
    np.testing.assert_allclose(
        chains[0, :, 0], [-0.1, 0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-9
    )
    positions[0, 3, 2] += 0.001
    np.savez(path, us=[476.068], X=positions, R=rotations)
    with pytest.raises(ValueError, match="disconnected"):
        rendered_chains(tmp_path, rotation, np.zeros(3))
