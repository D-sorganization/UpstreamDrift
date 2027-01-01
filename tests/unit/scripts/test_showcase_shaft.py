"""Synthetic chain replay through the high-quality frame launcher."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.showcase_frames.shaft import deform

pytestmark = pytest.mark.unit


def chain(angle=0.4):
    # Two exported tapered_tube meshes, tip ring first, then butt ring and caps.
    phi = np.arange(24) * np.pi / 12
    ring = np.column_stack((np.zeros(24), np.cos(phi), np.sin(phi)))
    end = np.array([0.1, 0, 0])
    geoms = []
    for i, name in enumerate(("0_shaft", "1_shaft_link0")):
        vertices = np.vstack(
            (
                end + ring * (0.005 - i * 0.001),
                ring * (0.006 - i * 0.001),
                end,
                np.zeros(3),
            )
        )
        geoms.append(
            {"name": "visual_vmesh_" + name, "mat": "steel", "verts": vertices.tolist()}
        )
    geoms.append({"name": "visual_vmesh_1_head", "verts": [[0, 0, 0]]})
    r = np.tile(np.eye(3), (2, 3, 1, 1))
    c, s = np.cos(angle), np.sin(angle)
    r[1, 1:] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    x = np.zeros((2, 3, 3))
    x[:, 1] = end
    x[:, 2] = end + r[:, 1] @ end
    return {"geoms": geoms, "skins": []}, {
        "V": np.ones((2, 3, 3), np.float32),
        "X": x,
        "R": r.reshape(2, 3, 9),
        "us": np.arange(2),
    }


def test_one_shared_ring_per_solver_station():
    scene, poses = chain()
    tip = poses["X"][:, 2].copy()
    deform(scene, poses)
    assert [g["name"] for g in scene["geoms"]] == ["visual_vmesh_1_head"]
    assert poses["R"].shape == (2, 1, 9)
    np.testing.assert_array_equal(poses["X"][:, 0], tip)
    np.testing.assert_array_equal(poses["V"][:, :3], 1)
    (skin,) = scene["skins"]
    assert skin["va"] == 3 and skin["mat"] == "steel"
    rings = poses["V"][:, 3:].reshape(2, 3, -1, 3)
    centers = rings.mean(axis=2)
    np.testing.assert_allclose(centers[:, 2], tip, atol=1e-7)
    np.testing.assert_allclose(centers[:, 1], [[0.1, 0, 0]] * 2, atol=1e-7)
    np.testing.assert_allclose(
        np.linalg.norm(rings - centers[:, :, None], axis=-1)[0, :, 0],
        [0.006, 0.005, 0.004],
        atol=1e-7,
    )
    faces = np.array(skin["faces"])
    n = rings.shape[2]
    assert faces.shape == (4 * n, 3)
    assert set(faces[faces < n * 2]) >= set(range(n * 2))
    assert set(faces[: 2 * n].ravel()) & set(faces[2 * n :].ravel()) == set(
        range(n, 2 * n)
    )


@pytest.mark.parametrize(("index", "error"), [(1, "joint"), (2, "hosel")])
def test_detached_pose_rejected(index, error):
    scene, poses = chain()
    poses["X"][1, index, 2] += 0.001
    with pytest.raises(ValueError, match=error):
        deform(scene, poses)


def test_fold_rejected_instead_of_clamped():
    with pytest.raises(ValueError, match="curvature"):
        deform(*chain(np.pi))


def test_launcher_replays_only_the_skin_and_preserves_inputs(tmp_path):
    from scripts.showcase_frames.job import RenderJob, render

    scene, poses = chain()
    source = tmp_path / "static_test.json"
    source.write_text(json.dumps(scene))
    np.savez(tmp_path / "mesh_test.npz", **poses)
    job = RenderJob(source, source, tmp_path, "test", "keys", 1)
    job.timeline.write_text(json.dumps({"frames": [{}, {}], "keys": [1]}))

    def run(command, *, env, check):
        work = Path(env["SHOWCASE_WORK"])
        assert work != tmp_path
        assert (
            json.loads((work / source.name).read_text())["skins"][0]["name"]
            == "shaft_tube"
        )
        with np.load(work / "mesh_test.npz") as z:
            assert z["X"].shape == (2, 1, 3)
            np.testing.assert_array_equal(z["us"], poses["us"])
        for path in job.expected_frames():
            target = work / path.relative_to(tmp_path)
            target.parent.mkdir(parents=True)
            target.write_bytes(b"synthetic")
        return subprocess.CompletedProcess(command, 0)

    assert render(job, run) == 2
    assert json.loads(source.read_text()) == scene
    assert all(p.read_bytes() == b"synthetic" for p in job.expected_frames())


def test_hosel_rotation_must_follow_tip_even_at_fixed_seat():
    scene, poses = chain()
    poses["R"][1, 2] = np.eye(3).ravel()
    with pytest.raises(ValueError, match="hosel"):
        deform(scene, poses)


def test_lossy_mesh_fails_solver_gate():
    scene, poses = chain()
    poses["V"] = poses["V"].astype(np.float16)
    with pytest.raises(ValueError, match="mesh-to-solver"):
        deform(scene, poses)


def test_reject_curvature_if_ring_projection_consumes_short_link():
    scene, poses = chain(1.4)
    # Shorten the root span only, retaining the joint and the posed head.
    verts = np.array(scene["geoms"][0]["verts"])
    verts[verts[:, 0] == 0, 0] = 0.099
    scene["geoms"][0]["verts"] = verts.tolist()
    with pytest.raises(ValueError, match="curvature"):
        deform(scene, poses)
