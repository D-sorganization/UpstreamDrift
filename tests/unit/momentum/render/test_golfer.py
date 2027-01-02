"""Posed golfer meshes, from synthetic triangles only."""

import json

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.render.golfer import Golfer
from src.shared.python.momentum.render.pose import synthetic_pose


def _files(tmp_path, pose):
    head = pose.segments["head"][0, 1]
    foot = pose.segments["r_shank"][0, 1]
    tri = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
    skin = np.concatenate([head + tri, foot + tri]).astype(np.float32)
    static = {
        "mats": {"m": {"rgba": [0.1, 0.2, 0.3, 1.0]}},
        "skins": [
            {"name": "s", "mat": "m", "va": 0, "vn": 6, "faces": [[0, 1, 2], [3, 4, 5]]}
        ],
        "geoms": [
            {"name": "g", "mat": "m", "verts": tri.tolist(), "faces": [[0, 1, 2]]}
        ],
    }
    (tmp_path / "s.json").write_text(json.dumps(static))
    np.savez(
        tmp_path / "m.npz",
        us=np.array([0.0, 10.0]),
        V=np.stack([skin, skin + 1.0]),
        X=np.zeros((2, 1, 3)),
        R=np.tile(np.eye(3).ravel(), (2, 1, 1)),
    )
    return tmp_path / "m.npz", tmp_path / "s.json"


def test_skin_is_interpolated_between_samples(tmp_path):
    pose = synthetic_pose()
    golfer = Golfer.load(*_files(tmp_path, pose))
    first = golfer.surfaces(0.0)[0].data.points
    half = golfer.surfaces(5.0)[0].data.points
    assert half == pytest.approx(first + 0.5, abs=1e-6)
    assert golfer.surfaces(0.0)[0].colour == (0.1, 0.2, 0.3)


def test_faces_split_by_nearest_body_group(tmp_path):
    pose = synthetic_pose()
    golfer = Golfer.load(*_files(tmp_path, pose))
    shown, rest = golfer.split(0.0, pose, frozenset({"legs"}))
    skin = next(s for s in shown if s.name == "s")
    assert skin.data.n_cells == 1
    assert next(s for s in rest if s.name == "s").data.n_cells == 1


def test_replayed_samples_are_ordered_by_row(tmp_path):
    pose = synthetic_pose()
    mesh, static = _files(tmp_path, pose)
    with np.load(mesh) as data:
        arrays = dict(data)
    for key in ("us", "V", "X", "R"):
        arrays[key] = arrays[key][[1, 0, 1]]
    np.savez(mesh, **arrays)
    golfer = Golfer.load(mesh, static)
    assert golfer.rows.tolist() == [0.0, 10.0]


def test_rejects_mismatched_samples(tmp_path):
    mesh, static = _files(tmp_path, synthetic_pose())
    with np.load(mesh) as data:
        arrays = dict(data)
    arrays["us"] = arrays["us"][:1]
    np.savez(mesh, **arrays)
    with pytest.raises(ValueError, match="captured rows"):
        Golfer.load(mesh, static)
