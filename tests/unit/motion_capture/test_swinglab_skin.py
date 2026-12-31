"""Decode the GLB independently and compare every vertex with MuJoCo (#17972)."""

import hashlib
import json
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.body_skin_layer import posed_skin_layers
from src.engines.physics_engines.mujoco.python.swinglab_manifest import (
    bundled_manifest_bytes,
)
from src.engines.physics_engines.mujoco.python.swinglab_skin import (
    _encode,
    _influences,
    _reference_model,
)

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def avatar() -> tuple[Any, dict[str, Any], bytes]:
    model = _reference_model()
    raw = _encode(model)
    assert raw == _encode(model)
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON" and size % 4 == 0
    doc = json.loads(raw[20 : 20 + size])
    buf = raw[28 + size :]
    assert struct.unpack_from("<I4s", raw, 20 + size) == (len(buf), b"BIN\0")
    assert doc["buffers"] == [{"byteLength": len(buf)}]
    assert (
        doc["extras"]["manifest_hash"]
        == hashlib.sha256(bundled_manifest_bytes()).hexdigest()
    )
    assert (
        doc["extensionsRequired"] == doc["extensionsUsed"] == ["KHR_mesh_quantization"]
    )
    return model, doc, buf


def test_influences() -> None:
    joints, weights = _influences(np.array([[1, 3, 3, 4, 5]]))
    np.testing.assert_array_equal(joints, [[4, 3, 1, 2]])
    np.testing.assert_allclose(weights, np.array([[5, 4, 3, 3]]) / 15)
    for row in [[0, 0], [1, -1], [np.nan, 1]]:
        with pytest.raises(ValueError):
            _influences(np.array([row]))


@pytest.mark.parametrize("asymmetric", [False, True])
def test_native_surface(
    avatar: tuple[Any, dict[str, Any], bytes], asymmetric: bool
) -> None:
    m, doc, buf = avatar
    d = mj.MjData(m)
    if asymmetric:
        for key, value in {
            "TorsoInput": 0.35,
            "LEInput": 0.41,
            "RSInputY": -0.23,
            "hip_flexion_r": 0.28,
            "shaft_bend_x_1": 0.035,
        }.items():
            d.joint(key).qpos[0] = value
    mj.mj_forward(m, d)
    layers = posed_skin_layers(m, d)
    nodes = doc["nodes"]

    def read(index: int) -> np.ndarray:
        a = doc["accessors"][index]
        v = doc["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
        return np.frombuffer(
            buf, dtype, v["byteLength"] // np.dtype(dtype).itemsize, v["byteOffset"]
        ).reshape(a["count"], -1)

    shafts = set()
    errors = []
    for idx, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        prim = mesh["primitives"][0]
        attr = prim["attributes"]
        pos = read(attr["POSITION"])
        if "skin" not in node:
            assert "WEIGHTS_0" not in attr and "JOINTS_0" not in attr
            if "_shaft" in mesh["name"]:
                shafts.add(mesh["name"])
                g = m.geom(mesh["name"]).id
                parent = next(n for n in nodes if idx in n.get("children", []))
                body = m.body(parent["name"]).id
                assert body == m.geom_bodyid[g]
                mesh_id = m.geom_dataid[g]
                first = m.mesh_vertadr[mesh_id]
                local = m.mesh_vert[first : first + m.mesh_vertnum[mesh_id]]
                expected = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                actual_shaft = pos @ d.xmat[body].reshape(3, 3).T + d.xpos[body]
                np.testing.assert_allclose(actual_shaft, expected, atol=1e-6, rtol=0)
            continue
        actual, faces = layers.pop(mesh["name"])
        np.testing.assert_array_equal(read(prim["indices"]).reshape(-1, 3), faces)
        skin = doc["skins"][node["skin"]]
        ids = [m.body(nodes[j]["name"]).id for j in skin["joints"]]
        world = np.tile(np.eye(4), (len(ids), 1, 1))
        world[:, :3, :3] = d.xmat[ids].reshape(-1, 3, 3)
        world[:, :3, 3] = d.xpos[ids]
        palette = world @ read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(
            0, 2, 1
        )
        joints, weights = read(attr["JOINTS_0"]), read(attr["WEIGHTS_0"])
        assert joints.shape == weights.shape == (len(actual), 4)
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-7)
        posed = np.einsum(
            "nk,nkij,nj->ni", weights, palette[joints], np.c_[pos, np.ones(len(pos))]
        )
        error_mm = np.linalg.norm(posed[:, :3] - actual, axis=1) * 1000
        errors.extend(error_mm)
        assert error_mm.max() < (1.0 if asymmetric else 0.001), (
            mesh["name"],
            error_mm.max(),
        )
    assert np.sqrt(np.mean(np.square(errors))) < 0.1
    assert not layers and len(shafts) == 5


def test_offline_avatar(
    avatar: tuple[Any, dict[str, Any], bytes], tmp_path: Path
) -> None:
    """Check the deployed manifest pin and render transforms on the real asset."""
    path = tmp_path / "driver.glb"
    model, _, _ = avatar
    path.write_bytes(_encode(model))
    runner = Path(__file__).with_name("swinglab_avatar.mjs")
    subprocess.run(["node", str(runner), str(path)], check=True, timeout=20)
