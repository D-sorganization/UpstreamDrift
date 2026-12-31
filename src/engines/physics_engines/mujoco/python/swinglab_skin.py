"""Export the public MuJoCo skinned_cc0 driver as a self-contained SwingLab GLB."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.engines.physics_engines.mujoco.python.swinglab_manifest import (
    bundled_manifest_bytes,
)
from src.shared.python.model_appearance.defaults import default_appearance
from src.shared.python.model_appearance.meshcat_appearance_adapter import (
    srgb_to_linear_rgb,
)
from src.shared.python.model_appearance.skinned_body import (
    _pack_accessors,
    gltf_up_rotation,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.rendering.geometry import area_weighted_vertex_normals


def _reference_model() -> Any:
    import mujoco

    spec = reference_spec("driver")
    if spec["subject"]["body_visual_backend"] != "skinned_cc0":
        raise ValueError("SwingLab requires skinned_cc0")
    xml, _ = export_full_body_mjcf(
        json.dumps(spec).encode(), appearance=default_appearance()
    )
    return mujoco.MjModel.from_xml_string(xml)


def _influences(dense: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the strongest four bones, preserving native order on ties."""
    if not np.isfinite(dense).all() or (dense < 0).any() or not dense.any(axis=1).all():
        raise ValueError(
            "Every vertex needs finite, nonnegative weights with positive sum"
        )
    ids = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(dense, ids, axis=1)
    pad = ((0, 0), (0, 4 - ids.shape[1]))
    normalized = weights / weights.sum(axis=1, keepdims=True)
    return np.pad(np.where(weights > 0, ids, 0), pad), np.pad(normalized, pad)


def _rows(start: Any, count: Any, i: int) -> slice:
    return slice(start[i], start[i] + count[i])


def _rotation(quat: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.roll(quat, -1, axis=-1)).as_matrix()


class _Scene:
    """Body node indices match the native model. Only the parent rotates to Y-up."""

    def __init__(self, m: Any, data: Any) -> None:
        manifest = bundled_manifest_bytes()
        expected = [body["name"] for body in json.loads(manifest)["bodies"]]
        if not m.nskin or expected != [m.body(i).name for i in range(1, m.nbody)]:
            raise ValueError("Missing skin or incompatible SwingLab tree")
        self.model = m
        self.world = np.tile(np.eye(4), (m.nbody, 1, 1))
        self.world[:, :3, :3] = data.xmat.reshape(-1, 3, 3)
        self.world[:, :3, 3] = data.xpos
        self.arrays: list[tuple[np.ndarray, int, str, int | None]] = []
        self.normals: list[int] = []
        self.roots = [0]
        self.nodes: list[dict[str, Any]] = [
            {
                "matrix": gltf_up_rotation((0, 0, 1)).T.ravel().tolist(),
                "children": list(range(1, m.nbody)),
            }
        ]
        for i, name in enumerate(expected, 1):
            self.nodes.append(
                {
                    "name": name,
                    "translation": data.xpos[i].tolist(),
                    "rotation": np.roll(data.xquat[i], -1).tolist(),
                }
            )
        self.doc: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "SwingLab skinned_cc0"},
            "extras": {"manifest_hash": hashlib.sha256(manifest).hexdigest()},
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "nodes": self.nodes,
            "skins": [],
            "meshes": [],
            "materials": [],
            "scene": 0,
            "scenes": [{"nodes": self.roots}],
        }

    def _mesh(
        self, name: str, xyz: np.ndarray, faces: np.ndarray, mat: int
    ) -> dict[str, int]:
        i = len(self.arrays)
        normals = area_weighted_vertex_normals(
            xyz, faces, degenerate_fallback=(0, 0, 1)
        )
        # KHR_mesh_quantization requires four-byte aligned vertex strides.
        packed = np.pad(np.rint(normals * 127).astype("i1"), ((0, 0), (0, 1)))
        self.normals.append(i + 1)
        self.arrays.extend(
            [
                (xyz.astype("<f4"), 5126, "VEC3", 34962),
                (packed, 5120, "VEC3", 34962),
                (faces.astype("<u4"), 5125, "SCALAR", 34963),
            ]
        )
        attrs = {"POSITION": i, "NORMAL": i + 1}
        color = self.model.mat_rgba[mat]
        pbr = {
            "baseColorFactor": [*srgb_to_linear_rgb(color[:3]), float(color[3])],
            "metallicFactor": 0.0,
        }
        primitive = {
            "attributes": attrs,
            "indices": i + 2,
            "material": len(self.doc["materials"]),
        }
        self.doc["materials"].append({"pbrMetallicRoughness": pbr, "doubleSided": True})
        self.nodes.append({"mesh": len(self.doc["meshes"])})
        self.doc["meshes"].append({"name": name, "primitives": [primitive]})
        return attrs

    def skin(self, i: int) -> None:
        m = self.model
        vertices = m.skin_vert[_rows(m.skin_vertadr, m.skin_vertnum, i)]
        faces = m.skin_face[_rows(m.skin_faceadr, m.skin_facenum, i)]
        bones = _rows(m.skin_boneadr, m.skin_bonenum, i)
        dense = np.zeros((len(vertices), m.skin_bonenum[i]))
        for column, bone in enumerate(range(bones.start, bones.stop)):
            r = _rows(m.skin_bonevertadr, m.skin_bonevertnum, bone)
            dense[m.skin_bonevertid[r], column] = m.skin_bonevertweight[r]
        ids, weights = _influences(dense)
        bind = np.tile(np.eye(4), (dense.shape[1], 1, 1))
        bind[:, :3, :3] = _rotation(m.skin_bonebindquat[bones])
        bind[:, :3, 3] = m.skin_bonebindpos[bones]
        inverse = np.linalg.inv(bind)
        # Preserve q0 exactly for vertices losing influences. Solve the reduced
        # affine blend for a bind point giving the original full-blend position.
        cut = np.count_nonzero(dense, axis=1) > 4
        if cut.any():
            transforms = self.world[m.skin_bonebodyid[bones]] @ inverse
            full = np.einsum("nk,kij->nij", dense[cut], transforms)
            reduced = np.einsum("nk,nkij->nij", weights[cut], transforms[ids[cut]])
            points = np.column_stack((vertices[cut], np.ones(cut.sum())))
            target = full @ points[:, :, None]
            vertices = vertices.copy()
            vertices[cut] = np.linalg.solve(reduced, target)[:, :3, 0]
        attrs = self._mesh(m.skin(i).name, vertices, faces, m.skin_matid[i])
        index = len(self.arrays)
        attrs.update(JOINTS_0=index, WEIGHTS_0=index + 1)
        self.arrays.extend(
            [
                (ids.astype("<u2"), 5123, "VEC4", 34962),
                (weights.astype("<f4"), 5126, "VEC4", 34962),
                (inverse.transpose(0, 2, 1).astype("<f4"), 5126, "MAT4", None),
            ]
        )
        self.nodes[-1]["skin"] = len(self.doc["skins"])
        self.roots.append(len(self.nodes) - 1)
        self.doc["skins"].append(
            {
                "joints": m.skin_bonebodyid[bones].tolist(),
                "inverseBindMatrices": index + 2,
                "skeleton": 0,
            }
        )

    def rigid(self, g: int) -> None:
        m = self.model
        mesh = m.geom_dataid[g]
        local = m.mesh_vert[_rows(m.mesh_vertadr, m.mesh_vertnum, mesh)]
        xyz = local @ _rotation(m.geom_quat[g]).T + m.geom_pos[g]
        faces = m.mesh_face[_rows(m.mesh_faceadr, m.mesh_facenum, mesh)]
        self._mesh(m.geom(g).name, xyz, faces, m.geom_matid[g])
        self.nodes[m.geom_bodyid[g]].setdefault("children", []).append(
            len(self.nodes) - 1
        )

    def binary(self) -> bytes:
        data, views, accessors = _pack_accessors(self.arrays)
        for i in self.normals:
            xyz = self.arrays[i - 1][0]
            accessors[i - 1].update(
                min=xyz.min(axis=0).tolist(), max=xyz.max(axis=0).tolist()
            )
            accessors[i].update(count=len(xyz), normalized=True)
            views[i]["byteStride"] = 4
        self.doc.update(
            buffers=[{"byteLength": len(data)}], bufferViews=views, accessors=accessors
        )
        header = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        return (
            struct.pack(
                "<4sIII4s",
                b"glTF",
                2,
                28 + len(header) + len(data),
                len(header),
                b"JSON",
            )
            + header
            + struct.pack("<I4s", len(data), b"BIN\0")
            + data
        )


def _encode(model: Any) -> bytes:
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = _Scene(model, data)
    for i in range(model.nskin):
        scene.skin(i)
    for g in range(model.ngeom):
        if (
            model.geom_group[g] == 1
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        ):
            scene.rigid(g)
    return scene.binary()


def main() -> None:
    """Write one new GLB, leaving any existing file untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    raw = _encode(_reference_model())
    with path.open("xb") as stream:
        stream.write(raw)


if __name__ == "__main__":
    main()
