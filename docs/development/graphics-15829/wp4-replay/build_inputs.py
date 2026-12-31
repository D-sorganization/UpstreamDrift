"""Build the WP-4 replay evidence inputs from the committed driver v2 bundle (#15829).

Writes ``golfer.glb`` (skinned, Y-up, one node per MuJoCo body), ``recording.json``
(``replay_pose.v1``) and ``inputs.json`` (hashes and provenance) to a scratch
directory. Neither the GLB nor the recording is committed. Presentation only.

    python docs/development/graphics-15829/wp4-replay/build_inputs.py OUT_DIR
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from src.tools.native_viewer_export.backends.mujoco_worker import (  # noqa: E402
    build_scene_xml,
)
from src.tools.native_viewer_export.closed_loop_grip import (  # noqa: E402
    seat_grip_closure,
)

BUNDLE = REPO / (
    "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
EVENTS = {"address": 0, "top": 1103, "down": 1240, "impact": 1325, "finish": 1650}
STRIDE = 10
BALL_RADIUS_M = 0.02135
#: MuJoCo Z-up ``(x, y, z)`` to glTF Y-up ``(x, z, -y)``.
Y_UP = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def rotation(quat: np.ndarray) -> np.ndarray:
    """Row-major rotation matrix of a ``wxyz`` quaternion."""
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, dtype=np.float64))
    return out.reshape(3, 3)


class Glb:
    """Minimal deterministic binary glTF writer."""

    def __init__(self) -> None:
        self.blob = bytearray()
        self.doc: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "wp4-replay build_inputs.py"},
            "accessors": [],
            "bufferViews": [],
            "materials": [],
            "meshes": [],
            "nodes": [],
            "skins": [],
        }

    def accessor(self, data: np.ndarray, component: int, kind: str) -> int:
        """Append ``data`` and return its accessor index."""
        raw = data.tobytes()
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(raw)}
        self.blob += raw + b"\0" * (-len(raw) % 4)
        self.doc["bufferViews"].append(view)
        item = {
            "bufferView": len(self.doc["bufferViews"]) - 1,
            "componentType": component,
            "count": len(data),
            "type": kind,
        }
        if kind == "VEC3":
            item["min"] = data.min(axis=0).tolist()
            item["max"] = data.max(axis=0).tolist()
        self.doc["accessors"].append(item)
        return len(self.doc["accessors"]) - 1

    def mesh(
        self, vert: np.ndarray, face: np.ndarray, material: int, **skin: np.ndarray
    ) -> int:
        """Add a smooth-shaded mesh given in MuJoCo axes."""
        normal = np.zeros_like(vert)
        a, b, c = (vert[face[:, i]] for i in range(3))
        for i in range(3):
            np.add.at(normal, face[:, i], np.cross(b - a, c - a))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        attributes = {
            "POSITION": self.accessor((vert @ Y_UP.T).astype("<f4"), 5126, "VEC3"),
            "NORMAL": self.accessor((normal @ Y_UP.T).astype("<f4"), 5126, "VEC3"),
        }
        if skin:
            attributes["JOINTS_0"] = self.accessor(
                skin["joints"].astype("<u2"), 5123, "VEC4"
            )
            attributes["WEIGHTS_0"] = self.accessor(
                skin["weights"].astype("<f4"), 5126, "VEC4"
            )
        indices = self.accessor(face.astype("<u4").reshape(-1), 5125, "SCALAR")
        primitive = {
            "attributes": attributes,
            "indices": indices,
            "material": material,
        }
        self.doc["meshes"].append({"primitives": [primitive]})
        return len(self.doc["meshes"]) - 1

    def node(self, **fields: Any) -> int:
        """Append a node and return its index."""
        self.doc["nodes"].append(fields)
        return len(self.doc["nodes"]) - 1

    def save(self, path: Path) -> None:
        """Write the container."""
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        text = json.dumps(self.doc, separators=(",", ":"), sort_keys=True).encode()
        text += b" " * (-len(text) % 4)
        total = 28 + len(text) + len(self.blob)
        path.write_bytes(
            struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(text), 0x4E4F534A)
            + text
            + struct.pack("<II", len(self.blob), 0x004E4942)
            + bytes(self.blob)
        )


def add_skin(glb: Glb, model: Any, index: int, nodes: list[int]) -> int:
    """Add MuJoCo skin ``index`` as a glTF skin; return the most weights dropped."""
    vert0, nvert = model.skin_vertadr[index], model.skin_vertnum[index]
    face0, nface = model.skin_faceadr[index], model.skin_facenum[index]
    bone0, nbone = model.skin_boneadr[index], model.skin_bonenum[index]
    weight = np.zeros((nvert, nbone))
    inverse_bind = np.zeros((nbone, 4, 4))
    for k in range(nbone):
        bone = bone0 + k
        start = model.skin_bonevertadr[bone]
        rows = slice(start, start + model.skin_bonevertnum[bone])
        weight[model.skin_bonevertid[rows], k] = model.skin_bonevertweight[rows]
        turn = rotation(model.skin_bonebindquat[bone]).T
        inverse_bind[k, :3, :3] = Y_UP @ turn @ Y_UP.T
        inverse_bind[k, :3, 3] = -Y_UP @ turn @ model.skin_bonebindpos[bone]
        inverse_bind[k, 3, 3] = 1
    joints = np.argsort(-weight, axis=1, kind="stable")[:, :4]
    top = np.take_along_axis(weight, joints, axis=1)
    top /= top.sum(axis=1, keepdims=True)
    mesh = glb.mesh(
        np.asarray(model.skin_vert[vert0 : vert0 + nvert], dtype=np.float64),
        model.skin_face[face0 : face0 + nface],
        int(model.skin_matid[index]),
        joints=np.where(top > 0, joints, 0),
        weights=top,
    )
    # glTF matrices are column-major.
    matrices = inverse_bind.transpose(0, 2, 1).reshape(-1, 16).astype("<f4")
    glb.doc["skins"].append(
        {
            "joints": [nodes[model.skin_bonebodyid[bone0 + k]] for k in range(nbone)],
            "inverseBindMatrices": glb.accessor(matrices, 5126, "MAT4"),
        }
    )
    glb.node(name=f"skin_{index}", mesh=mesh, skin=len(glb.doc["skins"]) - 1)
    return int(np.max(np.count_nonzero(weight, axis=1)))


def build_glb(model: Any, path: Path) -> dict[str, Any]:
    """Export the visual meshes and skins; return facts for the manifest."""
    glb = Glb()
    for rgba in model.mat_rgba:
        pbr = {"baseColorFactor": [float(x) for x in rgba], "roughnessFactor": 0.7}
        pbr["metallicFactor"] = 0.0
        glb.doc["materials"].append({"pbrMetallicRoughness": pbr, "doubleSided": True})
    nodes = [glb.node(name=f"b{i}") for i in range(model.nbody)]
    for body in range(1, model.nbody):
        parent = glb.doc["nodes"][nodes[model.body_parentid[body]]]
        parent.setdefault("children", []).append(nodes[body])
    for geom in range(model.ngeom):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue  # contact spheres are invisible; the scene owns the floor
        mesh = model.geom_dataid[geom]
        vert0, face0 = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        vert = model.mesh_vert[vert0 : vert0 + model.mesh_vertnum[mesh]]
        vert = vert @ rotation(model.geom_quat[geom]).T + model.geom_pos[geom]
        face = model.mesh_face[face0 : face0 + model.mesh_facenum[mesh]]
        child = glb.node(
            name=f"g{geom}", mesh=glb.mesh(vert, face, int(model.geom_matid[geom]))
        )
        body_node = glb.doc["nodes"][nodes[model.geom_bodyid[geom]]]
        body_node.setdefault("children", []).append(child)
    skinned = len(glb.doc["nodes"])
    influences = [add_skin(glb, model, i, nodes) for i in range(model.nskin)]
    roots = [nodes[0], *range(skinned, len(glb.doc["nodes"]))]
    glb.doc["scenes"] = [{"nodes": roots}]
    glb.save(path)
    return {"skins": model.nskin, "max_source_influences": max(influences)}


def main(out: Path) -> None:
    """Build every input under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    raw = np.load(BUNDLE)
    order = json.loads(str(raw["manifest"]))["coordinate_order"]
    xml, _ = build_scene_xml(bytes(raw["spec"]), modern_grip=True)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    address = [model.joint(name).qposadr[0] for name in order]
    club = int(
        model.body("solid_reference:GolfSwing3D_Kinetic/Club/Clubface Vector").id
    )
    # Body 1 is the pelvis, which the replay follow camera looks for by name.
    track_of = {i: f"body.b{i}" for i in range(1, model.nbody)}
    track_of |= {1: "body.pelvis", club: "club"}
    head = model.geom("visual_vmesh_0_head").id

    def pose(k: int) -> None:
        q = seat_grip_closure(model, data, raw["reference_q"][k], order)
        data.qpos[address] = q
        mujoco.mj_forward(model, data)

    # The bundle has no ball. Rest one on the ground, ahead of the head at impact.
    centres = []
    for k in (EVENTS["impact"] - 1, EVENTS["impact"]):
        pose(k)
        centres.append(data.geom_xpos[head].copy())
    heading = centres[1] - centres[0]
    heading[2] = 0
    heading /= np.linalg.norm(heading)
    reach = float(model.geom_size[head].max()) / 2 + BALL_RADIUS_M
    ball = centres[1] + heading * reach
    ball[2] = BALL_RADIUS_M

    frames = []
    for k in sorted({*range(0, len(raw["reference_q"]), STRIDE), *EVENTS.values()}):
        pose(k)
        transforms = {
            track: {
                "position_m": data.xpos[i].tolist(),
                "quaternion_wxyz": data.xquat[i].tolist(),
            }
            for i, track in track_of.items()
        }
        transforms["ball"] = {
            "position_m": ball.tolist(),
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
        frames.append({"t_s": k / 1000, "transforms": transforms})
    recording = {
        "schema_version": "replay_pose.v1",
        "coordinate_frame": "world_z_up",
        "units": {"length": "m", "time": "s", "rotation": "quaternion_wxyz"},
        "tracks": [*track_of.values(), "ball"],
        "impact_t_s": EVENTS["impact"] / 1000,
        "frames": frames,
    }
    (out / "recording.json").write_text(json.dumps(recording), encoding="utf-8")
    facts = build_glb(model, out / "golfer.glb")

    def digest(path: Path) -> dict[str, Any]:
        blob = path.read_bytes()
        return {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}

    inputs = {
        "bundle": {"path": str(BUNDLE.relative_to(REPO)), **digest(BUNDLE)},
        "bundle_spec_sha256": hashlib.sha256(bytes(raw["spec"])).hexdigest(),
        "recording": {**digest(out / "recording.json"), "frames": len(frames)},
        "glb": {**digest(out / "golfer.glb"), **facts, "kept_influences": 4},
        "mujoco": mujoco.__version__,
        "events": EVENTS,
        "bindings": {track: f"b{i}" for i, track in track_of.items()},
        "ball": "synthetic: the bundle has no ball",
    }
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
