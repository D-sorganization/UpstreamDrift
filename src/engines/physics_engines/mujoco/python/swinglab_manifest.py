"""Export the current driver tree for offline SwingLab forward kinematics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    align_wrist_zero_to_forearm_cuffs,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256


def _cuff_turns(spec: dict[str, Any]) -> dict[str, list[float]]:
    """Post-joint rotations into the original skin and shaft attachment frames."""
    aligned = align_wrist_zero_to_forearm_cuffs(spec)
    turns = {}
    for old, new in zip(spec["joints"], aligned["joints"], strict=True):
        axes = old.get("primitives", [])
        if not axes or axes[0]["coordinate"] not in {"LWInputX", "RWInputX"}:
            continue
        name = axes[0]["coordinate"]
        before = np.asarray(old["child_to_follower"])[:3, :3]
        after = np.asarray(new["child_to_follower"])[:3, :3]
        q = Rotation.from_matrix(after.T @ before).as_quat()
        turns[name] = np.roll(q, 1).tolist()
    if set(turns) != {"LWInputX", "RWInputX"}:
        raise ValueError("Expected two driver wrists")
    return turns


def _placement(node: Any) -> dict[str, list[float]]:
    """Local translation in metres and MuJoCo scalar-first quaternion."""
    return {"pos": node.pos.tolist(), "quat": node.quat.tolist()}


def manifest_bytes() -> bytes:
    """Return deterministic JSON in native joint order, with world at index zero."""
    return export_tree(reference_spec("driver"))


def export_tree(spec: dict[str, Any]) -> bytes:
    """Compile the supplied driver, including its native trunk topology."""

    version = current_golfer_model().version
    if version != "full_body_skinned_flex_v2":
        raise ValueError("Review the SwingLab schema before changing golfer models")
    native = NativeMujocoFullBodyModel(json.dumps(spec).encode())
    m = native.model
    units = dict(zip(native.coordinate_order, native.coordinate_units, strict=True))
    bodies = []
    for i in range(1, m.nbody):
        body = m.body(i)
        joints = []
        start = int(m.body_jntadr[i])
        for j in range(start, start + int(m.body_jntnum[i])):
            joint = m.joint(j)
            joints.append(
                {
                    "name": joint.name,
                    "unit": units[joint.name],
                    "axis": joint.axis.tolist(),
                    "anchor": joint.pos.tolist(),
                    "reference": float(m.qpos0[m.jnt_qposadr[j]]),
                }
            )
        bodies.append(
            {
                "name": body.name,
                "parent": int(m.body_parentid[i]),
                "joints": joints,
                **_placement(body),
            }
        )
    frames = {}
    for name, site_name in native.metadata["frame_sites"].items():
        site = m.site(site_name)
        frames[name] = {"body": int(m.site_bodyid[site.id]), **_placement(site)}
    doc = {
        "schema": "swinglab-kinematics/1",
        "model": version,
        "source_sha256": canonical_sha256(spec),
        "bodies": bodies,
        "frames": frames,
    }
    if "lumbar_flexion" in units:
        doc["cuffTurns"] = _cuff_turns(spec)
        doc["fitMarkers"] = {
            name: marker
            for name, marker in spec["marker_attachments"].items()
            if marker["body"] in frames and marker["offset_m"] is not None
        }
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def main() -> None:
    """Create a new file and report the pin for the exact exported bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    data = manifest_bytes()
    with path.open("xb") as stream:
        stream.write(data)
    sys.stdout.write(hashlib.sha256(data).hexdigest() + "\n")


if __name__ == "__main__":
    main()
