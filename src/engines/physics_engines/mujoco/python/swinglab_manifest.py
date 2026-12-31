"""Export the current driver tree for offline SwingLab forward kinematics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256


def _placement(node: Any) -> dict[str, list[float]]:
    """Local translation in metres and MuJoCo scalar-first quaternion."""
    return {"pos": node.pos.tolist(), "quat": node.quat.tolist()}


def manifest_bytes() -> bytes:
    """Return deterministic JSON in native joint order, with world at index zero."""
    spec = reference_spec("driver")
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


_BUNDLED = Path(__file__).parents[4] / "motion_capture/swinglab_viewer/driver.json"


def _matches(left: Any, right: Any) -> bool:
    """Compare manifest documents, allowing floating-point round-off only."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _matches(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_matches, left, right))
    if isinstance(left, float) or isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    return bool(left == right)


def bundled_manifest_bytes() -> bytes:
    """Return the manifest bytes the viewer embeds and pins.

    Postcondition: they match this host's compiled model to round-off, so the
    pin does not depend on the CPU that last regenerated the file.
    """
    raw = _BUNDLED.read_bytes().strip()
    if not _matches(json.loads(raw), json.loads(manifest_bytes())):
        raise ValueError("Bundled SwingLab manifest is stale; regenerate driver.json")
    return raw
