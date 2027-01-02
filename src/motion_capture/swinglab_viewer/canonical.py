"""Build the offline canonical SwingLab page with native MuJoCo visual assets."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from src.engines.physics_engines.mujoco.python.swinglab_manifest import export_tree
from src.shared.python.model_appearance.club_assembly import (
    assembly_from_spec,
    clubface_vector,
)
from src.shared.python.motion_matching.full_body_v2 import (
    derive_full_body_v2_spec,
    v2_trunk_ranges_deg,
)
from src.shared.python.motion_matching.full_body_v2_geometry import (
    landmark_trunk_locations,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.tools.native_viewer_export.backends.mujoco_worker import build_scene_xml


def visuals(m: Any) -> list[Any]:
    """Keep MuJoCo's local mesh frames and every skin influence."""

    def material(i: int) -> list[Any]:
        return [m.mat_rgba[i], float(m.mat_specular[i]), float(m.mat_shininess[i])]

    layers = []
    for i in range(m.nskin):
        bones = []
        for j in range(m.skin_boneadr[i], m.skin_boneadr[i] + m.skin_bonenum[i]):
            a = m.skin_bonevertadr[j]
            sl = slice(a, a + m.skin_bonevertnum[j])
            bones.append(
                [
                    m.body(m.skin_bonebodyid[j]).name,
                    m.skin_bonebindpos[j],
                    m.skin_bonebindquat[j],
                    m.skin_bonevertid[sl],
                    m.skin_bonevertweight[sl],
                ]
            )
        v, f = m.skin_vertadr[i], m.skin_faceadr[i]
        layers.append(
            [
                m.skin(i).name,
                material(m.skin_matid[i]),
                m.skin_vert[v : v + m.skin_vertnum[i]],
                m.skin_face[f : f + m.skin_facenum[i]],
                bones,
            ]
        )
    for i in range(m.ngeom):
        if m.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        j = m.geom_dataid[i]
        v, f = m.mesh_vertadr[j], m.mesh_faceadr[j]
        layers.append(
            [
                m.geom(i).name,
                material(m.geom_matid[i]),
                m.mesh_vert[v : v + m.mesh_vertnum[j]],
                m.mesh_face[f : f + m.mesh_facenum[j]],
                [[m.body(m.geom_bodyid[i]).name, m.geom_pos[i], m.geom_quat[i]]],
            ]
        )
    if not m.nskin or not m.nmesh or m.nq != 55:
        raise ValueError("Expected skinned flexible driver")
    return layers


def assets() -> str:
    """Serialize the native model for the shared offline bundle."""
    spec = reference_spec("driver")
    spec = derive_full_body_v2_spec(
        spec, landmark_trunk_locations(spec), provenance="SwingLab driver"
    )
    xml, _ = build_scene_xml(json.dumps(spec).encode(), modern_grip=True)
    model = mujoco.MjModel.from_xml_string(xml)
    raw = export_tree(spec)
    head = next(f for f in spec["frames"] if f["name"] == "Clubhead")
    club = assembly_from_spec(spec)
    if club is None:
        raise ValueError("Driver club missing")
    payload = [
        raw.decode(),
        hashlib.sha256(raw).hexdigest(),
        spec["coordinate_ranges_deg"] | v2_trunk_ranges_deg(),
        [
            {
                "body": model.body(model.site_bodyid[i]).name,
                "pos": model.site_pos[i],
                "quat": model.site_quat[i],
            }
            for i in model.eq_obj1id.tolist() + model.eq_obj2id.tolist()
        ],
        visuals(model),
        np.asarray(head["placement"])[:3, :3].T @ clubface_vector(club),
    ]
    return json.dumps(
        payload, default=np.ndarray.tolist, allow_nan=False, separators=(",", ":")
    )


def build(path: Path) -> None:
    """Use the same offline bundler as Open-SwingLab, preserving exclusive creation."""
    subprocess.run(
        ["node", str(Path(__file__).resolve().with_name("build.mjs")), path.name],
        cwd=path.parent,
        env={**os.environ, "PYTHON": sys.executable, "SWINGLAB_EXCLUSIVE": "1"},
        check=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--assets":
        sys.stdout.write(assets())
    else:
        build(Path(sys.argv[1]))
