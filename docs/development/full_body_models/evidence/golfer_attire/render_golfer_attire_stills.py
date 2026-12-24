#!/usr/bin/env python3
"""Before and after stills of the skinned golfer's attire at five keyframes (#17211).

Run from the repository root with ``MUJOCO_GL=egl PYTHONPATH=.``. Top row:
the garment skins re-pointed at the library's noise-textured garments (before
#17211); bottom row: as shipped. Settings:
``scripts/config/golfer_attire_stills.json``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.model_appearance import document_from_dict

ROOT = Path(__file__).resolve().parents[5]
CONFIG = ROOT / "scripts/config/golfer_attire_stills.json"
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
FIXTURES = ROOT / "tests/fixtures/model_appearance"


def _keyframes(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Joint values per keyframe: address plus a share of a swing pose's change."""
    address = json.loads((FIXTURES / "address_pose.json").read_text())
    swing = json.loads((FIXTURES / "swing_poses.json").read_text())
    poses = {}
    for key, (name, share) in cfg["keyframes"].items():
        change = swing["changes_from_address"][name]
        moved = {j: address.get(j, 0.0) + share * v for j, v in change.items()}
        poses[key] = {**address, **moved}
    return poses


def _before(xml: str, cfg: dict[str, Any]) -> str:
    """``xml`` with each garment skin on its textured library material."""
    for skin, material in cfg["before_materials"].items():
        xml, count = re.subn(
            rf'(<skin name="{skin}" material=")[^"]+"', rf'\g<1>{material}"', xml
        )
        if count != 1:
            raise ValueError(f"skin {skin!r} not found once in the export")
    return xml


def _frames(xml: str, cfg: dict[str, Any], view: list[float]) -> np.ndarray:
    """One row of keyframe stills of ``xml`` from camera ``view``."""
    model = mujoco.MjModel.from_xml_string(xml)
    width, height = cfg["frame_px"]
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    row = []
    with mujoco.Renderer(model, height, width) as renderer:
        for pose in _keyframes(cfg).values():
            mujoco.mj_resetData(model, data)
            for joint, value in pose.items():
                data.qpos[model.joint(joint).qposadr[0]] = value
            mujoco.mj_forward(model, data)
            if not row:  # every keyframe framed on the address pose
                cam.lookat[:] = data.subtree_com[1]
            cam.distance = cfg["camera_distance_m"]
            cam.azimuth, cam.elevation = view
            renderer.update_scene(data, cam)
            row.append(renderer.render())
    return np.hstack(row)


def main() -> int:
    """Draw each view's before and after sheet and write the receipt."""
    cfg = json.loads(CONFIG.read_text())
    spec = json.loads(SPEC.read_text())
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    doc = document_from_dict({"schema_version": "appearance-v1"})
    after = export_full_body_mjcf(json.dumps(spec).encode(), appearance=doc)[0]
    out = ROOT / cfg["output_dir"]
    stills = []
    for view, angles in cfg["views"].items():
        rows = [_frames(x, cfg, angles) for x in (_before(after, cfg), after)]
        name = cfg["still_name"].format(view=view)
        Image.fromarray(np.vstack(rows)).save(out / name, optimize=True)
        stills.append(name)
    receipt = {
        "issue": 17211,
        "mujoco": mujoco.__version__,
        "rows": ["before", "after"],
        "keyframes": cfg["keyframes"],
        "views": cfg["views"],
        "stills": stills,
    }
    text = json.dumps(receipt, sort_keys=True) + "\n"
    (out / cfg["receipt"]).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
