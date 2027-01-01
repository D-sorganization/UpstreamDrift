#!/usr/bin/env python3
"""Before and after stills of the skinned golfer's attire at swing keyframes (#17211).

Run from the repository root with ``MUJOCO_GL=egl PYTHONPATH=.`` and,
optionally, a settings file. Top row: before the slice the settings describe;
bottom row: after it. ``scripts/config/golfer_attire_stills.json`` (the
default) shows the plain garments against the library's noise-textured ones;
``scripts/config/golfer_trim_stills.json`` the collar and cuffs against none;
``scripts/config/golfer_belt_stills.json`` the belt and buckle against none.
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
    """Joint values from the fitted driver record or the synthetic pose fixtures."""
    if "driver_frames" in cfg:
        with np.load(ROOT / cfg["driver_frames"] / "dynamics_record.npz") as record:
            q = record["q"]
        return {
            label: dict(zip(cfg["coordinate_order"], q[index], strict=True))
            for label, index in cfg["keyframes"].items()
        }
    address = json.loads((FIXTURES / "address_pose.json").read_text())
    swing = json.loads((FIXTURES / "swing_poses.json").read_text())
    poses: dict[str, dict[str, float]] = {}
    for key, (name, share) in cfg["keyframes"].items():
        if name == "upright":  # mj_resetData with no address offsets
            poses[key] = {}
            continue
        change = swing["changes_from_address"][name]
        moved = {j: address.get(j, 0.0) + share * v for j, v in change.items()}
        poses[key] = {**address, **moved}
    return poses


def _without(xml: str, names: list[str]) -> str:
    """``xml`` without the skins ``names``."""
    for name in names:
        xml, count = re.subn(rf'(?s)<skin name="{name}" .*?</skin>', "", xml)
        if count != 1:
            raise ValueError(f"skin {name!r} not found once in the export")
    return xml


def _before(xml: str, cfg: dict[str, Any]) -> str:
    """``xml`` with each garment skin on its material before the slice."""
    for skin, material in cfg["before_materials"].items():
        xml, count = re.subn(
            rf'(<skin name="{skin}" material=")[^"]+"', rf'\g<1>{material}"', xml
        )
        if count != 1:
            raise ValueError(f"skin {skin!r} not found once in the export")
    return xml


def _stage_xml(xml: str, cfg: dict[str, Any]) -> str:
    """Hide later additions in both rows, even when replaying an older export.

    Only the later skins are optional. Missing comparison subjects still fail
    the strict removal in main.
    """
    later = cfg.get("later_skins", [])
    present = [name for name in later if f'<skin name="{name}" ' in xml]
    return _without(xml, present)


def _frames(xml: str, cfg: dict[str, Any], view: list[float]) -> np.ndarray:
    """One row of keyframe stills of ``xml`` from camera ``view``."""
    angles, close = view[:2], view[2:]
    model = mujoco.MjModel.from_xml_string(_stage_xml(xml, cfg))
    width, height = cfg["frame_px"]
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    row: list[np.ndarray] = []
    with mujoco.Renderer(model, height, width) as renderer:
        for pose in _keyframes(cfg).values():
            mujoco.mj_resetData(model, data)
            for joint, value in pose.items():
                data.qpos[model.joint(joint).qposadr[0]] = value
            mujoco.mj_forward(model, data)
            turn = 0.0
            if close:  # a close-up follows its body, and turns with it if asked to
                body = data.body(cfg["close_up_body"])
                cam.lookat[:] = body.xpos
                if cfg.get("close_up_turns"):  # the heading of the body's x axis
                    turn = np.degrees(np.arctan2(body.xmat[3], body.xmat[0]))
            elif not row:  # every keyframe framed on the address pose
                cam.lookat[:] = data.subtree_com[1]
            cam.distance = close[0] if close else cfg["camera_distance_m"]
            cam.azimuth, cam.elevation = angles[0] + turn, angles[1]
            renderer.update_scene(data, cam)
            row.append(renderer.render())
    return np.hstack(row)


def main() -> int:
    """Draw each view's before and after sheet and write the receipt."""
    config = Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG
    cfg = json.loads(config.read_text())
    source = SPEC
    if "driver_frames" in cfg:
        source = ROOT / cfg["driver_frames"] / "full_body_spec_hipcal_scaled.json"
    spec = json.loads(source.read_text())
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    doc = document_from_dict({"schema_version": "appearance-v1"})
    after, meta = export_full_body_mjcf(json.dumps(spec).encode(), appearance=doc)
    cfg["coordinate_order"] = meta["coordinate_order"]
    before = _without(_before(after, cfg), cfg["dropped_skins"]["before"])
    after = _without(after, cfg["dropped_skins"]["after"])
    out = ROOT / cfg["output_dir"]
    stills = []
    for view, angles in cfg["views"].items():
        rows = [_frames(x, cfg, angles) for x in (before, after)]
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
    if "driver_frames" in cfg:
        receipt["driver_frames"] = cfg["driver_frames"]
    text = json.dumps(receipt, sort_keys=True) + "\n"
    (out / cfg["receipt"]).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
