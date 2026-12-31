"""Measure the native shirt opening and save collar views for scoring (#15295)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from docs.development.full_body_models.evidence.golfer_attire import (
    render_golfer_attire_stills as attire,
)
from src.engines.physics_engines.mujoco.python.body_skin_layer import posed_skin_layers
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.model_appearance import document_from_dict
from src.shared.python.model_appearance.body_skin_trim import shirt_openings
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)

HERE = Path(__file__).resolve().parent


def _measure(xml: str, cfg: dict[str, Any]) -> dict[str, float]:
    """Follow the same shirt loop through both native scenes in the head frame."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    upright = posed_skin_layers(model, data)
    neck = shirt_openings(*upright["body_skin_shirt"])["neck"]
    start = upright["body_skin_shirt"][0][neck]
    initial = cKDTree(upright["body_skin_skin"][0]).query(start)[0]

    for joint, value in attire._keyframes(cfg)["address"].items():
        data.qpos[model.joint(joint).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    moved = posed_skin_layers(model, data)
    head = data.body(cfg["close_up_body"])
    rotation = head.xmat.reshape(3, 3)
    rim = (moved["body_skin_shirt"][0][neck] - head.xpos) @ rotation
    skin = (moved["body_skin_skin"][0] - head.xpos) @ rotation
    front = rim[np.argmax(rim[:, 0])]
    near = (
        (np.abs(skin[:, 2] - front[2]) < cfg["rim_band_m"])
        & (np.abs(skin[:, 1]) < cfg["neck_half_m"])
        & (skin[:, 0] > front[0] - cfg["rim_lookback_m"])
    )
    if not near.any():
        raise ValueError("no neck samples near the collar front")
    return {
        "rim_vertices": len(neck),
        "neck_lead_mm": 1e3 * float(skin[near, 0].max() - front[0]),
        "upright_gap_mm": 1e3 * float(initial.max()),
        "address_gap_mm": 1e3 * float(cKDTree(skin).query(rim)[0].max()),
    }


def render(output: Path) -> dict[str, dict[str, float]]:
    """Write upright front, address front and address three-quarter to each sheet."""
    cfg = json.loads((HERE / "address_collar.json").read_text())
    address = {**cfg, "keyframes": {"address": cfg["keyframes"]["address"]}}
    doc = document_from_dict({"schema_version": "appearance-v1"})
    result = {}
    for profile in ("default", "showpiece"):
        spec = reference_spec("driver")
        if profile != "default":
            spec["subject"]["body_skin_profile"] = profile
        xml, _ = export_full_body_mjcf(json.dumps(spec).encode(), appearance=doc)
        result[profile] = _measure(xml, cfg)
        front = attire._frames(xml, cfg, cfg["front"])
        angled = attire._frames(xml, address, cfg["three_quarter"])
        sheet = Image.fromarray(np.hstack((front, angled)))
        sheet.save(output / f"{profile}_collar.png", optimize=True)
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(render(HERE), indent=2, allow_nan=False) + "\n")
