#!/usr/bin/env python3
"""Close-up visual QC of the folded polo collar and placket at five keyframes (#17985).

Draws the posed MuJoCo skin surfaces with matplotlib (Agg), so it runs headless
on any host: the collar over the shirt, its tipping, the placket and the buttons,
from the front, three quarters and the side. One sheet per view, keyframes left
to right, with a receipt of the views and keyframes drawn.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from src.engines.physics_engines.mujoco.python import body_skin_layer as layer  # noqa: E402
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (  # noqa: E402
    export_full_body_mjcf,
)
from src.shared.python.model_appearance import document_from_dict  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
FIXTURES = ROOT / "tests/fixtures/model_appearance"
OUT = Path(__file__).with_name("collar_closeups")
RECEIPT = "collar_closeups.json"
KEYFRAMES = {
    "address": ("address", 1.0),
    "mid_backswing": ("top", 0.5),
    "top": ("top", 1.0),
    "impact": ("impact", 1.0),
    "finish": ("finish", 1.0),
}
VIEWS = {"front": (0.0, 8.0), "three_quarter": (35.0, 12.0), "side": (90.0, 6.0)}
# Skin drawn, its colour and how much of it: the collar is the piece under review.
SKINS = {
    "body_skin_skin": ("#c9a07f", 0.35),
    "body_skin_shirt": ("#1a2a55", 0.55),
    "body_skin_collar": ("#0d1730", 1.0),
    "body_skin_collar_tip": ("#ededeb", 1.0),
    "body_skin_placket": ("#243a70", 1.0),
    "body_skin_buttons": ("#e5e3dc", 1.0),
}
NEAR_M = 0.11  # how far from the collar's centre a face is drawn


def _posed(model: Any, pose: dict[str, float]) -> dict[str, tuple[Any, Any]]:
    data = mujoco.MjData(model)
    for joint, value in pose.items():
        data.qpos[model.joint(joint).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    return layer.posed_skin_layers(model, data)


def _poses() -> dict[str, dict[str, float]]:
    address = json.loads((FIXTURES / "address_pose.json").read_text())
    swing = json.loads((FIXTURES / "swing_poses.json").read_text())
    poses = {}
    for key, (name, share) in KEYFRAMES.items():
        change = swing["changes_from_address"][name]
        moved = {j: address.get(j, 0.0) + share * v for j, v in change.items()}
        poses[key] = {**address, **moved}
    return poses


def _panel(
    ax: Any, drawn: dict[str, tuple[Any, Any]], view: tuple[float, float]
) -> None:
    collar = drawn["body_skin_collar"][0]
    centre = collar.mean(axis=0)
    for name, (colour, alpha) in SKINS.items():
        points, faces = drawn[name]
        near = np.linalg.norm(points[faces].mean(axis=1) - centre, axis=1) < NEAR_M
        if not np.any(near):
            continue
        ax.add_collection3d(
            Poly3DCollection(
                points[faces[near]],
                facecolor=colour,
                edgecolor="none",
                alpha=alpha,
            )
        )
    reach = 0.09
    ax.set_xlim(centre[0] - reach, centre[0] + reach)
    ax.set_ylim(centre[1] - reach, centre[1] + reach)
    ax.set_zlim(centre[2] - reach, centre[2] + reach)
    ax.view_init(view[1], view[0])
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def main() -> int:
    """Draw each view's sheet and write the receipt."""
    spec = json.loads(SPEC.read_text())
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    doc = document_from_dict({"schema_version": "appearance-v1"})
    xml = export_full_body_mjcf(json.dumps(spec).encode(), appearance=doc)[0]
    model = mujoco.MjModel.from_xml_string(xml)
    poses = _poses()
    OUT.mkdir(exist_ok=True)
    stills = []
    for view, angles in VIEWS.items():
        figure, axes = plt.subplots(
            1,
            len(poses),
            figsize=(3.0 * len(poses), 3.0),
            dpi=150,
            subplot_kw={"projection": "3d"},
        )
        for ax, (key, pose) in zip(axes, poses.items(), strict=True):
            _panel(ax, _posed(model, pose), angles)
            ax.set_title(key, fontsize=9)
        figure.subplots_adjust(0, 0, 1, 0.94, 0, 0)
        name = f"collar_{view}.png"
        figure.savefig(OUT / name)
        plt.close(figure)
        stills.append(name)
    receipt = {
        "issue": 17985,
        "mujoco": mujoco.__version__,
        "keyframes": list(poses),
        "views": VIEWS,
        "skins": list(SKINS),
        "stills": stills,
    }
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (OUT / RECEIPT).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
