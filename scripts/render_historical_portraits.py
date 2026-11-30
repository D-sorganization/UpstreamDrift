"""Render baseline and candidate historical profiles using one physical model each."""

import argparse
import json
import tempfile
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from scripts.export_player_models import _bounds, _load_scene
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.model_appearance.player_models import (
    build_player_spec,
    player_profile,
)
from src.shared.python.model_appearance.schema import (
    document_from_dict,
    document_to_dict,
)

NAMES = (
    "mac_ogrady",
    "tom_watson",
    "greg_norman_1986",
    "george_knudson",
    "moe_norman",
    "john_schlee",
    "johnny_miller",
    "lee_trevino",
)


def main():
    """Create native desktop heads and desktop/phone body comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--players", nargs="+", choices=NAMES, default=NAMES)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())["players"]
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for name in args.players:
            spec = build_player_spec(name)
            raw = json.dumps(spec).encode()
            for version, profile in (
                ("before", baseline[name]),
                ("after", player_profile(name)),
            ):
                doc = document_from_dict(profile["appearance"])
                xml, _ = export_full_body_mjcf(raw, appearance=doc)
                path = folder / "model.xml"
                path.write_text(xml)
                (folder / "model.appearance.json").write_text(
                    json.dumps(document_to_dict(doc))
                )
                model, state, groups, _, _, _, _, azimuth = _load_scene(
                    path, spec, None
                )
                person, props, helpers, head = groups
                model.geom_rgba[np.asarray([*props, *helpers], dtype=int), 3] = 0
                body_low, body_high = _bounds(model, state, mujoco, np.asarray(person))
                head_low, head_high = _bounds(model, state, mujoco, np.asarray(head))
                model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 960
                output = args.out / name
                output.mkdir(parents=True, exist_ok=True)
                for width, height in ((1280, 960), (390, 844)):
                    renderer = mujoco.Renderer(model, height, width)
                    try:
                        views = (
                            ("body", "body_side", "head", "head_front", "head_side")
                            if width == 1280
                            else ("body",)
                        )
                        for view in views:
                            low, high = (
                                (head_low, head_high)
                                if view.startswith("head")
                                else (body_low, body_high)
                            )
                            camera = mujoco.MjvCamera()
                            camera.lookat[:] = (low + high) / 2
                            camera.distance = max(
                                (high - low).max()
                                * (2.5 if view.startswith("head") else 1.55),
                                0.35 if view.startswith("head") else 3.0,
                            )
                            camera.azimuth, camera.elevation = (
                                azimuth
                                + {"head": 45, "head_side": 90, "body_side": 90}.get(
                                    view, 0
                                ),
                                -5,
                            )
                            renderer.update_scene(state, camera=camera)
                            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(
                                not view.startswith("head")
                            )
                            iio.imwrite(
                                output / f"{version}_{view}_{width}.png",
                                renderer.render().copy(),
                            )
                    finally:
                        renderer.close()
            print(name, flush=True)


if __name__ == "__main__":
    main()
