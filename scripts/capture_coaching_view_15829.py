"""Capture the WP-2 coaching-view stills and their provenance manifest (#15829).

Run from the tree under test; the same file captures a base tree by pointing
``PYTHONPATH`` at it::

    MUJOCO_GL=egl PYTHONPATH=. python3 scripts/capture_coaching_view_15829.py OUT
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from src.engines.physics_engines.mujoco.python import body_skin_layer as layer
from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.model_appearance import document_from_dict

LOGGER = logging.getLogger(__name__)
BUNDLE = "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
FRAMES = (0, 1103, 1240, 1325, 1650)
SIZES = ((1280, 720, 3.2), (390, 844, 4.6))  # width, height, camera distance
AZIMUTH, ELEVATION = 135.0, -12.0
SOURCES = (
    "src/engines/physics_engines/mujoco/python/body_skin_layer.py",
    "src/engines/physics_engines/mujoco/python/body_skin_pieces.py",
    "src/engines/physics_engines/mujoco/python/scene_lighting.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit(root: Path) -> str:
    """Return the commit of ``root``; raise if its rendered sources are edited."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to record the source commit")
    run = [git, "-C", str(root)]
    dirty = subprocess.check_output(
        [*run, "status", "--porcelain", "--", *SOURCES], text=True
    )
    if dirty:
        raise ValueError(f"commit the rendered sources before capturing:\n{dirty}")
    return subprocess.check_output([*run, "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    """Render every frame at every size and write ``manifest.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    root = Path(layer.__file__).resolve().parents[5]
    source_commit = _source_commit(root)

    bundle = np.load(root / BUNDLE, allow_pickle=False)
    spec = json.loads(bundle["spec"].tobytes())
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    names = json.loads(str(bundle["manifest"].item()))["coordinate_order"]
    q = bundle["reference_q"]
    appearance = document_from_dict({"schema_version": "appearance-v1"})
    xml = export_full_body_mjcf(json.dumps(spec).encode(), appearance=appearance)[0]
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.global_.offwidth = max(size[0] for size in SIZES)
    model.vis.global_.offheight = max(size[1] for size in SIZES)
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in names]
    polish = getattr(layer, "polish_skin_normals", None)  # absent on base

    data.qpos[addresses] = q[0]
    mujoco.mj_forward(model, data)
    lookat = data.subtree_com[1].copy()

    images: dict[str, str] = {}
    cameras = []
    for width, height, distance in SIZES:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance = distance
        camera.azimuth, camera.elevation = AZIMUTH, ELEVATION
        cameras.append(
            {
                "size_px": [width, height],
                "lookat_m": lookat.round(6).tolist(),
                "distance_m": distance,
                "azimuth_deg": AZIMUTH,
                "elevation_deg": ELEVATION,
                "fovy_deg": float(model.vis.global_.fovy),
            }
        )
        with mujoco.Renderer(model, height, width) as renderer:
            for index, frame in enumerate(FRAMES):
                data.qpos[addresses] = q[frame]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                if polish is not None:
                    polish(model, renderer.scene)
                path = out / f"{width}-{index}.png"
                Image.fromarray(renderer.render()).save(path)
                images[path.name] = _sha256(path)

    manifest = {
        "command": "MUJOCO_GL=egl PYTHONPATH=. python3 "
        "scripts/capture_coaching_view_15829.py <out>",
        "renderer": f"mujoco.Renderer {mujoco.__version__}",
        "backend": os.environ.get("MUJOCO_GL", "default"),
        "exposure": "none: fixed-function GL; lights are in scene_lighting.json",
        "source_commit": source_commit,
        "source_sha256": {
            name: _sha256(root / name) for name in SOURCES if (root / name).exists()
        },
        "bundle_sha256": _sha256(root / BUNDLE),
        "capture_script_sha256": _sha256(Path(__file__)),
        "frames": list(FRAMES),
        "cameras": cameras,
        "image_sha256": images,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    LOGGER.info("wrote %d images to %s", len(images), out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
