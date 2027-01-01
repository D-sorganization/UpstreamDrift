"""Render five paired synthetic shaft snapshots in a fresh output directory.

blender --background --factory-startup --python-exit-code 1 \
    --python scripts/shaft_visual_qc.py -- /tmp/shaft-check
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.shared.python.clubfitting.shaft_visuals import GripPose, ShaftFrame


def keyframes() -> tuple[tuple[ShaftFrame, GripPose], ...]:
    """Synthetic five-pose sweep. Hold each 45-inch polyline at fixed length."""
    from src.shared.python.clubfitting.shaft_visuals import GripPose, ShaftFrame

    samples = []
    for angle, lead, bow, droop, closure, event in (
        (-38, -0.045, -0.02, 0.028, -23, None),
        (-21, -0.115, -0.03, 0.088, -17, "peak_load"),
        (-4, 0.04, -0.40, 0.058, -12, "reversal"),
        (10, 0.088, 0.09, 0.046, 14, "first_contact"),
        (35, 0.058, 0.06, -0.061, 20, None),
    ):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        tilt = math.radians(24)
        z, y = math.cos(tilt), math.sin(tilt)
        axis = (s * z, y, -c * z)
        pose = GripPose(
            tuple(-0.5715 * a for a in axis), axis, (c, 0.0, s), (s * y, -z, -c * y)
        )
        points = [(0.0, 0.0, 0.0)]
        for i in range(1, 25):
            t = i / 24
            x, d = t**2 * (lead + bow * (1 - t)), droop * t**2
            prev, x0, d0 = points[-1]
            step = math.sqrt((1.143 / 24) ** 2 - (x - x0) ** 2 - (d - d0) ** 2)
            points.append((prev + step, x, d))
        samples.append((ShaftFrame(tuple(points), closure, event), pose))
    return tuple(samples)


def render(output: Path) -> None:
    """Use Blender's CPU renderer with a separate scene and no external assets."""
    import bpy

    from src.shared.python.clubfitting.shaft_blender import install_shaft_scene
    from src.shared.python.clubfitting.shaft_visuals import shaft_geometry

    output.mkdir(parents=True, exist_ok=False)
    scene = bpy.data.scenes.new("Shaft QC")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Shaft backdrop")
    scene.world.color = (0.00335, 0.01096, 0.02416)
    for index, (frame, pose) in enumerate(keyframes()):
        geometry = shaft_geometry(frame, pose)
        for view in ("FO", "DTL"):
            install_shaft_scene(bpy, scene, geometry, view=view)
            name = f"{index:02d}-{frame.event or 'live'}-{view}.png"
            scene.render.filepath = str(output / name)
            result = bpy.ops.render.render(scene=scene.name, write_still=True)
            if "FINISHED" not in result or not (output / name).is_file():
                raise RuntimeError(f"Missing shaft view {name}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    (destination,) = sys.argv[sys.argv.index("--") + 1 :]
    render(Path(destination).resolve())
