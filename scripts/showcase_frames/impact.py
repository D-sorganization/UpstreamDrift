"""Render a posed parkland impact scene in background Blender for A/B review."""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import sys


def main(output: Path) -> None:
    """Write matched PNGs from the active camera, failing on a timing regression."""
    from scripts.showcase_frames.lighting import compare_impact, select_optix

    bpy = import_module("bpy")

    scene = bpy.context.scene
    if not bpy.data.filepath or scene.camera is None:
        raise ValueError("load a posed impact blend with an active camera")
    if scene.render.engine != "CYCLES":
        raise ValueError("expected the Cycles course scene")
    sun = scene.objects["sun"].data
    if sun.type != "SUN" or not sun.use_shadow:
        raise ValueError("expected a shadow-casting course sun")
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    select_optix(preferences.devices)
    scene.cycles.device = "GPU"
    scene.cycles.denoiser = "OPTIX"
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    output.mkdir(parents=True, exist_ok=False)

    def save(label: str) -> None:
        path = output / f"{label}.png"
        scene.render.filepath = str(path)
        if "FINISHED" not in bpy.ops.render.render(write_still=True):
            raise RuntimeError(f"render cancelled for {label}")
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"no frame written for {label}")

    ratio = compare_impact(sun, save)
    receipt = {
        "blender": bpy.app.version_string,
        "samples": scene.cycles.samples,
        "frame": scene.frame_current,
        "median_time_ratio": ratio,
        "timing_pass": ratio <= 1.10,
    }
    (output / "timing.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if not receipt["timing_pass"]:
        raise RuntimeError("render time increased by more than 10%")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
