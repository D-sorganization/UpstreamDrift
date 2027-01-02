"""Tracked Cycles consumer for a baked golfer scene (#18391).

The scene asset is ``scene_<key>.blend`` in SHOWCASE_WORK. It holds the original
course, materials, baked motion and cameras. No renderer or geometry fallback
is supplied here. ``showcase_parts`` and ``showcase_cameras`` are scene custom
properties containing JSON maps of roles to object names (see rendering guide).
"""

from __future__ import annotations

from importlib import import_module
import json
import os
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.showcase_frames.golfer_hair import build
from scripts.showcase_frames.job import MODES, PANES, RenderJob

PARTS = ("head", "hair", "eye_l", "eye_r", "brow_l", "brow_r", "mouth")


def _objects(
    scene: Any, property_name: str, roles: tuple[str, ...], kind: str
) -> dict[str, Any]:
    """Resolve every required role before mutating the loaded scene."""
    try:
        names = json.loads(scene[property_name])
        if not isinstance(names, dict) or set(names) != set(roles):
            raise ValueError("role map differs from the required roles")
        if any(not isinstance(name, str) for name in names.values()):
            raise ValueError("object names must be strings")
        if len(set(names.values())) != len(roles):
            raise ValueError("each role requires a distinct object")
        objects = {role: scene.objects[names[role]] for role in roles}
        if any(obj.type != kind for obj in objects.values()):
            raise ValueError(f"all objects must be {kind}")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {property_name}: {error}") from error
    return objects


def _plan(scene: Any, timeline: dict, mode: str) -> list[tuple[int, int]]:
    """Return sample/native-frame pairs; reject missing or out-of-range motion."""
    try:
        frames = timeline["frames"]
        selected = timeline["keys"] if mode == "keys" else range(len(frames))
        if not frames or not selected:
            raise ValueError("empty frame selection")
        plan = []
        for sample in selected:
            if type(sample) is not int or not 0 <= sample < len(frames):
                raise ValueError("invalid sample index")
            frame = frames[sample]["frame"]
            if (
                type(frame) is not int
                or not scene.frame_start <= frame <= scene.frame_end
            ):
                raise ValueError("native frame is outside the baked scene")
            plan.append((sample, frame))
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(f"invalid baked timeline: {error}") from error
    return plan


def render_loaded(
    scene: Any, timeline: dict, output: Path, mode: str, samples: int
) -> None:
    """Add head-parented strands once, then render every requested native frame.

    Preconditions: a Cycles scene, complete role maps and baked frame numbers.
    Role maps and selected frames are checked before appearance mutation. Every
    frame is re-rendered so old flat-cap images cannot be mistaken for new output.
    These diagnostic frames do not qualify the post-appearance mesh gates.
    """
    if mode not in MODES or type(samples) is not int or samples <= 0:
        raise ValueError("expected keys/full and a positive integer sample count")
    if scene.render.engine != "CYCLES":
        raise ValueError("expected the original Cycles scene")
    parts = _objects(scene, "showcase_parts", PARTS, "MESH")
    cameras = _objects(scene, "showcase_cameras", PANES, "CAMERA")
    plan = _plan(scene, timeline, mode)
    # Match the builder's rigid-head contract at the first requested pose.
    scene.frame_set(plan[0][1])
    build(parts, scene.collection)
    bpy = import_module("bpy")
    scene.cycles.samples = samples
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = False
    for sample, frame in plan:
        scene.frame_set(frame)
        for pane, camera in cameras.items():
            scene.camera = camera
            target = output / pane / f"{sample:05d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part.png")
            partial.unlink(missing_ok=True)
            scene.render.filepath = str(partial)
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError("Blender render cancelled")
            if not partial.is_file() or not partial.stat().st_size:
                raise RuntimeError("Blender did not write a frame")
            partial.replace(target)


def main() -> None:
    """Load a supplied baked scene without embedded scripts and render it."""
    key, mode, samples = sys.argv[sys.argv.index("--") + 1 :]
    work = Path(os.environ["SHOWCASE_WORK"])
    job = RenderJob(Path(sys.executable), Path(__file__), work, key, mode, int(samples))
    if missing := job.missing_inputs():
        raise FileNotFoundError(f"missing baked-scene inputs: {missing}")
    job.expected_frames()
    bpy = import_module("bpy")
    bpy.ops.wm.open_mainfile(
        filepath=str(work / f"scene_{key}.blend"), use_scripts=False
    )
    timeline = json.loads(job.timeline.read_text(encoding="utf-8"))
    render_loaded(bpy.context.scene, timeline, job.frame_folder, mode, int(samples))


if __name__ == "__main__":
    main()
