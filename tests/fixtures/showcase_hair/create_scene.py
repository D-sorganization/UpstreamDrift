"""Create a wholly synthetic baked head asset for the tracked consumer probe.

Run synchronously in background-mode Blender with ``-- OUTPUT_DIRECTORY``.
No capture, external asset, real-person likeness or physiological result is used.
"""

import json
from pathlib import Path
import sys


def main(output: Path) -> None:
    """Write a tiny two-pose scene and timeline outside the checkout."""
    import bpy
    from mathutils import Vector

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    scene.frame_start, scene.frame_end = 1, 2
    scene.world.color = (0.25, 0.25, 0.25)
    parts = {}
    specs = {
        "head": ((0, 0, 0), (0.08, 0.07, 0.10)),
        "hair": ((0, 0, 0.065), (0.081, 0.071, 0.06)),
        "eye_l": ((0.075, 0.03, 0.02), (0.008, 0.008, 0.008)),
        "eye_r": ((0.075, -0.03, 0.02), (0.008, 0.008, 0.008)),
        "brow_l": ((0.078, 0.03, 0.04), (0.004, 0.015, 0.003)),
        "brow_r": ((0.078, -0.03, 0.04), (0.004, 0.015, 0.003)),
        "mouth": ((0.077, 0, -0.035), (0.004, 0.02, 0.004)),
    }
    for role, (location, scale) in specs.items():
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8)
        obj = bpy.context.object
        obj.name = role
        for vertex in obj.data.vertices:
            vertex.co = Vector(location) + Vector(
                tuple(vertex.co[i] * scale[i] for i in range(3))
            )
        material = bpy.data.materials.new(role)
        material.use_nodes = True
        obj.data.materials.append(material)
        parts[role] = obj
    head = parts["head"]
    for role, obj in parts.items():
        if role != "head":
            obj.parent = head
    head.keyframe_insert(data_path="location", frame=1)
    head.keyframe_insert(data_path="rotation_euler", frame=1)
    head.rotation_euler.z = 0.3
    head.location.z = 0.05
    head.keyframe_insert(data_path="location", frame=2)
    head.keyframe_insert(data_path="rotation_euler", frame=2)
    scene.frame_set(1)
    for pane, position in (("fo", (0.6, 0.2, 0.2)), ("dtl", (0.2, 0.6, 0.2))):
        bpy.ops.object.camera_add(location=position)
        camera = bpy.context.object
        camera.name = pane
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    scene["showcase_parts"] = json.dumps(
        {role: obj.name for role, obj in parts.items()}
    )
    scene["showcase_cameras"] = json.dumps({pane: pane for pane in ("fo", "dtl")})
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene_synthetic.blend"))
    (output / "tl_synthetic.json").write_text(
        json.dumps({"frames": [{"frame": 1}, {"frame": 2}], "keys": [0, 1]}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
