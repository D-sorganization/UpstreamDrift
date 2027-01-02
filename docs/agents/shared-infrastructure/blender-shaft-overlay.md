## Blender Shaft Overlay

[Blender Shaft Overlay](../../../src/shared/python/clubfitting/shaft_blender.py) — Use `install_shaft_scene(bpy, scene, shaft_geometry(frame, pose), view=view)` for each exposure in `FO` and `DTL`. Amber shows lag or droop, teal shows lead or kick. The emissive rod follows the live grip. Inspect five synthetic pairs by running `blender --background --factory-startup --python-exit-code 1 --python scripts/shaft_visual_qc.py -- /tmp/shaft-check` with a new directory.
