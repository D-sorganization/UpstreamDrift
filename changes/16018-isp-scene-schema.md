---
issue: 16018
summary: "Add versioned isp_scene.v1 schema, SwingPlaneVisualizer JSON export hook, and three pinned ISP scene fixtures."
---

Implemented `src/shared/python/biomechanics/isp_scene_schema.py` (`IspSceneV1`, `IspSceneFrameV1`, `MacKenzieForceV1`, `FspOverlayV1`) with strict `world_z_up` basis/monotonicity/finiteness validation, added `SwingPlaneVisualizer.export_isp_scene_json`, and added three pinned fixtures under `tests/fixtures/isp_scene/` (`nominal_sweep`, `invalid_gaps`, `fixed_shaft_hub_twist`) for Epic #16015.
