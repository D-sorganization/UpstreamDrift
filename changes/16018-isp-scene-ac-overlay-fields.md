---
issue: 16018
summary: "Complete WP-3: isp_scene.v1 AC overlay fields (wedge bounds, lateral ribbon edges, FspResult MD-MF window) with a fourth pinned fixture and export-vs-fixture validation."
---

Extended `src/shared/python/biomechanics/isp_scene_schema.py` so the versioned scene contract carries the Epic #16015 WP-3 acceptance fields: per-frame `wedge_lo_deg`/`wedge_hi_deg` and `ribbon_edge_a_xyz`/`ribbon_edge_b_xyz` on `IspSceneFrameV1`, and the Kwon `md_s`/`mf_s` window on `FspOverlayV1`. All new fields are optional (defaults `None`), so the three pre-existing fixtures, their embedded UI copies, and every earlier `isp_scene.v1` payload stay byte- and behaviour-compatible. Added the fourth pinned fixture `tests/fixtures/isp_scene/wedge_ribbon_fsp.v1.json` (full field set plus a gap frame) and nine tests that validate the wedge/ribbon/MD-MF pair invariants and prove each pinned fixture survives `SwingPlaneVisualizer.export_isp_scene_json` field-for-field.
