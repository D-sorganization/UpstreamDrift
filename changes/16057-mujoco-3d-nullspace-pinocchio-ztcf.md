---
issue: 16057
summary: "Wire hand_load_nullspace min_cancellation and strict Pinocchio ZTCF/ZVCF into 3D MuJoCo OverlayFeed."
---

Added `src/tools/native_viewer_export/nullspace_ztcf_3d_feed.py` to allocate strict Pinocchio ZTCF and ZVCF club wrenches across the lead and trail hands via `hand_load_nullspace.solver.solve(..., objective="min_cancellation")` and emit 3D `ArrowGlyph` and `TorqueArcGlyph` overlays on `OverlayFeed` for MuJoCo renders. Fails closed (`ImportError` / `RuntimeError`) whenever real `pinocchio` (`rnea`) is unavailable, and refuses zero-effort kinematic replays.
