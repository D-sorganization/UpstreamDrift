---
issue: 16066
summary: "Add strict exporter wiring verification (strict_wiring=True) and per-frame mjData/projection telemetry sidecar (Stage B3 PR 2)."
---

Implements `StrictWiringConfig`, `verify_strict_wiring`, `FrameTelemetryRecord`, and `write_telemetry_sidecar` in `src/tools/qc_gates/strict_wiring.py` (Epic `#16066`, Expert Panel `th_b1aeffd5e912`). Enforces `skinned_human` / `skinned_hand_wrists`, `min_cancellation` nullspace objective, `isp_scene` / `isp_3d_overlay`, and `require_pinocchio_rnea()`, and exports per-frame grip closure residuals (`pos_error_m`, `ori_error_rad`), `isp_valid`, and strict wiring flags.
