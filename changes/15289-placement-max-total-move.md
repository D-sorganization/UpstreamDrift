---
issue: 15289
summary: "Limit cumulative marker placement displacement across all placement passes via --placement-max-total-move-m."
---

Added `--placement-max-total-move-m` (default `0.05` m, or `none` to disable) to `swing_placement.py` so multi-pass marker placement (`--placement-passes > 0`) clamps each marker's cumulative displacement from its initial calibrated placement and records `total_move_from_first_m` and `clamped_markers` in the placement receipt.
