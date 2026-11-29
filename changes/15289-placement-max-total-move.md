---
issue: 15289
summary: "Limit cumulative marker placement displacement across all placement passes via --placement-max-total-move-m."
---

Added `--placement-max-total-move-m` (default `0.05` m, or `none` to disable) to `swing_placement.py` so multi-pass marker placement (`--placement-passes > 0`) clamps each marker's cumulative displacement from its initial calibrated placement and records `total_move_from_first_m` and `clamped_markers` in the placement receipt.

A cut marker's receipt now restates `rms_after_m` — per marker and pooled — for the placement that ships instead of the one the clamp discarded, so the fit the receipt certifies is the fit the model has. `place_markers_over_swing` reports `fit_centre_m`, the unconstrained best placement, which is what makes the restatement exact; `rms_before_m` still measures the old placement.

Note for tuning: the default total budget (`0.05` m, fixed by #15289) equals the per-pass default `PlacementSettings.max_move_m`, so one pass can consume it all. A later pass then cannot move a marker further from its first placement, but every pass re-solves the swing, so it can still re-point the marker inside that budget: the bound holds the distance, not the placement. Runs that want more room should raise `--placement-max-total-move-m`, or set `none`.

`clamped_markers` lists only the placements the clamp actually moved. Because the two defaults are equal, a marker the per-pass cap left exactly on the budget can re-measure a float above it, and reporting that as a cut would claim a clamp that moved nothing.
