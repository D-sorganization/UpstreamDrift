---
issue: 16066
summary: "Add Stage B3 PR 3 physics conservation and sign-check QC gates; the early-downswing window and the face-ball interpenetration bound are mandatory, and trend verdicts use distributed statistics"
dl_state: "in_review"
next_step: "Independent exact-head re-review by a provider other than Qwen or Gemini at the repaired head, then squash auto-merge"
branch: "ag/16066-pr3-physics-conservation-gate"
paths: "src/tools/qc_gates/physics_conservation_gate.py, tests/unit/tools/qc_gates/test_physics_conservation_gate_16066.py, changes/16066-pr3-physics-conservation-gate.md"
---

Adds `src/tools/qc_gates/physics_conservation_gate.py` with three fail-closed gates
for epic #16066 Stage B3: force-plate lead/trail loading with early-downswing CoP
migration, clubface-ball contact geometry, and post-impact ballistics with
impulse-momentum conservation.

The review at `8e54d2ce89` found two fail-open behaviours, both repaired here:

- `check_lead_cop_and_grf_shift` defaulted `window_start_s`/`window_end_s` to `None`,
  so the documented early-downswing claim was satisfied by the whole swing whenever a
  caller forgot to name an interval, and both trend metrics were two-point endpoint
  differences that a single outlier sample could manufacture. The window is now
  mandatory (finite, `window_end_s > window_start_s`, at least `MIN_WINDOW_SAMPLES`
  in-window samples), `times_s` must be strictly increasing, and the verdict uses
  median-half deltas; the endpoint deltas stay published as diagnostics.
- `check_clubface_ball_contact` bounded the surface gap only above, so a face centre
  sitting on the ball centre reported verified contact at `min_surface_gap_mm =
-21.335`. The gap must now stay within `[-max_interpenetration_m,
max_surface_gap_m]`. The lower bound is caller-declared rather than defaulted: how
  much overlap is physical depends on whether the producing solver models compliant
  contact and the repo holds no governed value for it, so omitting it fails closed
  instead of the gate inventing one.

`GOLF_BALL_RADIUS_M` / `GOLF_BALL_MASS_KG` are now re-exported from the governed
`src/shared/python/core/physics_constants.py` instead of duplicated as literals; the
values are bit-identical, so no measured behaviour changes. A single clubface sample
now broadcasts across a multi-sample ball trajectory, matching the existing
single-ball case.
