### Motion Matching (The Big One)

`src/shared/python/motion_matching/`

- `target.py`, `club_target.py`, `load_club_target.py`,
  `loaders/` — mocap target structures and loaders (xlsx / C3D / JSON).
- `BodyTarget`, `ClubBallTarget`, `MultiSourceTarget` —
  `src/shared/python/motion_matching/`. Frozen dataclasses + an
  aggregator covering club, ball-aware, and full-body capture
  targets. Cost-function code dispatches on `has_club()`,
  `has_ball()`, `has_body()`. See
  [ADR 0006](../../adr/0006-multi-source-motion-targets.md).
- `load_body_target`, `load_club_target` — format-agnostic dispatcher
  loaders in `src/shared/python/motion_matching/`. Route on file
  extension to the per-format loader under `loaders/`.
- `default_body_segments` — helper returning the canonical full-body
  segment label set; use it instead of hard-coding segment names in
  cost terms or visualisations.
- `align_to_simulation_grid.py` — re-time mocap onto a sim grid.
- `cost.py`, `final_cost.py` — cost terms and aggregators.
- `validators.py`, `validate_theta.py` — DbC checks for inputs.
- `metrics.py` — RMSE, peak-velocity match, etc.
- `anchor_contract.py` — `AdmittedAnchor` immutable evidence-gated
  forward-dynamics anchor contract (q, v, a, tau, lambda) preserving the
  G1 / G2 / G3 horizon locks from `acceptance.py` (#14918).
- `independent_replay.py` — deterministic open-loop RK4 replay verifier
  (`verify_independent_open_loop_replay`) with zero feedback-gain or
  state-reset leakage (#14918).
- `fd_reference_contract.py` — forward-dynamics reference contract for smoothed
  motion: tracks spline q/qdot, COM and clubhead weighted by inverse fit
  covariance, keeps tolerance at or above fit uncertainty, never tracks
  accelerations or ground reaction (output only), and refuses a reference
  labelled `GRF_UNVERIFIED` (#18315, #18311 WP6).
- `lineage_parity_admission_gate.py` — lineage-bound cross-engine parity
  and #10350 negative-control admission gate. Rejections split into
  `LineageAdmissionContractError` (numeric, lineage or context invariant)
  and plain `TypeError` (wrong argument type at a boundary); the
  `CANONICAL_CEILINGS` mapping is the single source of non-widening
  ceilings, keyed by policy field name, and the receipt-metric→ceiling map
  checks every admitted metric against it (#14756).
- `plot_trajectory_overlay.py`, `plot_error_timecourse.py`,
  `plot_fit_quality_card.py` — canonical fit visualisations.
- **`diagnostics/`** ← this subpackage is the most often missed.
  - `forward_kinematics.forward_kinematics(angles)` — minimal Python FK
    (pelvis → spine → torso → shoulders → elbows → wrists → hands →
    butt → clubhead). Takes a Simulink-Parameter-style angle dict
    (degrees) and returns a `SkeletonPose` (Cartesian metres).
  - `reference_pose.reference_golfer_setup()` — canonical Address-pose
    joint angles. Single source of truth.
  - `reference_pose.compare_to_reference(angles)` — flag joint angles
    outside the plausible Address range.
  - `_skeleton_render.{draw_segments, draw_delta_arrows, equalize_3d_axes}`
    — matplotlib helpers for 3D skeleton overlays. **Use these instead
    of hand-rolling matplotlib boilerplate.**
  - `clubhead_trace.{compare_clubhead_traces, plot_3d_overlay,
plot_setup_pose_skeletons}` — canonical clubhead-trace comparison.
  - `initial_state_diff.{plot_skeleton_overlay, plot_per_joint_delta_bars,
plot_cartesian_delta_summary, summarize_for_pr_comment}` —
    input-MAT requested-vs-resolved diagnostics.
