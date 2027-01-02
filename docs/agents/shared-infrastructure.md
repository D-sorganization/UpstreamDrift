# Shared Infrastructure Directory

This document is split into 3 parts under [`shared-infrastructure/`](shared-infrastructure/) to stay under the documentation size budget (`scripts/config/doc_size_budget.json`). The parts are in reading order and together hold the full original text. Append new sections to the last part; start a new part when it nears the budget.

## Parts

1. [Part 1: Native Camera and Model Hypothesis Admission](shared-infrastructure/part-01-native-camera-and-model-hypothesis-admis.md) through Tools Sidebar (Optional)
   - Native Camera and Model Hypothesis Admission
   - Engine Abstraction
   - [Active joint strength surfaces](../development/strength_surface.md)
   - Simulation Backends (GPU-Ready, Backend-Agnostic)
   - [Swing Family Dynamics Admission](../motion_pipeline/family_admission.md) checks a solver trajectory against calibrated contact and strength limits.
   - [Forward torque QP](../development/forward_qp.md)
   - [Measured QP Rollout Receipts](../development/forward_qp.md#measured-qp-rollout-receipts)
   - Shot Pattern Experiments
   - Tools Ground-Model Consumer Boundary
   - Data Processing Provider Boundary
   - Signal Provider Boundary
   - Motion Matching (The Big One)
   - [Regional Trunk Replay](../../src/shared/python/motion_matching/de_leva_trunk.py) migrates a rigid v1 bundle with explicit Table 4 endpoints and assumed regional motion (#18151).
   - [Measured v2 anatomical ROM](../development/measured_rom.md)
   - Cross-Engine Pose Interchange
   - Body-Part Visualisation Toolkit
   - Force and Torque Overlay Pipeline
   - Ground-Reaction Analysis Core
     - [GRF Plausibility Gate](../../src/shared/python/biomechanics/grf_plausibility.py) — `evaluate_ground_reaction_plausibility` (#18313)
   - Impact Parameters
   - Video Timing
   - Bounded One-Step Muscle Allocation
   - Shared Quasistatic Muscle Force Evaluation
   - MyoFullBody Muscle-Driven Swing
   - MOSAIC Model-Aware Matching Estimator
   - Anthropometrics
     - [Population-Scaled Segment Inertia](../development/segment_solids.md)
   - Plot Style Toolkit
   - Pose Editor (Interactive Joint-Angle UI)
   - Model Appearance (Engine-Agnostic Visuals)
   - Theme / Typography
   - Mocap Data Loading
     - [Detector JSON Values](../motion_pipeline/formats.md#detector-json-values) use `motion_pipeline/sources/_detector_json.py` before point construction.
   - Launch Monitor Analytics
   - Logging / Config
   - Launcher Base
   - Launcher Embedding + Cross-Tool IPC
   - Tools Sidebar (Optional)
2. [Part 2: Sidekick (AI Chat / Agentic Assistant)](shared-infrastructure/part-02-sidekick-ai-chat-agentic-assistant.md) through Flight and Rollout Unit Gate
   - Sidekick (AI Chat / Agentic Assistant)
   - Rust Kernels
   - Shared Model and Video Analysis
   - Native Simscape Marker Frames
   - Historical Research Fit Jobs
   - Repository Python Worker Environments
   - Historical Research Refit Controls
   - Historical Research Video Captions
   - Historical Authored Generalized Efforts
   - Compiled Historical Model Resources
   - Bounded Hermite Coordinate Domain
   - Authored Source Contact Phases
   - Explicit Fitting Coordinates and Stored Overlay Recall
   - Raw Shaft Fragment Derivative Diagnostics
   - Authenticated Replay Impact and Local Research Golf
   - Golf View Presets and Bundle Overlay Provider
   - Lift Pack Parity Audit
   - Native OpenSim Marker Geometry
   - Segmental Spine
   - Vertical Force Plates
     - [Recorded Swing Audit](../research/grf_cop_audit/methods.md) — `src/shared/python/force_plates/swing_audit.py`
   - Putting Analytics
   - Grip Modelling (GripSpec, Procedural Builder, Contact and Preview)
   - [Bilateral Grip Frame Refit](../development/grip_refit.md)
   - Motion Datasets (Canonical Swing Schema and `ud-swing` Inspector)
   - Capture Evidence Integrity
   - Verification Runs Protocol
   - Flight and Rollout Unit Gate
3. [Part 3: AffineDrift Comparison Fixtures](shared-infrastructure/part-03-affinedrift-comparison-fixtures.md)
   - AffineDrift Comparison Fixtures
   - Support Polygon Geometry
   - CI Runner Routing Evaluator
   - Measured Prediction Loop
   - [Twelve-Sensor RW3 Inverse Kinematics](../motion_pipeline/rw3_ik.md)
   - [MAP Hip Joint Calibration](../../src/shared/python/motion_pipeline/scaling/map_hjc_calibration.py) (WP2 #17967)
     - Supply the trusted WP1 digest, positive measured and template lengths (m), local marker offsets (m), and rigid pelvis-frame femur samples (m). Scale = measured/template. Offsets and lengths are inputs.
     - Below 20° trimmed max pairwise span (80% of rays closest to the median ray, checked from the prior center and on post-fit inliers) or when fewer than `min_frames` inliers remain post-fit, retain its mean and multiply covariance by 1.05. Span alone cannot guarantee full excitation.
     - Otherwise minimize Gaussian center prior cost plus Huber radial errors (10 mm cutoff, 4 mm noise) over center and radius. IRLS stops below a 0.1 µm step within 25 updates. Report the center block of inverse weighted information (m²).
     - Run `python -O -m pytest --disable-socket tests/unit/motion_pipeline/test_map_hjc_calibration.py`. Seed 17967 requires error below 5 mm and squared Mahalanobis distance ≤16.27. Seed 777 requires below 6 mm with 15% outliers. Synthetic evidence only.
   - Tool Contract
   - Matched-Swing Partition Isolation
   - Grip Load Reports
   - Swing Report Capture Manifest
   - [Motion Capture Conversion](../motion_pipeline/formats.md#converting-motion-captures)
     uses `motion_pipeline.converter.convert` for single files and `convert_batch` for folders.
   - [Batch Swing Family Generation](../motion_pipeline/family_batch.md) runs independent requests and registers immutable records.
   - [Motion Capture Pose Contracts](../../src/shared/python/motion_pipeline/pose_contracts.py)
   - [Synthetic Club Builds](../research/club_build.md)
   - [Assembly and Address Fixtures](../research/club_build.md#assembly-and-address-fixtures)
   - [Sampled Head Pose and Contact](../research/shaft_contact.md#sampled-head-pose)
   - [Shaft Replay Sweeps and Pareto Ranking](../research/shaft_replay.md)
   - [Record-Backed Flex Comparison](../development/video09_shaft_overlay.md#record-backed-comparison)
   - [Impact-Aligned Flex Overlays](../development/fleet_flex_overlay.md)
   - [Read-Only Flex Panel](../development/readonly_flex_panel.md)
   - [Shaft Visuals](../../src/shared/python/clubfitting/shaft_visuals.py) — Pass each grip-relative `ShaftShape.points_m` as immutable rows of (along, lead, droop) metres to `ShaftFrame`. Supply degrees of closure and the matching grip pose. Feed the indices from `freeze_timeline` to both views and the dock. The three event tags are `peak_load`, `reversal` and `first_contact`.
   - [Blender Shaft Overlay](../../src/shared/python/clubfitting/shaft_blender.py) — Use `install_shaft_scene(bpy, scene, shaft_geometry(frame, pose), view=view)` for each exposure in `FO` and `DTL`. Amber shows lag or droop, teal shows lead or kick. The emissive rod follows the live grip. Inspect five synthetic pairs by running `blender --background --factory-startup --python-exit-code 1 --python scripts/shaft_visual_qc.py -- /tmp/shaft-check` with a new directory.
   - [Shaft Figure](../../src/shared/python/clubfitting/shaft_figure.py) — Use `shaft_figure(record, style="broadcast-alpha", frame=frame)` in a 16∶9 composite. Use `style="print"` for white paper. Only supply measured CPM. Pass a mapping of the four flex classes to verified [rigid-twin results](../../src/shared/python/club_fitting/rigid_twin_comparison.py) as `impact` for the first-contact card.
   - [Tagged C3D Pose Decoding](../../src/shared/python/motion_pipeline/transforms/__init__.py)
     uses `decode_triads(C3DAdapter().load_tagged(path))` with ezc3d. UD v1 stores
     local X and Y columns as 100 mm offsets in Z-up coordinates. The normalized
     Gram matrix must match identity within 1e-4 before cross-product recovery.
     [RW3 Export](../../src/shared/python/motion_pipeline/sinks/rw3_sink.py)
     requires complete, evenly sampled poses. Pass the C3D source path to
     `write_any` to retain earlier calibration losses in the receipt.
   - [Rigid Marker Cluster Reconstruction](../motion_pipeline/formats.md#rigid-marker-cluster-reconstruction)
     uses [reconstruct_clusters](../../src/shared/python/motion_pipeline/transforms/cluster_poses.py)
     for untagged captures with registered marker offsets in metres.
   - [Direct RW3 Wrist Angles](../motion_pipeline/rw3_wrist.md)
   - [Pelvis and Chest Motion](../motion_pipeline/center_kinematics.md)
   - [Bilateral Wrist and Bushing Limits](../motion_pipeline/rw3_wrist.md#bilateral-wrist-and-bushing-limits)
   - [Sourced Wrist Limits and Passive Torque](../motion_pipeline/rw3_wrist.md#sourced-limits-and-passive-tissue-torque-18297) uses [`anatomical_angles.wrist_passive`](../../src/shared/python/anatomical_angles/wrist_passive.py) for sourced envelope bounds, passive wrist torque/damping and `limit_determined` sensitivity labels.
   - [Synthetic Shaft EI Records](../../src/shared/python/clubfitting/shaft_fit_record.py) — For increasing butt-to-tip stations (m), integrate linear EI (N·m²) over each span third and divide by its length. Fixture hashes cover compact JSON [stations, EI]. These illustrative curves have no measured calibration or CPM. Reproduce the analytic check (relative tolerance 1e-12) with `python -m pytest tests/unit/clubfitting`.
   - [Showcase Package Regeneration](../../src/shared/python/fleet_render/showcase_regenerator.py)
   - [Preset 07](../../src/config/render/presets/README.md#package-preset-07) binds the tension and compression descriptor, parkland plate and frame timings to the showcase package.
   - [Render Preset Registry](../../src/config/render/presets/README.md) binds preset IDs to registered scripts. Use [load_registry](../../src/shared/python/fleet_render/preset_registry.py) to check canonical defaults, multi-run package references and coverage of legacy entrypoints.
   - [Render QC](../../src/shared/python/fleet_render/qc.py) checks observed geometry and locks and records per-preset evidence. See [Nightly Replay](../../src/config/render/presets/README.md#replay-the-pinned-smoke) for the quarantine procedure.
   - [Fleet Render](../../src/shared/python/fleet_render/cli.py) validates pinned render requests and dispatches host-supplied Blender, MuJoCo, or Matplotlib runners. Missing runners return exit 3.
   - [Render Request Schema](../../src/shared/python/reporting/render_request.py) — Shared versioned (v1) render-request document (`from_dict`/`to_dict`, `save`/`load`, `validate` CLI) reused by the CLI and later API, MCP, GUI and React clients. Schema defaults for `camera_view`, `playback_speed` and `resolution` are stated in the module docstring.
   - [Swing Variation Bundle v1](../../src/shared/python/swing_comparison/variation.py) for flexible-shaft comparison data, failure states and fixture provenance. See [Swing Variation Requests and Phase Alignment](../motion_pipeline/swing_variation_phase.md).
   - [Swing variation comparison view](../../src/shared/python/swing_comparison/variation_view.py) for the headless ratio table, phase/time overlays, validity badges and failed-solve placeholder over bundle v1.
   - [Flexible-shaft step convergence](../motion_pipeline/shaft_convergence.md) for timestep-halving admission of any shaft solver, the generalized-α integrator and a synthetic two-way coupled hub and shaft.
   - [Phase Sync](../../src/shared/python/swing_comparison/phase_sync.py) — Six swing events found the same way for both swings, a monotone clock through them (1 ms tolerance), and the rule for how each channel may be compared.
   - [Swing Family Requests and Library Records](../motion_pipeline/swing_family.md) for immutable requests, measured outcomes and admission metadata.
   - [Swing Operator Composition](../../src/shared/python/swing_comparison/operator_pipeline.py)
   - [Pelvis Shift and Contact Margins](../../src/shared/python/swing_comparison/lateral_shift.py)
   - [Swing Family Comparison](../motion_pipeline/family_view.md) supplies facet selection, synchronized overlays and a joint load table.
   - [Wrist Lag and Release](../../src/shared/python/swing_comparison/wrist_lag.py)
   - [Swing Face Rotation](../../src/shared/python/swing_comparison/face_rotation.py)
   - [Swing Plane Tilt](../../src/shared/python/swing_comparison/plane_tilt.py)
   - [Swing Operator Phase Windows](../../src/shared/python/swing_comparison/operator_phase.py)
   - [Swing Kinetics Pair](../../src/shared/python/swing_comparison/kinetics_pair.py) — Dynamics-file access and event alignment for a swing against a reference.
   - [Comparison Preset](../../src/shared/python/showcase/comparison_preset.py) — Two matched swings with provenance, alignment and normalisation. Load it with `preset_07_registry.resolve_preset_file`; [Comparison Layout](../../src/shared/python/fleet_render/comparison_layout.py) gives the split panels and the regenerator entry.
   - [Shaft Report Adapter](../../src/shared/python/showcase/shaft_report_adapter.py) — Pass the trusted WP4a `manifest_sha256` and shaft preset ID to `load_shaft_report_section`. The returned HTML uses URLs relative to the verified, immutable package. The adapter reads only the manifest and files listed in it. It verifies all bytes and embeds only the selected preset.
     Set the writer's shaft runs to `SHAFT_FLEX_RUNS`. Supply views `plot`, `table`, `FO`, `DTL`, `FO_clip` and `DTL_clip` for each run. Use PNG, JPEG or WebP for plots and stills, UTF-8 CSV with unique headers for tables, and MP4 or WebM for clips. Add a suffix such as `_peak_load` for multiple exposures. A clips-only package cannot supply a complete section. See the [writer fixture](../../tests/unit/showcase/test_shaft_report_adapter.py).
   - [Motion Layers](../../src/shared/python/motion_layers/__init__.py) — Kinematic isolation at the thorax: pivot and arm clocks, hard-cut takes and a flagged replay that dynamics code refuses. See [Motion Layers](../motion_pipeline/motion_layers.md).
   - [Held-Out Swing Validation](../research/force_plate_contract/held_out.md) — Compare frozen predictions with paired plate and launch monitor exports.
   - [Shot Lab](../../src/shared/python/physics/shot_lab.py) resolves setup, contact status and still-air outcomes. See [Shot Lab Geometry](../development/shot_lab_geometry.md).
   - [Shot Presets](../../src/shared/python/physics/shot_presets.py) supplies illustrative delivery settings and shape retention.
   - [Shot Sampling](../../src/shared/python/physics/shot_sampling.py) generates paired scenarios with assumed spreads. See [Shot Lab Sampling](../development/shot_lab_sampling.md).
   - [Measured Force-Plate GRF Injection](../../src/shared/python/motion_matching/measured_grf_injection.py)
   - [Double-Pendulum Equations-of-Motion Report](../../src/shared/python/eom_report/__init__.py) — Lagrange, Newton-Euler and Kane from one SymPy tree with text, LaTeX and PDF output and a mutation-tested harness. See [Equations-of-Motion Report](../development/eom_report.md) (#18302).
