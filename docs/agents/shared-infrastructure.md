# Shared Infrastructure Directory

This document is split into 3 parts under [`shared-infrastructure/`](shared-infrastructure/) to stay under the documentation size budget (`scripts/config/doc_size_budget.json`). The parts are in reading order and together hold the full original text. Append new sections to the last part; start a new part when it nears the budget.

## Parts

1. [Part 1: Native Camera and Model Hypothesis Admission](shared-infrastructure/part-01-native-camera-and-model-hypothesis-admis.md) through Tools Sidebar (Optional)
   - Native Camera and Model Hypothesis Admission
   - Engine Abstraction
   - [Active joint strength surfaces](../development/strength_surface.md)
   - Simulation Backends (GPU-Ready, Backend-Agnostic)
   - [Forward torque QP](../development/forward_qp.md)
   - Shot Pattern Experiments
   - Tools Ground-Model Consumer Boundary
   - Data Processing Provider Boundary
   - Signal Provider Boundary
   - Motion Matching (The Big One)
   - [Measured v2 anatomical ROM](../development/measured_rom.md)
   - Cross-Engine Pose Interchange
   - Body-Part Visualisation Toolkit
   - Force and Torque Overlay Pipeline
   - Ground-Reaction Analysis Core
   - Impact Parameters
   - Video Timing
   - Bounded One-Step Muscle Allocation
   - Shared Quasistatic Muscle Force Evaluation
   - MyoFullBody Muscle-Driven Swing
   - MOSAIC Model-Aware Matching Estimator
   - Anthropometrics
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
   - [Motion Capture Pose Contracts](../../src/shared/python/motion_pipeline/pose_contracts.py)
   - [Synthetic Club Builds](../research/club_build.md)
   - [Shaft Replay Sweeps and Pareto Ranking](../research/shaft_replay.md)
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
   - [Synthetic Shaft EI Records](../../src/shared/python/clubfitting/shaft_fit_record.py) — For increasing butt-to-tip stations (m), integrate linear EI (N·m²) over each span third and divide by its length. Fixture hashes cover compact JSON [stations, EI]. These illustrative curves have no measured calibration or CPM. Reproduce the analytic check (relative tolerance 1e-12) with `python -m pytest tests/unit/clubfitting`.
   - [Showcase Package Regeneration](../../src/shared/python/fleet_render/showcase_regenerator.py)
   - [Fleet Render](../../src/shared/python/fleet_render/cli.py) validates pinned render requests and dispatches host-supplied Blender, MuJoCo, or Matplotlib runners. Missing runners return exit 3.
   - [Swing Variation Bundle v1](../../src/shared/python/swing_comparison/variation.py) for flexible-shaft comparison data, failure states and fixture provenance. See [Swing Variation Requests and Phase Alignment](../motion_pipeline/swing_variation_phase.md).
   - [Swing variation comparison view](../../src/shared/python/swing_comparison/variation_view.py) for the headless ratio table, phase/time overlays, validity badges and failed-solve placeholder over bundle v1.
   - [Phase Sync](../../src/shared/python/swing_comparison/phase_sync.py) — Six swing events found the same way for both swings, a monotone clock through them (1 ms tolerance), and the rule for how each channel may be compared.
   - [Comparison Preset](../../src/shared/python/showcase/comparison_preset.py) — Two matched swings with provenance, alignment and normalisation. Load it with `preset_07_registry.resolve_preset_file`; [Comparison Layout](../../src/shared/python/fleet_render/comparison_layout.py) gives the split panels and the regenerator entry.
   - [Motion Layers](../../src/shared/python/motion_layers/__init__.py) — Kinematic isolation at the thorax: pivot and arm clocks, hard-cut takes and a flagged replay that dynamics code refuses. See [Motion Layers](../motion_pipeline/motion_layers.md).
   - [Fitted swing video](../../src/shared/python/showcase/side_by_side_video.py)
     goes from a capture and its motion-matching rollout bundle to a video in two commands
     (MuJoCo, OpenCV and FFmpeg; the capture's full frame range):

     ```bash
     python3 -m src.tools.native_viewer_export.showcase_fit swing.c3d rollout.npz
     ```

     ```bash
     MUJOCO_GL=egl python3 -m src.shared.python.showcase.side_by_side_cli swing.c3d clip.mp4
     ```

     `rollout.npz` is from `python3 scripts/same_input_bundle.py export --run-dir RUN --out rollout.npz`
     on a pipeline run, or `kinetic_match --method feedback_tracked_dynamics` on that export.
     The [producer](../../src/tools/native_viewer_export/showcase_fit.py) writes
     `swing.c3d.showcase.npz`. Its loads are rollout model estimates, not measurements. It refuses
     another capture's bundle, inverse-dynamics or implausible matches, lead-ins, zero efforts,
     unloaded feet and unsolved grips. Loads after impact and any ball flight are NaN.
     See [Grip Wrench](../../manuals/upstreamdrift/chapters/11-grip-wrench.qmd) for frames and limits.
     Without `--fit` the video command looks for `INPUT.showcase.npz`, then only validates.
     A hand-built fit stores the hex `source_sha256`, zero-based integer `impact_frame` and one sample per capture frame.
     In `joints_m[N,19,3]` (+X downrange, +Z up), give head, neck, left then right for each of
     shoulder, elbow, wrist, hip, knee, ankle and toe, followed by grip, clubhead and ball.
     Both `grip_wrench` and `ground_wrench` are world-frame N×6 arrays of XYZ forces (N) and
     moments (N·m) at the grip and centre of pressure respectively. Use numeric arrays without pickles.
     NaN is accepted only where nothing is shown (loads after impact, and the ball). Declared units
     or frame keys must match. Loads are smoothed and plotted up to impact only. The readouts and
     plot cursors then hold, marked `at impact`, and the force arrow is hidden.

   - [Held-Out Swing Validation](../research/force_plate_contract/held_out.md) — Compare frozen predictions with paired plate and launch monitor exports.
   - [Shot Lab](../../src/shared/python/physics/shot_lab.py) resolves setup, contact status and still-air outcomes. See [Shot Lab Geometry](../development/shot_lab_geometry.md).
   - [Shot Presets](../../src/shared/python/physics/shot_presets.py) supplies illustrative delivery settings and shape retention.
   - [Shot Sampling](../../src/shared/python/physics/shot_sampling.py) generates paired scenarios with assumed spreads. See [Shot Lab Sampling](../development/shot_lab_sampling.md).
