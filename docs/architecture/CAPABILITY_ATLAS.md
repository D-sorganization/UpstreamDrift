# Generated Capability and Architecture Map

<!-- Generated: python3 -m scripts.generate_capability_atlas -->

[Open the Interactive Reference](../../ui/public/capability-atlas/index.html)

**74 launcher tiles · 95 feature contracts.**
This catalog follows the existing launcher and parity registries. A registry
status is not a runtime health check or scientific validation.

## System Context and Containers

```mermaid
flowchart LR
  accTitle: System Context and Containers
  accDescr: Source-backed connections. File arrows require explicit artifact exchange.
  n0["Operator"]
  n1["Desktop Workbench"]
  n2["Web and Tauri"]
  n3["Application API"]
  n4["Motion Pipeline"]
  n5["Physics Engines"]
  n6["Session and Export Files"]
  n7["Tools Contracts"]
  n8["Coaching References"]
  n9["Expert Reference Library"]
  n10["Expert Comparison"]
  n11["Attributed Club Catalog"]
  n12["Club Catalog Exchange"]
  n13["Model Analysis"]
  n14["Metric Reference Planes and Points"]
  n15["Registered Metric Readouts"]
  n16["Simulation Trace Import"]
  n17["Pose Studio World References"]
  n0 -->|"Camera and analysis controls"| n1
  n0 -->|"Available browser tools"| n2
  n2 -->|"REST and WebSocket requests"| n3
  n1 -.->|"Session bundles and video"| n6
  n6 -.->|"TRC marker file"| n4
  n4 -->|"Canonical motion and retargeting"| n5
  n1 -->|"Pinned mocap schema"| n7
  n12 -->|"Attributed build records"| n11
  n13 -->|"Shared drawing editor"| n8
  n10 -->|"Draw on Comparison"| n8
  n5 -->|"Trace v2 HDF5 marker channels"| n16
  n16 -->|"Validated reference asset"| n9
  n13 -->|"Registered motion, world references and scene clock"| n15
  n10 -->|"Registered motion, camera scene and time"| n15
  n14 -->|"Shared GeometryControls and ReferenceGeometry"| n17
  n1 -->|"Pose Studio 3D References button"| n17
```

## Capture Workflow

```mermaid
flowchart LR
  accTitle: Capture Workflow
  accDescr: Source-backed connections. File arrows require explicit artifact exchange.
  n0["Paper and Ruler Placements"]
  n1["Reviewed Camera Layout"]
  n2["Motion Pipeline"]
  n3["Session and Export Files"]
  n4["Camera Setup"]
  n5["Capture Library"]
  n6["Swing Selection"]
  n7["Coaching References"]
  n8["Expert Reference Library"]
  n9["Expert Comparison"]
  n10["Comparison Deliverables"]
  n11["Attributed Club Catalog"]
  n12["My Clubs"]
  n13["Model Analysis"]
  n14["Metric Reference Planes and Points"]
  n15["Reuse Calibration for a New Swing"]
  n16["Set up Cameras and Plan"]
  n17["Calibrate the Camera and Lens Profile"]
  n18["Record or Import the Swing Take"]
  n19["Detect the Pose in Every View"]
  n20["Annotate or Correct Points by Hand"]
  n21["Review Joint Reliability"]
  n22["Reconstruct in 3-D"]
  n23["Analyse the Single View"]
  n24["Fit the Articulated Golfer"]
  n25["Kinetics and Model Comparison"]
  n26["Export to the Motion Pipeline"]
  n4 -.->|"Versioned camera plan"| n16
  n18 -.->|"Original frames and fixed camera settings"| n0
  n0 -->|"Identified placements and held-out observations"| n1
  n17 -.->|"Reviewed lens profiles with distortion"| n1
  n1 -.->|"Reviewed camera poses and complete intrinsics"| n22
  n16 -->|"Resolved plan / imported views"| n18
  n18 -.->|"Separate chessboard take"| n17
  n18 -.->|"Recorded swing videos"| n19
  n18 -.->|"Video frames"| n20
  n19 -.->|"2-D observations"| n21
  n20 -.->|"Converted observation set"| n21
  n19 -.->|"Single-view observations"| n23
  n17 -.->|"intrinsics.json"| n22
  n21 -.->|"Reviewed multi-view observations"| n22
  n22 -.->|"joints_3d_m.npy"| n24
  n24 -.->|"joint_angles.json"| n25
  n22 -.->|"Reconstruction artifacts"| n26
  n26 -.->|"TRC / canonical JSON"| n2
  n23 -.->|"Annotated clips and metrics"| n3
  n5 -->|"Existing session / imported videos"| n18
  n18 -.->|"Original camera recordings"| n6
  n6 -.->|"swing_edits.json"| n19
  n6 -.->|"Swing video + provenance"| n3
  n5 -->|"Original camera view + saved drawing layer"| n7
  n6 -->|"Original camera view + saved drawing layer"| n7
  n7 -.->|"Annotated PNG / swing video + portable drawing sidecar"| n3
  n5 -->|"Saved reference assets, titles, notes and archive state"| n8
  n3 -.->|"C3D, canonical marker animation or expert video"| n8
  n8 -->|"Expert video / marker animation"| n9
  n6 -->|"Saved trim, crop, drawings and original clock"| n9
  n22 -->|"Camera intrinsics, distortion and pose"| n9
  n9 -.->|"Comparison video + reproducible sidecar"| n10
  n11 -->|"Attributed build and player overrides"| n12
  n5 -->|"Selected capture identity"| n12
  n12 -->|"Selected club snapshot and eligible SI context"| n24
  n8 -->|"Selected marker motion"| n13
  n13 -->|"Shared geometry controls"| n14
  n9 -->|"Shared geometry controls"| n14
  n14 -.->|"Saved world geometry"| n10
  n1 -.->|"Original reviewed result and archived observations"| n15
  n15 -.->|"Capture-owned reviewed layout assignment"| n22
  n5 -->|"Named saved calibrations and capture identity"| n15
```

Dashed connections exchange files explicitly. Single-view analysis is
2-D; calibrated reconstruction requires multiple views and geometric observability.

## Guided Capture Goals

Select outcomes in the interactive atlas and open its saved plan in Capture Wizard.
These are executable prerequisites; the architecture arrows above describe data flow.

```mermaid
flowchart LR
  accTitle: Capture Goal Prerequisites
  accDescr: Required inputs for guided capture outcomes. Optional steps may be skipped.
  s0["Capture Library"]
  s1["Swing Selection"]
  s0 --> s1
  s2["Coaching References"]
  s1 --> s2
  s3["Expert Reference Library"]
  s0 --> s3
  s4["Expert Comparison"]
  s1 --> s4
  s3 --> s4
  s5["Detect the Pose in Every View"]
  s1 --> s5
  s6["Analyse the Single View"]
  s5 --> s6
  s7["Calibrate the Camera and Lens Profile"]
  s0 --> s7
  s8["Review Joint Reliability"]
  s5 --> s8
  s9["Reconstruct in 3-D"]
  s8 --> s9
  s7 --> s9
  s10["My Clubs (Optional)"]
  s0 --> s10
  s11["Fit the Articulated Golfer"]
  s9 --> s11
  s10 --> s11
  s12["Export to the Motion Pipeline"]
  s9 --> s12
  s13["Expert Comparison"]
  s9 --> s13
  s3 --> s13
  g0(["Trim and Crop a Swing"])
  s1 --> g0
  g1(["Add Coaching Lines and Shapes"])
  s2 --> g1
  g2(["Compare with an Expert Video"])
  s4 --> g2
  g3(["Measure Single-View Swing Timing"])
  s6 --> g3
  g4(["Reconstruct Multiple Views in 3-D"])
  s9 --> g4
  g5(["Fit a Body Model to a Reconstruction"])
  s11 --> g5
  g6(["Export Reconstructed Motion"])
  s12 --> g6
  g7(["Project an Expert into Reconstructed Cameras"])
  s13 --> g7
```

## Feature Surfaces

| Feature | Registry Status | Source Surfaces |
| --- | --- | --- |
| Analysis Tools REST endpoints (swing metrics, biomechanics) | parity | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis_tools.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/AnalysisTools.tsx) |
| ZTCF/ZVCF + induced-acceleration counterfactuals | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/biomechanics/ztcf.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/CounterfactualPanel.tsx) |
| Cross-engine robustness dashboard (perturbation/CV) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/cross_engine_dashboard.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/cross_engine.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/CrossEngineDashboard.tsx) |
| Per-hand grip wrench on the club (weld multipliers and efc_force): overlay glyphs and force/couple plots | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/grip_wrench_plots/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/GripWrenchCharts.tsx) |
| Ground reaction plots: per-foot and net force (N and body weights), vertical load share, CoP path, free moment and moment about CoM | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/ground_reaction_plots/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/GroundReactionCharts.tsx) |
| Impact parameters panel (speed, attack angle, path, face, face-to-path, dynamic loft, spin loft) relative to a target line | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/impact_parameters_panel/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/ImpactParametersPanel.tsx) |
| Dynamic ISP Ribbon, MacKenzie Force Arrows, and Live Readouts | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/dashboard/advanced_analysis.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/IspDynamicPanel.tsx) |
| Static analysis plots (20+ plot types) | parity | [pyqt](https://github.com/D-sorganization/Tools/blob/main/src/shared/python/plot_engine/pyqt6_widget.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis_plots.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/PlotsSection.tsx) |
| Exercise + injury-risk biomechanics dashboards | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/exercise_dashboard.py) |
| Physics-informed biomechanics models | gap |  |
| Anatomical Event Table of Wrist and Forearm Terms at Swing Events | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/ui/anatomical_event_table_widget.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/biomechanics.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/anatomicalEventTable/AnatomicalEventTable.tsx) |
| Canonical-core estimation/comparison workspaces | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/canonical_core/estimation.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/CanonicalCoreShell.tsx) |
| Live app/engine context in chat | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_sidekick_sidebar.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/services/chat_app_context.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/ui/ChatContextChip.tsx) |
| AI chat transport (message send/stream) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_sidekick_sidebar.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/chat_ws.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Chat.tsx) |
| Club-Fitting Flex Comparison Sheet | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/club_fitting/flex_comparison.py) |
| Club-Fitting Flex Sweep (Same Hand Motion, Every Flex) | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/club_fitting/flex_sweep.py) |
| Club-Fitting Shaft Report Pages And Tables | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/club_fitting/shaft_report.py) |
| Pose subscriber developer demo | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/pose_subscriber_demo/__main__.py) |
| Diagnostics + integrations-health panel | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/integrations_health_panel.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/diagnostics.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/ui/DiagnosticsPanel.tsx) |
| Document library / project map viewer | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/library_widget.py) |
| Drake GUI force/torque arrows and live tension/compression shading | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/engines/physics_engines/drake/python/src/drake_force_overlay.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/force_overlays.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/visualization/ForceOverlay.tsx) |
| Per-engine interactive dashboards (Drake, JaxSim, MuJoCo, Pinocchio) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/drake_dashboard.py) |
| Engine load/probe + basic simulation loop | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_simulation.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/engines.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Simulation.tsx) |
| Export/recording parity (HDF5/MAT/C3D/CSV/video, persisted recordings) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/data_io/export.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/recordings.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/simulation/RecordingsPanel.tsx) |
| Time-based native video export with full-, half- and quarter-speed clips and an impact slow-motion clip | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/native_viewer_export/cli.py) |
| Tiles that open sibling model repositories | exempt |  |
| Flexible Chain Shaft Is The Golfer Model Default | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/motion_matching/execution/spec_revisions.py) |
| Docker engine management dialog | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/docker_manager.py) |
| Embedded tool host (tabs + docks) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/embedded_host.py) |
| MCP server configuration writer/preferences | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/mcp_config_writer.py) |
| Launcher min_maturity filter | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_orchestrator.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/launcher.py) |
| Launcher tile grid from shared manifest | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/embedded_tool_bootstrap.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/launcher.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Dashboard.tsx) |
| Manifest tile web-reachability contract (route / native-window / unavailable) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/embedded_tool_bootstrap.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/launcher.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Dashboard.tsx) |
| Weightlifting viewing and analysis for the five lifts (squat, deadlift, bench press, snatch, clean and jerk): lift selection, barbell, hand-force and GRF overlays, plots | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/exercise_dashboard.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/lifting.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/LiftBaseline.tsx) |
| Closed-loop null-space exploration (NSX): invariants, envelopes, hand split and diagnostics from one plot model, with a registry preset selector | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/grip_wrench_plots/window.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis_loop_nullspace.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/LoopNullSpacePanel.tsx) |
| Closed-loop null-space variability and consistency (NSX-100): kernel heatmap, variance budget, strategy Pareto and face dispersion from the plot model 2.0.0 sensitivity panels, with disturbance, mechanism, strategy, outcome-priority and engine controls | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/grip_wrench_plots/variability_tab.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/analysis_loop_nullspace.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/loopNullSpace/VariabilityView.tsx) |
| Tour matching viewer | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/tour_matching_viewer/__main__.py) |
| Motion-capture breadth (C3D upload/playback, OpenPose source) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/freemocap_sidecar/run_freemocap.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/motion_capture.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/MotionCapture.tsx) |
| Motion Capture Converter Panel | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/motion_capture_converter/gui.py) |
| Kinetic match: forces and torques for a kinematic best match (CLI, REST, MCP, Model Explorer) | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/kinetic_match_dialog.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/agent_sim_run.py) |
| MuJoCo GUI force/torque overlays drawn through the shared glyph renderers (native viewer and MeshCat) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_rendering_mixin.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/force_overlays.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/visualization/ForceOverlay.tsx) |
| About/version info + onboarding | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/about_dialog.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/about.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/ui/AboutModal.tsx) |
| OpenCap session import action and OpenSim engine handoff | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/engines/physics_engines/opensim/python/opencap_import_action.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/opencap.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/opencap/OpenCapImportModal.tsx) |
| Swing Optimizer (trajectory optimization GUI) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/optimization/swing_optimizer.py) |
| AI Protocol (AIP) structured method dispatch | parity | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/aip.py) |
| Measured Prediction Loop Headless Surface (Receipts and Sweeps) | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/sim_run/predict_command.py) |
| Golfer body appearance with a visible head, face and neck in every engine render | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/model_appearance/head.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/visualization/HeadModel.tsx) |
| Realistic Club Head And Ball Rendering | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/model_appearance/club_head_mesh.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/visualization/ClubHead.tsx) |
| Swing Report Full/Custom Plot Selection and Package Export | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/ui/swing_report_dialog.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/swing_report.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/analysis/swingReport/SwingReportDialog.tsx) |
| Desktop-only settings tabs (MCP Servers, Processes, Startup/Docker, Layout, Performance) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/settings_dialog.py) |
| Settings/preferences surface + persistence | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/settings_dialog.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/settings.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Settings.tsx) |
| Sidekick chat assistant panel | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/ai/gui/assistant_panel.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/chat_ws.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/ui/ChatPanel.tsx) |
| Sidekick OS terminal / REPL / Jupyter / skills | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_sidekick_sidebar.py) |
| Ball Flight Simulator tool | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/ball_flight_gui/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/ball_flight.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/BallFlight.tsx) |
| Web SimulationControls wiring (camera presets, recording toggle, trajectory export, force overlays, actuator controls) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_simulation.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/force_overlays.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/simulation/SimulationControls.tsx) |
| Golf Simulation Suite (parameter sweeps, batch runs) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/golf_simulation_suite/__main__.py) |
| Live simulation data over WebSocket pub-sub | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/launcher_simulation.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/simulation_ws.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Simulation.tsx) |
| Shot Tracer / ball-flight visualization | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/_shot_tracer_gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/ball_flight.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/BallFlight.tsx) |
| Swing-to-flight pipeline tool | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/swing_flight_pipeline/gui.py) |
| Swing Objective Lab — mechanism-vs-outcome downswing comparison | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/adapters/swing_objective_lab_embed.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/swing_objectives.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/SwingObjectiveLab.tsx) |
| BunkerShot3D designer workbench (W2 sole parameters, W3 sand condition, F0 dynamic-RFT shot, W7 metrics, playability window, bounce utilisation, animated sole load field, 3-D shot animation through the ADR-0027 viewport, linked scalar traces with a validity band, F1 sand-field cross-sections, A/B comparison, validity verdict) | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/bunker_shot_gui/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/bunker_workbench.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/BunkerWorkbench.tsx) |
| Capture Rig camera controller with the live view as the central pane and every control in a movable dock (step rail with the next action, settings tabs, action grid, log drawer) with saved layouts, themed header with status strip and workflow-grouped actions that reflow to fit a narrow pane, transport-style recorder (countdown, presets, REC readout, live view during the take), overlay player, camera-subset matching (variants), model-on-video overlays, provenance viewer and manual point annotation/editing; layout model with named layout presets, an interactive layout editor, live preview and playback composited through the chosen multiview layout, and composite multiview video export; non-destructive swing trim/crop and separate video export, visible capture library with durable swing notes, import/open/edit, archive/restore and storage management; saved coaching lines/arrows/circles/ellipses/rectangles with selection, resize, undo/redo, frame visibility and annotated still/video exports; reference comparison and overlay player force/torque vector arrow layers (FTO-25, #11310) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/capture_rig/__main__.py) |
| Character Builder (spec-native character, presets, engine export) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/character_builder/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/character_builder.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/CharacterBuilder.tsx) |
| Grip presets and sliders (weak, neutral, strong, Palmer overlap, Woods interlock, ten-finger; rotation, palm diagonal, spacing, style) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/character_builder/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/character_appearance.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/character/GripControls.tsx) |
| Configuration setup wizard | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/config_setup_wizard/_embed_adapter.py) |
| Data Explorer (import/filter/visualize datasets) | parity | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/data_explorer.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/DataExplorer.tsx) |
| Swing dataset generation and import | parity | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/dataset.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/DatasetGenerator.tsx) |
| Golf Environment (driving range and hole scene, shots on a hole with hole presets) | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/golf_environment/gui.py) |
| Golf Simulator capability-aware controls and replay submission | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/golf_simulator/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/golf_simulator.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/GolfSimulator.tsx) |
| Launch-monitor import, interdependency analysis, monitor comparison, dispersion, and longitudinal trends | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/launch_monitor_analytics/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/launch_monitor_analytics.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/LaunchMonitorAnalytics.tsx) |
| Matched Swing Results Browser | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/matched_swing_browser/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/matched_swings.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/MatchedSwings.tsx) |
| MATLAB/Simscape model suite | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/launchers/matlab_suite_dialog.py) |
| Model Explorer (browse/select/build URDF-MJCF) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/launch_model_explorer.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/model_explorer.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/ModelExplorer.tsx) |
| Frankenstein drag-and-drop assembly with typed attachment ports | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/frankenstein_editor/assembly_panel.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/model_explorer_assembly.py) |
| Model Explorer Shot card: impact factors and ball flight beside the playback | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/playback_flight_panel.py) |
| Model Explorer results playback on the shared-appearance golfer | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/results_playback_panel.py) |
| Ball, ball flight, shot shape and aim line in live results playback | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/playback_ball_overlay.py) |
| Model Explorer Run Simulation dock | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/model_explorer/run_dock.py) |
| Momentum Visuals Controls | exempt | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/tool_contracts.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/ToolPage.tsx) |
| Motion Matching tour-average and club-only Excel matching | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/motion_matching/gui.py) |
| Native per-engine viewer video export (CLI) | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/native_viewer_export/cli.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/agent_sim_run.py) |
| Historical Player Library And Source Review | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/necromatcher/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/necromatcher.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Necromatcher.tsx) |
| Pose Studio interactive pose editing | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/pose_studio/__main__.py) |
| Putting analytics studies | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/putting_analytics_gui/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/putting_analytics.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/PuttingAnalytics.tsx) |
| Putting green simulation | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/putting_green_gui/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/putting_green.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/PuttingGreen.tsx) |
| Standalone offline putting studio (HTML client of the shared putting core) | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/putting_green_gui/_scene_builder.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/apps/putting_studio/index.html) |
| Rate of Closure Impact Explorer (swing-impact-flight-putting simulation suite) | gap | [pyqt](https://github.com/D-sorganization/Tools/blob/main/src/rate_of_closure/launch_pyqt6.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/local_server.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/ImpactExplorer.tsx) |
| Shot Pattern Analysis Workbench | exempt | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/shot_pattern_analysis/gui.py) |
| Segmental spine study execution and model asset selection | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/spine_viewer/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/spine_viewer.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/SpineViewer.tsx) |
| Segmental spine viewer (per-level load heatmaps from study receipts) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/spine_viewer/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/spine_viewer.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/SpineViewer.tsx) |
| Swing report package: choose, preview and render a swing's videos, grids and phase sheets | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/swing_report_package/gui.py) |
| Terrain and topography configuration | parity | [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/terrain.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/Terrain.tsx) |
| Training controller tool | gap | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/training_controller/__main__.py) |
| Video Analyzer (pose tracking and force/torque overlay) | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/tools/video_analyzer/gui.py) · [api](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/api/routes/video_overlays.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/pages/VideoAnalyzer.tsx) |
| Shared Segment Force Color Controls | parity | [pyqt](https://github.com/D-sorganization/UpstreamDrift/blob/main/src/shared/python/body_part_viz/force_color_controls.py) · [web](https://github.com/D-sorganization/UpstreamDrift/blob/main/ui/src/components/visualization/ForceColorControls.tsx) |

## Regeneration and Evidence

Semantic connections are declared in `src/config/capability_connections.json`
with artifact names, constraints and source evidence. Workflow labels and
instructions come from `capture_rig.workflow`; feature/launcher inventories
are consumed rather than copied. Initialize the pinned Tools submodule first.

Capability migration and baseline inventory decisions are tracked in
[ORG-01 Capability Baseline](../development/ORG01_CAPABILITY_BASELINE.md).

Run `python3 -m scripts.generate_capability_atlas --check` to check freshness.
`tests/scripts/test_capability_atlas.py` gates deterministic outputs and invalid graphs.

Standards: [C4](https://c4model.com/introduction),
[Mermaid](https://mermaid.js.org/syntax/flowchart.html).
