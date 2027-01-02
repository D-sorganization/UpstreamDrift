# Feature Parity Matrix (PyQt6 ↔ Tauri/React)

<!-- AUTO-GENERATED — do not edit by hand. -->
<!-- Regenerate with: python -m scripts.generate_feature_parity_matrix -->

Generated from [`src/config/feature_parity.json`](../../src/config/feature_parity.json) (registry v1.0.0).
The PyQt6 desktop app is the canonical model; the web app must match
(epic #7462, registry mechanism #7445).

**Summary:** 52 parity · 18 gap · 25 exempt (12 pending decision in #7460).

| Feature | Status | PyQt6 | API | Web | Tracking |
| --- | --- | --- | --- | --- | --- |
| `analysis.analysis_tools_api`<br>Analysis Tools REST endpoints (swing metrics, biomechanics) | ✅ parity | — | `src/api/routes/analysis_tools.py` | `ui/src/pages/AnalysisTools.tsx` | — |
| `analysis.counterfactuals`<br>ZTCF/ZVCF + induced-acceleration counterfactuals | ✅ parity | `src/shared/python/biomechanics/ztcf.py` | `src/api/routes/analysis.py` | `ui/src/components/analysis/CounterfactualPanel.tsx` | — |
| `analysis.cross_engine_robustness`<br>Cross-engine robustness dashboard (perturbation/CV) | ✅ parity | `src/launchers/cross_engine_dashboard.py` | `src/api/routes/cross_engine.py` | `ui/src/pages/CrossEngineDashboard.tsx` | — |
| `analysis.grip_wrench`<br>Per-hand grip wrench on the club (weld multipliers and efc_force): overlay glyphs and force/couple plots | ✅ parity | `src/tools/grip_wrench_plots/gui.py` | `src/api/routes/analysis.py` | `ui/src/components/analysis/GripWrenchCharts.tsx` | — |
| `analysis.ground_reaction`<br>Ground reaction plots: per-foot and net force (N and body weights), vertical load share, CoP path, free moment and moment about CoM | ✅ parity | `src/tools/ground_reaction_plots/gui.py` | `src/api/routes/analysis.py` | `ui/src/components/analysis/GroundReactionCharts.tsx` | — |
| `analysis.impact_parameters`<br>Impact parameters panel (speed, attack angle, path, face, face-to-path, dynamic loft, spin loft) relative to a target line | ✅ parity | `src/tools/impact_parameters_panel/gui.py` | `src/api/routes/analysis.py` | `ui/src/components/analysis/ImpactParametersPanel.tsx` | — |
| `analysis.isp_dynamic_ribbon`<br>Dynamic ISP Ribbon, MacKenzie Force Arrows, and Live Readouts | ✅ parity | `src/shared/python/dashboard/advanced_analysis.py` | — | `ui/src/components/analysis/IspDynamicPanel.tsx` | — |
| `analysis.static_plots`<br>Static analysis plots (20+ plot types) | ✅ parity | `vendor/ud-tools/src/shared/python/plot_engine/pyqt6_widget.py` | `src/api/routes/analysis_plots.py` | `ui/src/components/analysis/PlotsSection.tsx` | — |
| `biomech.exercise_injury_dashboards`<br>Exercise + injury-risk biomechanics dashboards | ⚪ exempt | `src/launchers/exercise_dashboard.py` | — | — | Desktop biomechanics dashboards; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `biomech.physics_informed_models`<br>Physics-informed biomechanics models | 🔴 gap | — | — | — | #15150 |
| `biomechanics.anatomical_event_table`<br>Anatomical Event Table of Wrist and Forearm Terms at Swing Events | ✅ parity | `src/shared/python/ui/anatomical_event_table_widget.py` | `src/api/routes/biomechanics.py` | `ui/src/components/analysis/anatomicalEventTable/AnatomicalEventTable.tsx` | — |
| `canonical_core.workspaces`<br>Canonical-core estimation/comparison workspaces | ✅ parity | `src/tools/canonical_core/estimation.py` | — | `ui/src/pages/CanonicalCoreShell.tsx` | — |
| `chat.live_context`<br>Live app/engine context in chat | ✅ parity | `src/launchers/launcher_sidekick_sidebar.py` | `src/api/services/chat_app_context.py` | `ui/src/components/ui/ChatContextChip.tsx` | — |
| `chat.transport`<br>AI chat transport (message send/stream) | ✅ parity | `src/launchers/launcher_sidekick_sidebar.py` | `src/api/routes/chat_ws.py` | `ui/src/pages/Chat.tsx` | — |
| `club_fitting.flex_comparison`<br>Club-Fitting Flex Comparison Sheet | ⚪ exempt | — | `src/shared/python/club_fitting/flex_comparison.py` | — | Headless Python core only: the comparison sheet renders with Matplotlib Agg in club_fitting.flex_comparison, and a PyQt6 view of it is frozen by #16492. |
| `club_fitting.flex_sweep`<br>Club-Fitting Flex Sweep (Same Hand Motion, Every Flex) | ⚪ exempt | — | `src/shared/python/club_fitting/flex_sweep.py` | — | Headless Python core only: the sweep runs in club_fitting.flex_sweep and its CLI, and the Club Fitting panel is frozen by the #16492 PyQt6 feature freeze. |
| `club_fitting.shaft_report`<br>Club-Fitting Shaft Report Pages And Tables | ⚪ exempt | — | `src/shared/python/club_fitting/shaft_report.py` | — | Headless Python core only: the report pages and tables are written by club_fitting.shaft_report, and a PyQt6 viewer is frozen by #16492. |
| `dev.pose_subscriber_demo`<br>Pose subscriber developer demo | ⚪ exempt | `src/tools/pose_subscriber_demo/__main__.py` | — | — | Developer demonstration of the realtime pose pub-sub contract, not an end-user feature. |
| `diagnostics.integrations_health`<br>Diagnostics + integrations-health panel | ✅ parity | `src/launchers/integrations_health_panel.py` | `src/api/routes/diagnostics.py` | `ui/src/components/ui/DiagnosticsPanel.tsx` | — |
| `docs.document_library`<br>Document library / project map viewer | ⚪ exempt | `src/launchers/library_widget.py` | — | — | Desktop documentation browser; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `drake.gui_force_overlay`<br>Drake GUI force/torque arrows and live tension/compression shading | ✅ parity | `src/engines/physics_engines/drake/python/src/drake_force_overlay.py` | `src/api/routes/force_overlays.py` | `ui/src/components/visualization/ForceOverlay.tsx` | — |
| `engines.dashboards`<br>Per-engine interactive dashboards (Drake, JaxSim, MuJoCo, Pinocchio) | ⚪ exempt | `src/launchers/drake_dashboard.py` | — | — | Experimental desktop dashboards; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `engines.load_and_simulate`<br>Engine load/probe + basic simulation loop | ✅ parity | `src/launchers/launcher_simulation.py` | `src/api/routes/engines.py` | `ui/src/pages/Simulation.tsx` | — |
| `export.recordings_downloads`<br>Export/recording parity (HDF5/MAT/C3D/CSV/video, persisted recordings) | ✅ parity | `src/shared/python/data_io/export.py` | `src/api/routes/recordings.py` | `ui/src/components/simulation/RecordingsPanel.tsx` | — |
| `export.video_speed_variants`<br>Time-based native video export with full-, half- and quarter-speed clips and an impact slow-motion clip | ⚪ exempt | `src/tools/native_viewer_export/cli.py` | — | — | Headless CLI batch export of mp4 clips (60 fps, 1x, 0.5x and 0.25x, optional 0.1x impact window; the motion-matching video export writes the same three variants through export_video_variants) through each engine's desktop viewer; no web route renders or serves these clips, so there is no browser equivalent until one is added (GCV-14, #11720, epic #11706). |
| `external.sibling_repository_tiles`<br>Tiles that open sibling model repositories | ⚪ exempt | — | — | — | These tiles open checkouts of separate repositories (shared model repos and the Movement Optimizer provider) and have no UI of their own in this repository. |
| `flexible_shaft_default`<br>Flexible Chain Shaft Is The Golfer Model Default | ⚪ exempt | — | `src/shared/python/motion_matching/execution/spec_revisions.py` | — | Headless Python core only: the current golfer model resolves the flexible chain shaft (Stiff) in spec_revisions, and the PyQt6 Model Explorer shaft display is frozen with every widget, layout and UI PR by #16492 for six months, so no PyQt6 file may change. |
| `launcher.docker_management`<br>Docker engine management dialog | ⚪ exempt | `src/launchers/docker_manager.py` | — | — | Manages the local Docker daemon from the desktop; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `launcher.embedded_tabs_docks`<br>Embedded tool host (tabs + docks) | ⚪ exempt | `src/launchers/embedded_host.py` | — | — | Desktop windowing composition is explicitly desktop-only per ADR-0028 (React shell uses routes, not embedded Qt docks). |
| `launcher.mcp_config`<br>MCP server configuration writer/preferences | ⚪ exempt | `src/launchers/mcp_config_writer.py` | — | — | Writes local MCP configuration files for desktop AI integrations; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `launcher.min_maturity`<br>Launcher min_maturity filter | 🔴 gap | `src/launchers/launcher_orchestrator.py` | `src/api/routes/launcher.py` | — | #15150 |
| `launcher.tile_grid`<br>Launcher tile grid from shared manifest | ✅ parity | `src/launchers/embedded_tool_bootstrap.py` | `src/api/routes/launcher.py` | `ui/src/pages/Dashboard.tsx` | — |
| `launcher.tile_web_reachability`<br>Manifest tile web-reachability contract (route / native-window / unavailable) | ✅ parity | `src/launchers/embedded_tool_bootstrap.py` | `src/api/routes/launcher.py` | `ui/src/pages/Dashboard.tsx` | — |
| `lifting.five_lift_viewing`<br>Weightlifting viewing and analysis for the five lifts (squat, deadlift, bench press, snatch, clean and jerk): lift selection, barbell, hand-force and GRF overlays, plots | 🔴 gap | `src/launchers/exercise_dashboard.py` | `src/api/routes/lifting.py` | `ui/src/pages/LiftBaseline.tsx` | #11748 |
| `loop_nullspace_exploration`<br>Closed-loop null-space exploration (NSX): invariants, envelopes, hand split and diagnostics from one plot model, with a registry preset selector | ✅ parity | `src/tools/grip_wrench_plots/window.py` | `src/api/routes/analysis_loop_nullspace.py` | `ui/src/components/analysis/LoopNullSpacePanel.tsx` | — |
| `loop_nullspace_variability`<br>Closed-loop null-space variability and consistency (NSX-100): kernel heatmap, variance budget, strategy Pareto and face dispersion from the plot model 2.0.0 sensitivity panels, with disturbance, mechanism, strategy, outcome-priority and engine controls | ✅ parity | `src/tools/grip_wrench_plots/variability_tab.py` | `src/api/routes/analysis_loop_nullspace.py` | `ui/src/components/analysis/loopNullSpace/VariabilityView.tsx` | — |
| `matching.tour_matching_viewer`<br>Tour matching viewer | 🔴 gap | `src/tools/tour_matching_viewer/__main__.py` | — | — | #15150 |
| `mocap.breadth`<br>Motion-capture breadth (C3D upload/playback, OpenPose source) | ✅ parity | `src/tools/freemocap_sidecar/run_freemocap.py` | `src/api/routes/motion_capture.py` | `ui/src/pages/MotionCapture.tsx` | — |
| `mocap.format_converter`<br>Motion Capture Converter Panel | 🔴 gap | `src/tools/motion_capture_converter/gui.py` | — | — | #17893 |
| `motion_matching.kinetic_match`<br>Kinetic match: forces and torques for a kinematic best match (CLI, REST, MCP, Model Explorer) | 🔴 gap | `src/tools/model_explorer/kinetic_match_dialog.py` | `src/api/routes/agent_sim_run.py` | — | #15150 |
| `mujoco.force_overlays`<br>MuJoCo GUI force/torque overlays drawn through the shared glyph renderers (native viewer and MeshCat) | ✅ parity | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_rendering_mixin.py` | `src/api/routes/force_overlays.py` | `ui/src/components/visualization/ForceOverlay.tsx` | — |
| `onboarding.about_version`<br>About/version info + onboarding | ✅ parity | `src/launchers/about_dialog.py` | `src/api/routes/about.py` | `ui/src/components/ui/AboutModal.tsx` | — |
| `opencap.session_import`<br>OpenCap session import action and OpenSim engine handoff | ✅ parity | `src/engines/physics_engines/opensim/python/opencap_import_action.py` | `src/api/routes/opencap.py` | `ui/src/components/opencap/OpenCapImportModal.tsx` | — |
| `optimization.swing_optimizer`<br>Swing Optimizer (trajectory optimization GUI) | ⚪ exempt | `src/shared/python/optimization/swing_optimizer.py` | — | — | Desktop optimization GUI; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `platform.aip_protocol`<br>AI Protocol (AIP) structured method dispatch | ✅ parity | — | `src/api/routes/aip.py` | — | — |
| `prediction_validation.headless_surface`<br>Measured Prediction Loop Headless Surface (Receipts and Sweeps) | ⚪ exempt | — | `src/sim_run/predict_command.py` | — | Headless core only: prediction receipts, sweeps, the synthetic self-check and pre-registration status and the paired study run in prediction_validation and its ud-sim predict commands, and a PyQt6 view of them is frozen by the #16492 PyQt6 feature freeze. |
| `render.body_appearance`<br>Golfer body appearance with a visible head, face and neck in every engine render | ✅ parity | `src/shared/python/model_appearance/head.py` | — | `ui/src/components/visualization/HeadModel.tsx` | — |
| `render.club_head_and_ball`<br>Realistic Club Head And Ball Rendering | ✅ parity | `src/shared/python/model_appearance/club_head_mesh.py` | — | `ui/src/components/visualization/ClubHead.tsx` | — |
| `reporting.swing_report_dialog`<br>Swing Report Full/Custom Plot Selection and Package Export | ✅ parity | `src/shared/python/ui/swing_report_dialog.py` | `src/api/routes/swing_report.py` | `ui/src/components/analysis/swingReport/SwingReportDialog.tsx` | — |
| `settings.desktop_only_tabs`<br>Desktop-only settings tabs (MCP Servers, Processes, Startup/Docker, Layout, Performance) | ⚪ exempt | `src/launchers/settings_dialog.py` | — | — | Desktop-process management (MCP server processes, Docker startup, window layout, app zoom of native widgets) has no browser equivalent; awaiting the desktop-only exemption decision in issue #7460. — **pending decision (#7460)** |
| `settings.preferences`<br>Settings/preferences surface + persistence | ✅ parity | `src/launchers/settings_dialog.py` | `src/api/routes/settings.py` | `ui/src/pages/Settings.tsx` | — |
| `sidekick.chat_panel`<br>Sidekick chat assistant panel | ✅ parity | `src/shared/python/ai/gui/assistant_panel.py` | `src/api/routes/chat_ws.py` | `ui/src/components/ui/ChatPanel.tsx` | — |
| `sidekick.terminal_repl_jupyter_skills`<br>Sidekick OS terminal / REPL / Jupyter / skills | ⚪ exempt | `src/launchers/launcher_sidekick_sidebar.py` | — | — | Desktop-native OS integration (terminal/REPL/Jupyter/skills) per ADR-0028; final disposition pending #7460. — **pending decision (#7460)** |
| `simulation.ball_flight_simulator`<br>Ball Flight Simulator tool | ✅ parity | `src/tools/ball_flight_gui/gui.py` | `src/api/routes/ball_flight.py` | `ui/src/pages/BallFlight.tsx` | — |
| `simulation.controls_wiring`<br>Web SimulationControls wiring (camera presets, recording toggle, trajectory export, force overlays, actuator controls) | ✅ parity | `src/launchers/launcher_simulation.py` | `src/api/routes/force_overlays.py` | `ui/src/components/simulation/SimulationControls.tsx` | #7452 |
| `simulation.golf_suite_batch`<br>Golf Simulation Suite (parameter sweeps, batch runs) | ⚪ exempt | `src/tools/golf_simulation_suite/__main__.py` | — | — | Desktop batch-simulation GUI; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `simulation.realtime_ws_stream`<br>Live simulation data over WebSocket pub-sub | ✅ parity | `src/launchers/launcher_simulation.py` | `src/api/routes/simulation_ws.py` | `ui/src/pages/Simulation.tsx` | — |
| `simulation.shot_tracer`<br>Shot Tracer / ball-flight visualization | ✅ parity | `src/launchers/_shot_tracer_gui.py` | `src/api/routes/ball_flight.py` | `ui/src/pages/BallFlight.tsx` | — |
| `simulation.swing_flight_pipeline`<br>Swing-to-flight pipeline tool | 🔴 gap | `src/tools/swing_flight_pipeline/gui.py` | — | — | #15150 |
| `simulation.swing_objective_lab`<br>Swing Objective Lab — mechanism-vs-outcome downswing comparison | ✅ parity | `src/launchers/adapters/swing_objective_lab_embed.py` | `src/api/routes/swing_objectives.py` | `ui/src/pages/SwingObjectiveLab.tsx` | — |
| `tools.bunkershot3d_workbench`<br>BunkerShot3D designer workbench (W2 sole parameters, W3 sand condition, F0 dynamic-RFT shot, W7 metrics, playability window, bounce utilisation, animated sole load field, 3-D shot animation through the ADR-0027 viewport, linked scalar traces with a validity band, F1 sand-field cross-sections, A/B comparison, validity verdict) | 🔴 gap | `src/tools/bunker_shot_gui/gui.py` | `src/api/routes/bunker_workbench.py` | `ui/src/pages/BunkerWorkbench.tsx` | #12536 |
| `tools.capture_rig`<br>Capture Rig camera controller with the live view as the central pane and every control in a movable dock (step rail with the next action, settings tabs, action grid, log drawer) with saved layouts, themed header with status strip and workflow-grouped actions that reflow to fit a narrow pane, transport-style recorder (countdown, presets, REC readout, live view during the take), overlay player, camera-subset matching (variants), model-on-video overlays, provenance viewer and manual point annotation/editing; layout model with named layout presets, an interactive layout editor, live preview and playback composited through the chosen multiview layout, and composite multiview video export; non-destructive swing trim/crop and separate video export, visible capture library with durable swing notes, import/open/edit, archive/restore and storage management; saved coaching lines/arrows/circles/ellipses/rectangles with selection, resize, undo/redo, frame visibility and annotated still/video exports; reference comparison and overlay player force/torque vector arrow layers (FTO-25, #11310) | ⚪ exempt | `src/tools/capture_rig/__main__.py` | — | — | Drives local USB cameras through ffmpeg/DirectShow and reads multi-gigabyte recordings from disk (#9619); variants, overlays, provenance and annotation (#9790, #9791) and the multiview layout model/presets/editor and the layout-composited live preview and playback (#9810, #9811, #9812, #9813, #9814) run on the same local session trees; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `tools.character_builder`<br>Character Builder (spec-native character, presets, engine export) | ✅ parity | `src/tools/character_builder/gui.py` | `src/api/routes/character_builder.py` | `ui/src/pages/CharacterBuilder.tsx` | — |
| `tools.character_builder_grip`<br>Grip presets and sliders (weak, neutral, strong, Palmer overlap, Woods interlock, ten-finger; rotation, palm diagonal, spacing, style) | ✅ parity | `src/tools/character_builder/gui.py` | `src/api/routes/character_appearance.py` | `ui/src/components/character/GripControls.tsx` | — |
| `tools.config_setup_wizard`<br>Configuration setup wizard | ⚪ exempt | `src/tools/config_setup_wizard/_embed_adapter.py` | — | — | Writes the local desktop configuration of this workstation; a browser session has no equivalent of that setup. |
| `tools.data_explorer`<br>Data Explorer (import/filter/visualize datasets) | ✅ parity | — | `src/api/routes/data_explorer.py` | `ui/src/pages/DataExplorer.tsx` | — |
| `tools.dataset_generator`<br>Swing dataset generation and import | ✅ parity | — | `src/api/routes/dataset.py` | `ui/src/pages/DatasetGenerator.tsx` | — |
| `tools.golf_environment`<br>Golf Environment (driving range and hole scene, shots on a hole with hole presets) | 🔴 gap | `src/tools/golf_environment/gui.py` | — | — | #15150 |
| `tools.golf_simulator`<br>Golf Simulator capability-aware controls and replay submission | ✅ parity | `src/tools/golf_simulator/gui.py` | `src/api/routes/golf_simulator.py` | `ui/src/pages/GolfSimulator.tsx` | — |
| `tools.launch_monitor_analytics`<br>Launch-monitor import, interdependency analysis, monitor comparison, dispersion, and longitudinal trends | ✅ parity | `src/tools/launch_monitor_analytics/gui.py` | `src/api/routes/launch_monitor_analytics.py` | `ui/src/pages/LaunchMonitorAnalytics.tsx` | — |
| `tools.matched_swing_browser`<br>Matched Swing Results Browser | ✅ parity | `src/tools/matched_swing_browser/gui.py` | `src/api/routes/matched_swings.py` | `ui/src/pages/MatchedSwings.tsx` | — |
| `tools.matlab_suite`<br>MATLAB/Simscape model suite | ⚪ exempt | `src/launchers/matlab_suite_dialog.py` | — | — | Requires a local MATLAB installation; desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `tools.model_explorer`<br>Model Explorer (browse/select/build URDF-MJCF) | ✅ parity | `src/tools/model_explorer/launch_model_explorer.py` | `src/api/routes/model_explorer.py` | `ui/src/pages/ModelExplorer.tsx` | — |
| `tools.model_explorer.frankenstein_assembly`<br>Frankenstein drag-and-drop assembly with typed attachment ports | 🔴 gap | `src/tools/model_explorer/frankenstein_editor/assembly_panel.py` | `src/api/routes/model_explorer_assembly.py` | — | #11651 |
| `tools.model_explorer.playback_shot_card`<br>Model Explorer Shot card: impact factors and ball flight beside the playback | 🔴 gap | `src/tools/model_explorer/playback_flight_panel.py` | — | — | #12878 |
| `tools.model_explorer.results_playback`<br>Model Explorer results playback on the shared-appearance golfer | 🔴 gap | `src/tools/model_explorer/results_playback_panel.py` | — | — | #12878 |
| `tools.model_explorer.results_playback_ball`<br>Ball, ball flight, shot shape and aim line in live results playback | 🔴 gap | `src/tools/model_explorer/playback_ball_overlay.py` | — | — | #15150 |
| `tools.model_explorer.run_simulation_dock`<br>Model Explorer Run Simulation dock | 🔴 gap | `src/tools/model_explorer/run_dock.py` | — | — | #15150 |
| `tools.momentum_visuals`<br>Momentum Visuals Controls | ⚪ exempt | — | `src/api/routes/tool_contracts.py` | `ui/src/pages/ToolPage.tsx` | Headless tool contract served to the web page, API, MCP and command line (#18496, #18508); the PyQt6 widget freeze (ADR-0066) means there is no desktop widget. |
| `tools.motion_matching`<br>Motion Matching tour-average and club-only Excel matching | ✅ parity | `src/tools/motion_matching/gui.py` | — | — | — |
| `tools.native_viewer_export`<br>Native per-engine viewer video export (CLI) | 🔴 gap | `src/tools/native_viewer_export/cli.py` | `src/api/routes/agent_sim_run.py` | — | #15150 |
| `tools.necromatcher`<br>Historical Player Library And Source Review | ✅ parity | `src/tools/necromatcher/gui.py` | `src/api/routes/necromatcher.py` | `ui/src/pages/Necromatcher.tsx` | — |
| `tools.pose_editing`<br>Pose Studio interactive pose editing | ⚪ exempt | `src/tools/pose_studio/__main__.py` | — | — | Interactive 3D pose editing and shared scene-bound native reference points/planes (#9942); desktop-only candidate pending #7460. — **pending decision (#7460)** |
| `tools.putting_analytics`<br>Putting analytics studies | ✅ parity | `src/tools/putting_analytics_gui/gui.py` | `src/api/routes/putting_analytics.py` | `ui/src/pages/PuttingAnalytics.tsx` | — |
| `tools.putting_green`<br>Putting green simulation | ✅ parity | `src/tools/putting_green_gui/gui.py` | `src/api/routes/putting_green.py` | `ui/src/pages/PuttingGreen.tsx` | — |
| `tools.putting_studio`<br>Standalone offline putting studio (HTML client of the shared putting core) | ⚪ exempt | `src/tools/putting_green_gui/_scene_builder.py` | — | `src/apps/putting_studio/index.html` | Standalone offline HTML research studio (epic #14141, #14200). The studio's 3D vector grip/torque explorer, scenario table, and dispersion views are exploratory web-first visualizers exempt from PyQt6 porting; conversely, interactive green-mesh authoring belongs exclusively to the desktop PyQt6 tool. The JS physics copy is retained under the recorded SUNSET.md evaluation (Pyodide/WASM bundle exceeds the 1 MB offline budget by 10x) and is strictly drift-gated by shared reference fixtures. |
| `tools.rate_of_closure`<br>Rate of Closure Impact Explorer (swing-impact-flight-putting simulation suite) | 🔴 gap | `vendor/ud-tools/src/rate_of_closure/launch_pyqt6.py` | `src/api/local_server.py` | `ui/src/pages/ImpactExplorer.tsx` | #11987 |
| `tools.shot_pattern_analysis`<br>Shot Pattern Analysis Workbench | ⚪ exempt | `src/tools/shot_pattern_analysis/gui.py` | — | — | The current product surface is a local PyQt6 launcher and headless CLI for deterministic physics simulation and local CSV, JSON, and PNG exports. There is no API route or React page, so browser parity is not claimed. |
| `tools.spine_study`<br>Segmental spine study execution and model asset selection | ✅ parity | `src/tools/spine_viewer/gui.py` | `src/api/routes/spine_viewer.py` | `ui/src/pages/SpineViewer.tsx` | — |
| `tools.spine_viewer`<br>Segmental spine viewer (per-level load heatmaps from study receipts) | ✅ parity | `src/tools/spine_viewer/gui.py` | `src/api/routes/spine_viewer.py` | `ui/src/pages/SpineViewer.tsx` | — |
| `tools.swing_report_package`<br>Swing report package: choose, preview and render a swing's videos, grids and phase sheets | 🔴 gap | `src/tools/swing_report_package/gui.py` | — | — | #15725 |
| `tools.terrain_engine`<br>Terrain and topography configuration | ✅ parity | — | `src/api/routes/terrain.py` | `ui/src/pages/Terrain.tsx` | — |
| `tools.training_controller`<br>Training controller tool | 🔴 gap | `src/tools/training_controller/__main__.py` | — | — | #15150 |
| `tools.video_analyzer`<br>Video Analyzer (pose tracking and force/torque overlay) | ✅ parity | `src/tools/video_analyzer/gui.py` | `src/api/routes/video_overlays.py` | `ui/src/pages/VideoAnalyzer.tsx` | — |
| `visualization.force_color_controls`<br>Shared Segment Force Color Controls | ✅ parity | `src/shared/python/body_part_viz/force_color_controls.py` | — | `ui/src/components/visualization/ForceColorControls.tsx` | — |

## Launcher Tile Coverage

Tiles from `src/config/launcher_manifest.json` mapped to registry entries:

| Tile id | Feature |
| --- | --- |
| `actuator_controls` | `simulation.controls_wiring` |
| `aip` | `platform.aip_protocol` |
| `analysis_tools_api` | `analysis.analysis_tools_api` |
| `anatomical_event_table` | `biomechanics.anatomical_event_table` |
| `ball_flight_simulator` | `simulation.ball_flight_simulator` |
| `biomech_exercise` | `biomech.exercise_injury_dashboards` |
| `biomech_gait` | `biomech.exercise_injury_dashboards` |
| `biomech_sit_to_stand` | `biomech.exercise_injury_dashboards` |
| `bunkershot3d` | `tools.bunkershot3d_workbench` |
| `c3d_viewer` | `mocap.breadth` |
| `canonical_core_comparison` | `canonical_core.workspaces` |
| `canonical_core_estimation` | `canonical_core.workspaces` |
| `capture_rig` | `tools.capture_rig` |
| `character_builder` | `tools.character_builder` |
| `chat_assistant` | `chat.transport` |
| `config_setup_wizard` | `tools.config_setup_wizard` |
| `cross_engine_dashboard` | `analysis.cross_engine_robustness` |
| `data_explorer` | `tools.data_explorer` |
| `data_processor` | `launcher.tile_web_reachability` |
| `dataset_generator` | `tools.dataset_generator` |
| `drake_dashboard` | `engines.dashboards` |
| `drake_golf` | `engines.load_and_simulate` |
| `drake_models_shared` | `external.sibling_repository_tiles` |
| `force_overlays` | `simulation.controls_wiring` |
| `golf_environment` | `tools.golf_environment` |
| `golf_simulation_suite` | `simulation.golf_suite_batch` |
| `golf_simulator` | `tools.golf_simulator` |
| `grip_wrench_plots` | `analysis.grip_wrench` |
| `ground_reaction_plots` | `analysis.ground_reaction` |
| `impact_parameters` | `analysis.impact_parameters` |
| `injury_analysis` | `biomech.exercise_injury_dashboards` |
| `jaxsim_dashboard` | `engines.dashboards` |
| `launch_monitor_analytics` | `tools.launch_monitor_analytics` |
| `library_tool` | `docs.document_library` |
| `matched_swing_browser` | `tools.matched_swing_browser` |
| `matlab_suite` | `tools.matlab_suite` |
| `mediapipe_analysis` | `mocap.breadth` |
| `model_explorer` | `tools.model_explorer` |
| `momentum_visuals` | `tools.momentum_visuals` |
| `motion_capture` | `mocap.breadth` |
| `motion_matching` | `tools.motion_matching` |
| `motion_pipeline` | `mocap.breadth` |
| `motion_target_preview` | `mocap.breadth` |
| `movement_optimizer` | `external.sibling_repository_tiles` |
| `mujoco_dashboard` | `engines.dashboards` |
| `mujoco_models_shared` | `external.sibling_repository_tiles` |
| `mujoco_unified` | `engines.load_and_simulate` |
| `myosim_suite` | `engines.load_and_simulate` |
| `necromatcher` | `tools.necromatcher` |
| `openpose_analysis` | `mocap.breadth` |
| `opensim_golf` | `engines.load_and_simulate` |
| `opensim_models_shared` | `external.sibling_repository_tiles` |
| `pendulum_simulator` | `engines.load_and_simulate` |
| `perturbation_analysis` | `analysis.cross_engine_robustness` |
| `pid_generator` | `launcher.tile_web_reachability` |
| `pinn_hybrid` | `biomech.physics_informed_models` |
| `pinn_pure_rigid` | `biomech.physics_informed_models` |
| `pinocchio_dashboard` | `engines.dashboards` |
| `pinocchio_golf` | `engines.load_and_simulate` |
| `pinocchio_models_shared` | `external.sibling_repository_tiles` |
| `pose_studio` | `tools.pose_editing` |
| `pose_subscriber_demo` | `dev.pose_subscriber_demo` |
| `project_map` | `docs.document_library` |
| `putting_analytics` | `tools.putting_analytics` |
| `putting_green` | `tools.putting_green` |
| `putting_green_gui` | `tools.putting_green` |
| `rate_of_closure` | `tools.rate_of_closure` |
| `realtime_ws` | `simulation.realtime_ws_stream` |
| `robotics_module` | `launcher.tile_web_reachability` |
| `shadow_tracker` | `mocap.breadth` |
| `shot_pattern_analysis` | `tools.shot_pattern_analysis` |
| `shot_tracer` | `simulation.shot_tracer` |
| `sidekick` | `sidekick.chat_panel` |
| `simulation_backends` | `analysis.counterfactuals` |
| `spine_viewer` | `tools.spine_viewer` |
| `starting_pose_matcher` | `mocap.breadth` |
| `swing_flight_pipeline` | `simulation.swing_flight_pipeline` |
| `swing_objective_lab` | `simulation.swing_objective_lab` |
| `swing_optimizer` | `optimization.swing_optimizer` |
| `swing_report_package` | `tools.swing_report_package` |
| `terrain_engine` | `tools.terrain_engine` |
| `tools_calculator_hub` | `launcher.tile_web_reachability` |
| `tour_matching_viewer` | `matching.tour_matching_viewer` |
| `training_controller` | `tools.training_controller` |
| `unreal_integration` | `launcher.tile_web_reachability` |
| `video_analyzer` | `tools.video_analyzer` |
| `video_processor` | `launcher.tile_web_reachability` |
