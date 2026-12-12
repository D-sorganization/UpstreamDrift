# Capability Baseline Inventory: Analysis (Part 2/3)

<!-- Generated: python -m scripts.generate_capability_baseline -->

Part of the [ORG-01 baseline index](../ORG01_CAPABILITY_BASELINE.md).

| ID | Name | Entity Kind | Primary Workspace | Secondary Links | Authority | Lifecycle | Evidence | Acceptance Owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `launch_monitor_model` | Tools Package: launch_monitor_model | `library` | `analysis` | `simulation` | `core` | 🟣 intentionally_headless | `src/tools/launch_monitor_model/__init__.py` | `tests/config/test_registry_exclusions.py` |
| `lifting.five_lift_viewing` | Weightlifting viewing and analysis for the five lifts | `feature` | `analysis` | — | `core` | 🔵 planned | `src/launchers/exercise_dashboard.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `loop_nullspace_exploration` | Closed-loop null-space exploration (NSX) tabs rendered from the plot model | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/grip_wrench_plots/window.py` | `tests/unit/tools/grip_wrench_plots/test_nsx_tabs.py` |
| `loop_nullspace_variability` | Closed-loop null-space variability and consistency (NSX-100) panels rendered from the plot model | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/grip_wrench_plots/variability_tab.py` | `tests/unit/tools/grip_wrench_plots/test_variability_tab.py` |
| `matched_swing_browser` | Matched Swing Results Browser | `tile` | `analysis` | `simulation`, `capture` | `core` | 🟢 active_feature | `src/tools/matched_swing_browser/gui.py` | `tests/config/test_launcher_registry_parity.py` |
| `matching.tour_matching_viewer` | Tour matching viewer | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/tour_matching_viewer/__main__.py` | `tests/tools/tour_matching_viewer/test_best_candidate_viewer.py` |
| `model_explorer` | Model Explorer | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/model_explorer/main_window.py` | `tests/config/test_launcher_registry_parity.py` |
| `motion_matching.kinetic_match` | Kinetic match: joint torques for a matched swing from the CLI, REST route and MCP tool | `feature` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/shared/python/motion_matching/kinetic_match.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `perturbation_analysis` | Perturbation Analysis | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `putting_analytics` | Putting Analytics | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/putting_analytics_gui/__main__.py` | `tests/config/test_launcher_registry_parity.py` |
| `rate_of_closure` | Rate of Closure Impact Explorer | `tile` | `analysis` | — | `tools` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `render.body_appearance` | Golfer body appearance with a visible head, face and neck in every engine render | `feature` | `analysis` | — | `core` | 🔵 planned | `src/shared/python/model_appearance/head.py` | `tests/unit/model_appearance/test_head_model.py` |
| `render.club_head_and_ball` | Realistic Club Head And Ball Rendering | `feature` | `analysis` | — | `core` | 🔵 planned | `src/shared/python/model_appearance/club_head_mesh.py` | `tests/unit/model_appearance/test_club_head_mesh.py` |
| `reporting.swing_report_dialog` | Swing Report Full/Custom plot selection and package export | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/api/routes/swing_report.py` | `tests/unit/api/test_routes_swing_report.py` |
| `shot_pattern_analysis` | Shot Pattern Analysis | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/shot_pattern_analysis/__main__.py` | `tests/config/test_launcher_registry_parity.py` |
| `shot_tracer` | Shot Tracer | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/launchers/_shot_tracer_gui.py` | `tests/config/test_launcher_registry_parity.py` |
| `simulation.shot_tracer` | Shot Tracer / ball-flight visualization | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/launchers/_shot_tracer_gui.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `spine_viewer` | Spine Viewer | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/spine_viewer/gui.py` | `tests/tools/spine_viewer/test_gui.py` |
| `swing_report_package` | Tools Package: swing_report_package | `cli_tool` | `analysis` | `simulation` | `core` | 🟣 intentionally_headless | `src/tools/swing_report_package/__init__.py` | `tests/config/test_registry_exclusions.py` |
| `tools.data_explorer` | Data Explorer (import/filter/visualize datasets) | `feature` | `analysis` | — | `core` | 🔵 planned | `src/api/routes/data_explorer.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `tools.launch_monitor_analytics` | Launch-monitor import, interdependency analysis, monitor comparison, dispersion, and longitudinal trends | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/launch_monitor_analytics/gui.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `tools.matched_swing_browser` | Matched Swing Results Browser (browse and filter matched swing execution receipts) | `feature` | `analysis` | `simulation`, `capture` | `core` | 🟢 active_feature | `src/tools/matched_swing_browser/gui.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `tools.model_explorer` | Model Explorer (browse/select/build URDF-MJCF) | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/launch_model_explorer.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `tools.model_explorer.frankenstein_assembly` | Frankenstein drag-and-drop assembly with typed attachment ports | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/frankenstein_editor/assembly_panel.py` | `tests/unit/tools/model_explorer/test_assembly_panel_gui.py` |
| `tools.model_explorer.playback_shot_card` | Model Explorer Shot card: impact factors and ball flight beside the playback | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/playback_flight_panel.py` | `tests/ui/explorer/test_playback_flight_card.py` |
