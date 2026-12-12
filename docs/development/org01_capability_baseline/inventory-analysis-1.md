# Capability Baseline Inventory: Analysis (Part 1/3)

<!-- Generated: python -m scripts.generate_capability_baseline -->

Part of the [ORG-01 baseline index](../ORG01_CAPABILITY_BASELINE.md).

| ID | Name | Entity Kind | Primary Workspace | Secondary Links | Authority | Lifecycle | Evidence | Acceptance Owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `analysis.analysis_tools_api` | Analysis Tools REST endpoints (swing metrics, biomechanics) | `feature` | `analysis` | — | `core` | 🔵 planned | `src/api/routes/analysis_tools.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `analysis.counterfactuals` | ZTCF/ZVCF + induced-acceleration counterfactuals | `feature` | `analysis` | — | `core` | 🔵 planned | `src/shared/python/biomechanics/ztcf.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `analysis.cross_engine_robustness` | Cross-engine robustness dashboard (perturbation/CV) | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/launchers/cross_engine_dashboard.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `analysis.grip_wrench` | Per-hand grip wrench on the club emitted as GRIP overlay frames | `feature` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/grip_wrench_plots/gui.py` | `tests/unit/grip_overlay/test_grip_glyphs.py` |
| `analysis.ground_reaction` | Ground reaction plots per foot and net | `feature` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/ground_reaction_plots/gui.py` | `tests/unit/biomechanics/test_ground_reaction_plot_model.py` |
| `analysis.impact_parameters` | Impact parameters panel (target-relative launch-monitor card) | `feature` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/impact_parameters_panel/gui.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `analysis.isp_dynamic_ribbon` | Dynamic ISP Ribbon, MacKenzie Force Arrows, and Live Readouts | `feature` | `analysis` | — | `core` | 🟢 active_feature | `ui/src/components/analysis/IspDynamicPanel.tsx` | `ui/src/pages/AnalysisTools.isp.test.tsx` |
| `analysis.static_plots` | Static analysis plots (20+ plot types) | `feature` | `analysis` | — | `core` | 🟢 active_feature | `vendor/ud-tools/src/shared/python/plot_engine/pyqt6_widget.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `analysis_tools_api` | Analysis Tools | `service` | `analysis` | — | `tools` | 🟢 active_feature | `src/api/routes/analysis_tools.py` | `tests/config/test_launcher_registry_parity.py` |
| `anatomical_event_table` | Anatomical Event Table | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/anatomical_event_table/gui.py` | `tests/tools/anatomical_event_table/test_anatomical_event_table_tool.py` |
| `biomech.exercise_injury_dashboards` | Exercise + injury-risk biomechanics dashboards | `feature` | `analysis` | — | `core` | ⚪ exempt | `src/launchers/exercise_dashboard.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `biomech.physics_informed_models` | Physics-informed biomechanics models | `feature` | `analysis` | — | `core` | 🟠 confirmed_prototype | `src/config/models.yaml` | `tests/config/feature_parity/test_registry.py` |
| `biomechanics.anatomical_event_table` | Anatomical Event Table of Wrist and Forearm Terms at Swing Events | `feature` | `analysis` | — | `core` | 🔵 planned | `src/shared/python/ui/anatomical_event_table_widget.py` | `tests/unit/anatomical_angles/test_event_table_view.py` |
| `club_fitting.flex_comparison` | Club Fitting Flex Comparison | `feature` | `analysis` | — | `core` | 🟣 intentionally_headless | `src/shared/python/club_fitting/flex_comparison.py` | `tests/config/feature_parity/test_club_fitting_freeze_15684.py` |
| `club_fitting.flex_sweep` | Club Fitting Flex Sweep | `feature` | `analysis` | — | `core` | 🟣 intentionally_headless | `src/shared/python/club_fitting/flex_sweep.py` | `tests/config/feature_parity/test_club_fitting_freeze_15684.py` |
| `club_fitting.shaft_report` | Club Fitting Shaft Report | `feature` | `analysis` | — | `core` | 🟣 intentionally_headless | `src/shared/python/club_fitting/shaft_report.py` | `tests/config/feature_parity/test_club_fitting_freeze_15684.py` |
| `data_explorer` | Data Explorer | `tile` | `analysis` | — | `tools` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `data_processor` | Data Processor | `tile` | `analysis` | — | `tools` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `flexible_shaft_default` | Flexible Chain Shaft Default | `feature` | `analysis` | — | `core` | 🟣 intentionally_headless | `src/shared/python/motion_matching/execution/spec_revisions.py` | `tests/config/feature_parity/test_club_fitting_freeze_15684.py` |
| `force_overlays` | Force Overlays | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `grip_wrench_plots` | Grip Wrench Plots | `tile` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/grip_wrench_plots/gui.py` | `tests/config/test_launcher_registry_parity.py` |
| `ground_reaction_plots` | Ground Reaction Plots | `tile` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/ground_reaction_plots/gui.py` | `tests/config/test_launcher_registry_parity.py` |
| `impact_parameters` | Impact Parameters | `tile` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/impact_parameters_panel/gui.py` | `tests/config/test_launcher_registry_parity.py` |
| `injury_analysis` | Injury Risk Analysis | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/shared/python/injury/injury_risk.py` | `tests/config/test_launcher_registry_parity.py` |
| `launch_monitor_analytics` | Launch Monitor Analytics | `tile` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/launch_monitor_analytics/__main__.py` | `tests/config/test_launcher_registry_parity.py` |
