# Capability Baseline Inventory: Analysis (Part 3/3)

<!-- Generated: python -m scripts.generate_capability_baseline -->

Part of the [ORG-01 baseline index](../ORG01_CAPABILITY_BASELINE.md).

| ID | Name | Entity Kind | Primary Workspace | Secondary Links | Authority | Lifecycle | Evidence | Acceptance Owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tools.model_explorer.playback_shot_card` | Model Explorer Shot card: impact factors and ball flight beside the playback | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/playback_flight_panel.py` | `tests/ui/explorer/test_playback_flight_card.py` |
| `tools.model_explorer.results_playback` | Model Explorer results playback on the shared-appearance golfer | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/results_playback_panel.py` | `tests/ui/explorer/test_results_playback_panel.py` |
| `tools.model_explorer.results_playback_ball` | Ball, ball flight, shot shape and aim line in live results playback | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/playback_ball_overlay.py` | `tests/ui/explorer/test_playback_ball_controls.py` |
| `tools.model_explorer.run_simulation_dock` | Model Explorer Run Simulation dock | `feature` | `analysis` | — | `core` | 🔵 planned | `src/tools/model_explorer/run_dock.py` | `tests/ui/explorer/test_run_dock.py` |
| `tools.putting_analytics` | Putting analytics studies | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/putting_analytics_gui/gui.py` | `tests/config/feature_parity/test_registry.py` |
| `tools.shot_pattern_analysis` | Shot Pattern Analysis Workbench | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/shot_pattern_analysis/gui.py` | `tests/config/test_feature_parity_registry.py` |
| `tools.spine_study` | Segmental spine study execution and model asset selection | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/api/routes/spine_viewer.py` | `tests/api/test_spine_viewer_route.py` |
| `tools.spine_viewer` | Segmental spine viewer | `feature` | `analysis` | — | `core` | 🟢 active_feature | `src/tools/spine_viewer/gui.py` | `tests/tools/spine_viewer/test_core.py` |
| `tools.swing_report_package` | Swing report package: one command regenerates a swing's videos, grids and phase sheets (CLI) | `feature` | `analysis` | `simulation` | `core` | 🟢 active_feature | `src/tools/swing_report_package/cli.py` | `tests/config/feature_parity/test_feature_parity_registry.py` |
| `tools_calculator_hub` | Tools Calculator Suite (Data Processor Entry) | `cli_tool` | `analysis` | — | `tools` | 🟢 active_feature | `src/config/models.yaml` | `tests/config/test_launcher_registry_parity.py` |
| `tools_video_analyzer` | Tools Package: video_analyzer | `library` | `analysis` | `simulation` | `core` | 🟣 intentionally_headless | `src/tools/video_analyzer/__init__.py` | `tests/config/test_registry_exclusions.py` |
