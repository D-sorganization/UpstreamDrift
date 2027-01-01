# PyQt6 Retirement Checklist

Generated from `src/config/pyqt6_retirement.json` and the API parity matrix by
`python3 -m scripts.generate_pyqt6_retirement_checklist`; do not edit.

- **Nothing retires by date.** A PyQt6 tool retires only on recorded evidence for
  all five criteria of [ADR-0066](../adr/0066-api-first-parity-reference.md).
- **`eligible` is not approval.** Each PyQt6 deletion is its own pull request and
  stays owner-gated per tool.
- **Limit.** The loader cannot verify that a pull request is merged; reviewers must.

## Recording Evidence

Once a pull request that proves a criterion in both clients merges, add it to `tiles`
as `"<tile>": {"<criterion>": {"tests": ["<path>"], "pull_request": <number>}}` and
regenerate. `eligible` needs all five criteria met and `route` in the web column.

## Checklist

Eligible: **0** of 58 PyQt6 tiles.

| Tile                        | Web           | Output Parity | Cancellation | Failure Flows | Artifacts and Auth | Dual Viewport | Met | Eligible |
| --------------------------- | ------------- | ------------- | ------------ | ------------- | ------------------ | ------------- | --- | -------- |
| `actuator_controls`         | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `anatomical_event_table`    | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `biomech_exercise`          | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `bunkershot3d`              | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `canonical_core_comparison` | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `canonical_core_estimation` | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `capture_rig`               | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `character_builder`         | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `chat_assistant`            | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `cross_engine_dashboard`    | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `data_processor`            | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `drake_dashboard`           | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `drake_golf`                | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `force_overlays`            | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `golf_simulation_suite`     | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `golf_simulator`            | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `grip_wrench_plots`         | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `ground_reaction_plots`     | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `impact_parameters`         | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `injury_analysis`           | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `jaxsim_dashboard`          | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `launch_monitor_analytics`  | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `matched_swing_browser`     | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `matlab_suite`              | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `model_explorer`            | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `motion_capture`            | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `motion_matching`           | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `motion_pipeline`           | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `motion_target_preview`     | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `mujoco_dashboard`          | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `mujoco_unified`            | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `myosim_suite`              | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `necromatcher`              | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `opensim_golf`              | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `pendulum_simulator`        | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `perturbation_analysis`     | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `pid_generator`             | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `pinocchio_dashboard`       | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `pinocchio_golf`            | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `pose_studio`               | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `project_map`               | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `putting_analytics`         | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `putting_green`             | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `rate_of_closure`           | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `realtime_ws`               | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `robotics_module`           | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `shadow_tracker`            | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `shot_pattern_analysis`     | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `shot_tracer`               | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `simulation_backends`       | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `spine_viewer`              | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `starting_pose_matcher`     | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `swing_objective_lab`       | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `swing_optimizer`           | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `tools_calculator_hub`      | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `unreal_integration`        | unavailable   | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `video_analyzer`            | route         | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
| `video_processor`           | native-window | unmet         | unmet        | unmet         | unmet              | unmet         | 0/5 | no       |
