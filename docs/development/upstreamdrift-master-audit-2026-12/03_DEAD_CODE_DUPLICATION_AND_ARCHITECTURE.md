# Dead Code, Duplication, and Architecture

Audited commit: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. `origin/main` fetched and equals HEAD. All source citations in this dossier refer to this SHA. Audit date: 2026-12-01 (America/Los_Angeles).

Status: evidence pass complete; native-engine and global CI artifact limitations are recorded below and in dossier 05. Static evidence is not native-runtime qualification; absent SDK results are **unverified in container**. No production code, PRs, or GitHub issues changed.

## Exact Duplicate Source Files

SHA-256 byte-equivalent Python files, excluding files shorter than 15 lines. Line counts include comments and blanks. Duplication is confirmed; whether to merge depends on public import and vendoring ownership.

| Exact File Pair / Group | Lines per File | Scope |
|---|---|---|
| `src/engines/Simscape_Multibody_Models/2D_Golf_Model/tools/code_quality_check.py:1`; `src/engines/Simscape_Multibody_Models/3D_Golf_Model/tools/code_quality_check.py:1`; `src/engines/physics_engines/drake/tools/code_quality_check.py:1`; `src/engines/physics_engines/mujoco/tools/code_quality_check.py:1`; `src/engines/physics_engines/pinocchio/tools/code_quality_check.py:1` | 17 | Exact source duplication; review ownership before deletion |
## Exact Function Clones

Identical AST including symbol names and docstrings, ≥20 source lines; locations and spans retained. Candidates are not automatically defects (protocol implementations and independent generated fixtures can be intentional).

| Function | Exact Locations | Source Spans |
|---|---|---|
| `_update_numeric_contracts` | `scripts/research/proximal_distal_energy/register_bounded_event_reachability_claims.py:252`; `scripts/research/proximal_distal_energy/register_event_topology_robustness_claims.py:314`; `scripts/research/proximal_distal_energy/register_phase_event_stability_claims.py:264`; `scripts/research/proximal_distal_energy/register_trajectory_control_authority_claims.py:247` | 20, 20, 20, 20 |
| `_filter_joints` | `src/engines/physics_engines/drake/python/src/pose_editor_tab.py:660`; `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pose_editor_tab.py:652` | 33, 28 |
| `_save_current_pose` | `src/engines/physics_engines/drake/python/src/pose_editor_tab.py:738`; `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pose_editor_tab.py:728` | 21, 20 |
| `generate_rigid_club_xml` | `src/engines/physics_engines/mujoco/head_models.py:452`; `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/models_club_generation.py:249` | 68, 68 |
| `_check_class_invariant` | `src/shared/python/_contracts_decorators.py:174`; `src/shared/python/contracts.py:438` | 26, 26 |
| `test_error_response_creation` | `src/shared/python/calc_backend/tests/test_standard_response.py:136`; `src/shared/python/sidekick/tests/test_standard_response.py:130` | 20, 20 |
| `sample` | `src/shared/python/data_io/_dataset_models.py:51`; `src/shared/python/data_io/dataset_generator/config.py:43` | 21, 21 |
| `generate` | `src/shared/python/data_io/_dataset_models.py:96`; `src/shared/python/data_io/dataset_generator/config.py:88` | 39, 39 |
| `quick_build` | `src/shared/python/humanoid_character_builder/interfaces/api.py:647`; `src/shared/python/humanoid_character_builder/interfaces/quick.py:17` | 33, 33 |
| `quick_urdf` | `src/shared/python/humanoid_character_builder/interfaces/api.py:682`; `src/shared/python/humanoid_character_builder/interfaces/quick.py:52` | 26, 26 |
| `export_urdf` | `src/shared/python/humanoid_character_builder/interfaces/api.py:145`; `src/shared/python/humanoid_character_builder/interfaces/results.py:86` | 64, 64 |
| `_minimal_compact_loader` | `src/shared/python/motion_matching/inverse/regressor_training.py:519`; `src/shared/python/motion_matching/inverse/training.py:553` | 22, 22 |
| `resample` | `src/shared/python/motion_pipeline/preprocessing/_resample_pure_python.py:21`; `src/shared/python/motion_pipeline/preprocessing/resample.py:54` | 24, 24 |
| `_draw_ellipse_axes` | `src/shared/python/pendulum_simulator/gui/golfer_pendulum_widget.py:592`; `src/shared/python/pendulum_simulator/gui/pendulum_widget.py:703` | 45, 45 |
| `_constraint_acceleration_bias_jax` | `src/shared/python/pendulum_simulator/physics_golfer_jax.py:640`; `src/shared/python/pendulum_simulator/simulation_golfer_gpu.py:139` | 36, 34 |
| `_point_in_polygon` | `src/shared/python/physics/terrain/regions.py:128`; `src/shared/python/physics/terrain_representation.py:770` | 21, 22 |
| `create_sloped_terrain` | `src/shared/python/physics/terrain/terrain_base.py:212`; `src/shared/python/physics/terrain_loading.py:31` | 22, 21 |
| `get_link_transforms` | `src/shared/python/pose_interchange/services/mujoco.py:216`; `src/shared/python/pose_interchange/services/myosuite.py:241` | 21, 21 |
| `__init__` | `src/shared/python/sidekick/process_calculators/_acid_gas_calculator.py:65`; `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:295` | 53, 53 |
| `to_dict` | `src/shared/python/sidekick/process_calculators/_acid_gas_models.py:105`; `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:247` | 35, 35 |
| `setup_ui` | `src/shared/python/sidekick/process_calculators/_acid_gas_widget.py:101`; `src/shared/python/sidekick/process_calculators/acid_gas_dewpoint_calculator.py:849` | 58, 58 |
| `calculate_mixture_properties` | `src/shared/python/sidekick/process_calculators/_syngas_compression_engine.py:115`; `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:154` | 33, 33 |
| `calculate_compression_work` | `src/shared/python/sidekick/process_calculators/_syngas_compression_engine.py:189`; `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:228` | 79, 80 |
| `calculate_multistage_compression` | `src/shared/python/sidekick/process_calculators/_syngas_compression_engine.py:269`; `src/shared/python/sidekick/process_calculators/syngas_compression_engine.py:309` | 47, 49 |
| `_wrap_text` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_helpers.py:411`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_results.py:20` | 20, 20 |
| `_convert_pressure` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_output.py:43`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_units.py:42` | 22, 22 |
| `_format_results` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_output.py:67`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_results.py:42` | 40, 40 |
| `_generate_recommendations` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_output.py:266`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_results.py:241` | 56, 56 |
| `_validate_pipe_params` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_validation.py:31`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_validation.py:31` | 25, 25 |
| `_validate_flow_params` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_validation.py:58`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_validation.py:58` | 27, 27 |
| `_validate_conditions` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_validation.py:87`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_validation.py:87` | 28, 28 |
| `validate_inputs` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/_pressure_drop_validation.py:189`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_validation.py:193` | 39, 39 |
| `calculate_pure_gas_viscosity_sutherland` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/_viscosity.py:116`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/gas_properties.py:612` | 34, 34 |
| `_wilke_mixing_rule` | `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/_viscosity.py:193`; `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/gas_properties.py:697` | 65, 66 |
| `setUp` | `src/shared/python/sidekick/process_calculators/scrubber/tests/test_scrubber_engine.py:13`; `src/shared/python/sidekick/tests/process_calculators/test_scrubber_engine.py:16` | 28, 28 |
| `_create_composition_group` | `src/shared/python/sidekick/process_calculators/syngas_compression_calculator.py:391`; `src/shared/python/sidekick/process_calculators/syngas_compression_tabs_mixin.py:97` | 20, 20 |
| `_create_process_conditions_group` | `src/shared/python/sidekick/process_calculators/syngas_compression_calculator.py:412`; `src/shared/python/sidekick/process_calculators/syngas_compression_tabs_mixin.py:118` | 26, 26 |
| `add_mesh` | `src/unreal_integration/_viewer_base.py:194`; `src/unreal_integration/viewer_backends/base.py:66` | 20, 20 |
| `initialize` | `src/unreal_integration/_viewer_meshcat.py:49`; `src/unreal_integration/viewer_backends/meshcat_backend.py:45` | 28, 28 |
| `add_mesh` | `src/unreal_integration/_viewer_meshcat.py:87`; `src/unreal_integration/viewer_backends/meshcat_backend.py:83` | 50, 50 |
| `update_transform` | `src/unreal_integration/_viewer_meshcat.py:138`; `src/unreal_integration/viewer_backends/meshcat_backend.py:134` | 29, 29 |
| `_apply_transform` | `src/unreal_integration/_viewer_meshcat.py:168`; `src/unreal_integration/viewer_backends/meshcat_backend.py:164` | 46, 46 |
| `add_mesh` | `src/unreal_integration/_viewer_mock.py:41`; `src/unreal_integration/viewer_backends/mock_backend.py:37` | 21, 21 |
| `add_mesh` | `src/unreal_integration/_viewer_unreal_bridge.py:165`; `src/unreal_integration/viewer_backends/unreal_backend.py:137` | 25, 25 |
| `update_transform` | `src/unreal_integration/_viewer_unreal_bridge.py:191`; `src/unreal_integration/viewer_backends/unreal_backend.py:163` | 22, 22 |
| `render` | `src/unreal_integration/_viewer_unreal_bridge.py:230`; `src/unreal_integration/viewer_backends/unreal_backend.py:202` | 50, 50 |
## Largest Source Modules

Source-size pressure candidates, not proof of poor cohesion.

| Lines | Source |
|---|---|
| 1615 | `src/shared/python/motion_matching/pipeline/cli.py:1` |
| 1591 | `src/shared/python/motion_matching/full_body_forward_dynamics.py:1` |
| 1515 | `src/shared/python/motion_matching/acceptance.py:1` |
| 1200 | `src/tools/shot_pattern_analysis/matched_lean_control.py:1` |
| 1200 | `src/launchers/cross_engine_dashboard.py:1` |
| 1200 | `src/engines/simscape/adapter.py:1` |
| 1199 | `src/launchers/model_card.py:1` |
| 1199 | `src/api/services/simulation_service.py:1` |
| 1198 | `src/tools/capture_rig/gui.py:1` |
| 1198 | `src/launchers/launcher_simulation.py:1` |
| 1197 | `src/launchers/launcher_diagnostics.py:1` |
| 1197 | `src/bunkershot3d/solvers/mpm/verification.py:1` |
| 1196 | `src/shared/python/grip_contact/topology_contact.py:1` |
| 1196 | `src/engines/physics_engines/opensim/python/tour_matching/native_moco_preparation.py:1` |
| 1196 | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/sim_widget.py:1` |
| 1195 | `src/tools/shot_pattern_analysis/matched_supplement_figures.py:1` |
| 1195 | `src/tools/native_viewer_export/core.py:1` |
| 1195 | `src/launchers/upstream_drift_launcher.py:1` |
| 1195 | `src/launchers/launcher_process_manager.py:1` |
| 1193 | `src/shared/python/motion_matching/execution/spec_builder.py:1` |
| 1191 | `src/shared/python/analysis/orchestrator.py:1` |
| 1191 | `src/config/launcher_manifest_loader.py:1` |
| 1188 | `src/tools/native_viewer_export/cli.py:1` |
| 1184 | `src/bunkershot3d/ball/splash.py:1` |
| 1183 | `src/engines/physics_engines/opensim/python/msk_lift_ik_id.py:1` |
| 1182 | `src/tools/bunker_shot_gui/gui.py:1` |
| 1182 | `src/launchers/launcher_model_handlers.py:1` |
| 1181 | `src/shared/python/grip_contact/parity.py:1` |
| 1178 | `src/engines/physics_engines/pinocchio/python/full_body_fit.py:1` |
| 1176 | `src/shared/python/calc_backend/tests/test_calc_backend.py:1` |
| 1174 | `src/shared/python/lifting/bundles.py:1` |
| 1172 | `src/engines/physics_engines/pinocchio/python/native_model.py:1` |
| 1172 | `src/api/local_server.py:1` |
| 1168 | `src/shared/python/shadow_tracker/ingestion.py:1` |
| 1168 | `src/api/routes/data_explorer.py:1` |
| 1167 | `src/launchers/settings_dialog.py:1` |
| 1165 | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_tab.py:1` |
| 1164 | `src/shared/python/physics/terrain_representation.py:1` |
| 1156 | `src/tools/bunker_shot_gui/model.py:1` |
| 1154 | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:1` |
| 1153 | `src/tools/motion_matching/gui.py:1` |
| 1152 | `src/shared/python/motion_matching/full_body_ik.py:1` |
| 1147 | `src/api/routes/launch_monitor_analytics.py:1` |
| 1146 | `src/tools/model_explorer/model_loader_dialog.py:1` |
| 1146 | `src/engines/physics_engines/myosuite/python/native_direct_model_replay.py:1` |
| 1146 | `src/engines/physics_engines/myosuite/python/myohand_bilateral_adapter.py:1` |
| 1136 | `src/engines/feedback_native_execution.py:1` |
| 1134 | `src/tools/model_explorer/model_library.py:1` |
| 1134 | `src/shared/python/shadow_tracker/segmentation.py:1` |
| 1131 | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/visualization_tab.py:1` |
| 1129 | `src/engines/physics_engines/drake/python/motion_matching/humanoid_urdf.py:1` |
| 1128 | `src/tools/starting_pose_matcher/gui_main_widget.py:1` |
| 1127 | `src/shared/python/swing_comparison/metrics.py:1` |
| 1125 | `src/shared/python/force_overlay/glyphs.py:1` |
| 1118 | `src/motion_capture/rig/__main__.py:1` |
| 1118 | `scripts/companion_catalog.py:1` |
| 1115 | `src/bunkershot3d/ball/qualification.py:1` |
| 1110 | `src/tools/shot_pattern_analysis/academic_plots.py:1` |
| 1106 | `src/shared/python/motion_matching/leaderboard.py:1` |
| 1103 | `src/shared/python/config/model_source_providers.py:1` |
| 1103 | `src/launchers/launcher_dialogs.py:1` |
| 1100 | `src/shared/python/motion_matching/club_only/control_replay.py:1` |
| 1098 | `src/tools/shot_pattern_analysis/matched_supplement_pipeline.py:1` |
| 1096 | `src/learning/retargeting/retargeter.py:1` |
| 1089 | `src/shared/python/physics/flight_models.py:1` |
| 1089 | `src/shared/python/motion_pipeline/contracts.py:1` |
| 1078 | `src/engines/physics_engines/drake/python/full_body_model.py:1` |
| 1076 | `src/shared/python/model_appearance/hand_backends/skinned_human.py:1` |
| 1073 | `src/shared/python/sidekick/calculators/thermo/steam_engine.py:1` |
| 1072 | `src/shared/python/grip_contact/binding.py:1` |
| 1071 | `src/tools/bunker_shot_gui/viewport_widgets.py:1` |
| 1066 | `src/tools/bunker_shot_gui/crosstier.py:1` |
| 1065 | `src/shared/python/pendulum_simulator/gui/toolstrip_widget.py:1` |
| 1064 | `src/shared/python/grip_contact/contact_topology.py:1` |
| 1063 | `src/bunkershot3d/metrics/divot.py:1` |
| 1054 | `src/shared/python/motion_matching/pipeline/lane.py:1` |
| 1053 | `src/tools/tour_matching_viewer/core.py:1` |
| 1053 | `src/shared/python/motion_matching/pinocchio_g2_g3.py:1` |
| 1053 | `src/engines/model_inventory.py:1` |
| 1050 | `src/engines/physics_engines/opensim/python/spine/inverse_dynamics.py:1` |
| 1046 | `src/tools/tour_matching_viewer/gui.py:1` |
| 1042 | `src/shared/python/grip_contact/matlab_kernel.py:1` |
| 1040 | `src/bunkershot3d/solvers/mpm/order_of_accuracy.py:1` |
| 1037 | `src/tools/bunker_shot_gui/shot3d.py:1` |
| 1036 | `src/tools/bunker_shot_gui/report.py:1` |
| 1035 | `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:1` |
| 1035 | `scripts/research/shot_pattern_analysis/build_final_figures.py:1` |
| 1034 | `src/shared/python/motion_matching/pipeline/receipt_components.py:1` |
| 1032 | `src/launchers/launcher_ui_setup.py:1` |
| 1022 | `src/tools/bunker_shot_gui/render3d.py:1` |
| 1021 | `src/tools/bunker_shot_gui/slices.py:1` |
| 1020 | `src/tools/bunker_shot_gui/render3d_vtk.py:1` |
| 1020 | `src/shared/python/optimization/casadi_backend.py:1` |
| 1020 | `scripts/research/proximal_distal_energy/run_hand_path_attribution_study.py:1` |
| 1018 | `src/tools/bunker_shot_gui/widgets.py:1` |
| 1017 | `src/shared/python/shadow_tracker/contracts.py:1` |
| 1015 | `src/shared/python/motion_matching/gs3dx_variants.py:1` |
| 1009 | `src/shared/python/workspace/necromatcher_video.py:1` |
| 1009 | `src/shared/python/config/model_pack_manifest.py:1` |
| 1008 | `src/engines/physics_engines/mujoco/python/grip_contact_sim.py:1` |
| 1007 | `src/shared/python/grip_contact/simscape_grip_contact.py:1` |
| 1001 | `src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py:1` |

## Top Ten Architectural Bottlenecks

These are evidence-based coupling or scaling concerns; size alone is not a bug. Refactors must retain public interfaces and existing acceptance assertions.

| Rank | Bottleneck | Exact Evidence | Bounded Direction / Acceptance |
|---|---|---|---|
| 1 | Package namespace depends on an initialized cross-repository tree | `src/__init__.py:137`, `src/shared/python/_seam_redirect.py:264` | Initial audit tests failed at import until pinned Tools was initialized. Keep fail-closed ownership, but provide one tested bootstrap/capability diagnostic and a no-network restoration test. Sidekick #14276 hold. |
| 2 | Shard ownership balances module hashes, not execution cost | `scripts/ci/pytest_unit_gate_shard.py:44`, `.github/workflows/ci-standard.yml:1162` | Measured shard wall times differ by 918 seconds. Historical-duration deterministic assignment with exact node-ID union/disjointness proof. |
| 3 | Generalized gravity and world contact share legacy scalar fallback | `src/shared/python/physics/ground_reaction_forces.py:551` | Separate dimensions, availability and static estimation; analytical airborne and revolute-only tests. |
| 4 | OpenSim perturbation result lacks per-sample approximation validity | `src/engines/physics_engines/opensim/python/perturbation/analyzer.py:497` | Eliminate silent fallbacks or attach explicit validity that acceptance metrics enforce. |
| 5 | Native-render abstraction cannot express all OpenSim decoration modes | `src/tools/native_viewer_export/backends/opensim_simbody.py:1`, `src/tools/native_viewer_export/backends/registry.py:70` | Capability-driven 2D/3D/shading declaration; native depth/order and frame parity tests. |
| 6 | Forward dynamics module combines contact audit, rollout, integration and marker extraction | `src/shared/python/motion_matching/full_body_forward_dynamics.py:66`, `src/shared/python/motion_matching/full_body_forward_dynamics.py:253`, `src/shared/python/motion_matching/full_body_forward_dynamics.py:518` | 1,591 lines; extract stepper and contact qualification without changing persisted result schema. |
| 7 | Motion-matching acceptance authority is large and multi-metric | `src/shared/python/motion_matching/acceptance.py:83`, `src/shared/python/motion_matching/acceptance.py:244` | 1,515 lines; pure metric evaluators behind unchanged verdict aggregation; preserve rejected/unknown cases. |
| 8 | CLI combines large configuration surface with pipeline selection | `src/shared/python/motion_matching/pipeline/cli.py:1` | 1,615 lines; parser/dispatch separation with full parser compatibility snapshot and actual CLI smoke tests. |
| 9 | Cross-engine dashboard owns engine construction, comparison and presentation | `src/launchers/cross_engine_dashboard.py:83`, `src/launchers/cross_engine_dashboard.py:373`, `src/launchers/cross_engine_dashboard.py:591` | 1,200 lines; keep offscreen GUI and pure comparison core separately testable. Lazy Qt imports already help; do not claim they are absent. |
| 10 | Parallel rendering implementations contain exact clones | `src/unreal_integration/_viewer_meshcat.py:87`, `src/unreal_integration/viewer_backends/meshcat_backend.py:83`, `src/unreal_integration/_viewer_factory.py:4` | Correction from independent review: the public façade imports `viewer_backends` (`src/unreal_integration/__init__.py:122`), while legacy tests consume the underscored factory (`tests/unreal_integration/wave6_unreal/test_viewer_backends.py:17`). Both families have consumers; preserve compatibility before consolidating exact method clones. |

## Dead-Code and Documentation Triage

- Exact duplicated quality wrappers in the table above are small compatibility entrypoints, not automatically orphaned. Do not delete independently distributed engine tooling without checking its invocation contract.
- Unreal backend trees are proven duplicate-function candidates. Static import absence is not sufficient to declare either tree dead; dynamic factories/plugin loading must be checked before removal (`src/unreal_integration/_viewer_factory.py:4`).
- Pressure-drop source retains paired implementation files and exact function clones listed above. The façade imports `pressure_drop_results` (`src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_interface.py:65`), and API also imports it (`src/shared/python/sidekick/process_calculators/pressure_drop_calculator/pressure_drop_api.py:14`). Treat underscored copies as retirement candidates, not confirmed unreachable code. **Sidekick packaging #14276 hold**: ownership/pin reconciliation first, no local cleanup proposed now.
- `CLAUDE.md` delegates to `AGENTS.md` and declares itself authoritative (`CLAUDE.md:3`, `CLAUDE.md:7`), while `AGENTS.md:3` points back to CLAUDE for contributor policy. This is a documentation navigation cycle, not a proven Python circular import; clarify authority once, retaining engine invariants.
- The unit gate’s per-leg comment describes “half the suite” even though the matrix has three shards (`.github/workflows/ci-standard.yml:1169`, `.github/workflows/ci-standard.yml:1175`). This is a stale capacity assumption relevant to CI diagnosis, not a style finding.
- No module is labeled unused solely because a text search found no import. No stale config is labeled removable without consumer evidence. Full call-graph reachability and native plugin resolution remain open; no runtime circular-import failure was reproduced after submodule initialization.

## Holds and Ownership

Sidekick packaging #14276 and hand-model worktree holds are **user-supplied constraints**, not independently verified live issue/lease status. No issue comments, leases or worktrees were changed. Audit hand assets and overlay consumers read-only; coordinate with the active owners before touching them. Canonical shared source ownership is Tools (`AGENTS.md:43`); never patch `vendor/ud-tools` to repair downstream behavior.

## Product-Path Migration Review

## P01 [MEDIUM] — Optional Single-Run Containment Is a Check-Then-Act Race

Exact paths: `src/api/services/simulation_service.py:785` checks `self.is_busy(...)`, then `:808` creates the run and `:809` sets running. `SimulationRunStore.is_busy` locks its own iteration (`src/api/services/simulation_runs.py:216`), while `create_run` has a separate lock acquisition (`:117`); neither operation atomically combines admission and registration.

Concrete trigger: set `service.single_run_mode=True` and issue two simultaneous requests with distinct run IDs. Both worker threads can observe an empty/non-running store before either inserts its running record. The default is False (`simulation_service.py:96`), so this concerns the opt-in containment guarantee and should not be described as all concurrency being broken.

Reproduction executed against the real store and the actual `_run_simulation_sync` method, with a barrier after the busy read to force the valid interleaving. Native stepping was deliberately replaced because this is an admission invariant, not an SDK physics check. Command from repository root, exit **0**:

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python - <<'PY'
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from src.api.services.simulation_service import SimulationService
from src.api.services.simulation_runs import SimulationRunStore
s=SimulationService.__new__(SimulationService)
s.single_run_mode=True
s._run_store=SimulationRunStore()
s._stats=SimpleNamespace()
s._begin_last_run=lambda request:None
s._execute_sync_pipeline=lambda req,run,rid:rid
b=Barrier(2)
def synchronized_busy(exclude_run_id=None):
    result=s._run_store.is_busy(exclude_run_id)
    b.wait(timeout=5)
    return result
s.is_busy=synchronized_busy
with ThreadPoolExecutor(max_workers=2) as ex:
    futures=[ex.submit(s._run_simulation_sync,SimpleNamespace(run_id=f'audit-{i}',engine_type='mujoco')) for i in range(2)]
    print('Both admissions:',[f.result() for f in futures])
    print('Store statuses:',{k:r.status for k,r in s._run_store.runs.items()})
PY
```

Observed: `Both admissions: ['audit-0', 'audit-1']`; both store statuses `running`.

Impact: the documented optional containment mode cannot guarantee busy/409 for simultaneous starts, allowing overlapping work/resource use despite operator selecting single-run containment. Shared compatibility fields `_stats`/`_begin_last_run` are also written by both; run-specific engine isolation is a separate existing defense and is not disproven by this test.

Minimal fix: add a store-level atomic try-admit operation under one lock, both checking and creating a running record. Return busy on second caller; keep cleanup/failure paths idempotent and registration atomic. Acceptance: deterministic two-thread barrier test requires one accepted/one busy; existing independent multi-run mode tests still pass. Current busy test at `tests/unit/api/test_simulation_isolation.py:187` only pre-populates an already-running record; it does not exercise simultaneous admission.

## P02 [MEDIUM] — The Retained CLI Helper Cannot Follow Its Own Suggested Engine Route

`src/shared/python/motion_pipeline/orchestrator.py:726` defines `cli_run`; its docstring advertises `python -m motion_pipeline run ... --engine mujoco` (:730). It creates config with **both** `ik_backend=engine` and `matching_backend=engine` (:742). `make_ik_solver('mujoco')` and `'drake'` are intentionally rejected by `motion_pipeline/ik/base.py:243`; 'geometric' works for IK but has no matching entry in orchestrator map (:492). Thus the blanket engine binding is stale relative to ADR0051; selecting the advertised MuJoCo route cannot reach the matcher through a working IK stage.

Independent executable symptom: package has no `__main__.py`; command below exits **1**:

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python -m src.shared.python.motion_pipeline --help
```

Output: `No module named src.shared.python.motion_pipeline.__main__; 'src.shared.python.motion_pipeline' is a package and cannot be directly executed`.

Scope: this helper is a stranded/documented entrypoint; the supported REST defaults are already geometric+MuJoCo and should not be called globally broken. We did not find an exposed installed console entrypoint for this package. Minimal direction: remove/explicitly deprecate the unsupported CLI claim or provide a small explicit wrapper separating IK/matching and routing modern full-body workloads to MatchingPlant; do not bring retired stubs back. Acceptance: actual documented invocation executes on a small fixture and records which product path it used; all retired choices remain explicit errors. User-facing config schemas should enumerate active capabilities instead of advertising retired values as ordinary choices (`orchestrator.py:170`, `motion_pipeline/api.py:74`).

## P03 — Important Non-Bug Qualification Distinctions for the Roadmap

1. CMC/RRA placeholders are fenced, not silently working scientific solvers. CMC returns the reference and zero fit metrics but **success=False**, production_ready=False (`matching/cmc.py:255`); RRA likewise. Source scanning must not promote these into high-severity silent-success bugs.
2. MuJoCo CIR torque matcher compares reference against itself (`matching/torque_mujoco.py:316`) and labels success based on nonzero inverse-dynamics torques (:328). That is not an optimized forward replay: reference identity yields low RMSE by construction. The canonical full-body pipeline's separate forward replay and acceptance receipts should be the product's scientific qualification authority. A real exactly-zero torque solution is rejected by the heuristic; that is a semantic deficiency, not proof that typical golf inputs fail. A proper status should represent native solve completion/residual rather than magnitude alone.
3. `motion_matching/pipeline/fd_phase.py:12` intentionally reports address-to-impact and post-impact RMS **without** gating acceptance. This is a useful diagnostic but should not be marketed as an additional passed acceptance requirement. Any proposal to gate it must specify observability/threshold evidence.
4. Missing `joint_limits()` in the MuJoCo live editor service (`pose_interchange/services/mujoco.py:258`) is an explicit TODO tracked #8887. Anatomical UI controls need a qualified limit provider plus model mapping; they cannot infer safe anatomical limits from the presence of native MuJoCo FK.

## Executed Validation Ledger

Working directory `/workspace/UpstreamDrift`; offscreen/headless environment preserved. Source tests were not edited.

- `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/motion_pipeline/test_motion_pipeline_retirement.py tests/unit/motion_pipeline/test_orchestrator_skeleton_contract.py -q --no-cov`: **exit 0**, fourteen test dots, all passed. Output `/tmp/upstream-product-tests.log`; this command does not establish native solver operation.
- Initial selected API command also named nonexistent `tests/unit/pose_interchange/test_cir_bridge.py`: **exit 4**, no qualification; corrected target list below. No test with that path exists; do not invent bridge test results.
- `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/api/test_simulation_service_async.py tests/unit/api/test_simulation_isolation.py tests/unit/pose_interchange/live_kinematics/test_capability_gating.py --no-cov --junitxml=/tmp/upstream-product-api-tests.xml`: **exit 0**, **18 passed**, 4 warnings in 4.81s. Async responsiveness, existing run isolation and capability gates work in this selected suite; the uncovered admission interleaving still reproduces.
- Package CLI command above: **exit 1**, missing `__main__` verified.
- Two-thread admission probe above: **exit 0**, both requests admitted; expected containment invariant violated.

No issue-state verification was attempted by this reviewer; parent owns read-only live issue comparison. Current-plan design needs an explicit CIR-vs-MatchingPlant migration map, not just generalized “modularize large modules” work. Keep capability-limited preview/ingestion features, retired scientific solvers and native accepted pipelines separately labeled.
