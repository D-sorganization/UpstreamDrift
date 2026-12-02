# Dead Code, Duplication, and Architecture

Audited commit: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. `origin/main` fetched and equals HEAD. All source citations in this dossier refer to this SHA. Audit date: 2026-12-01 (America/Los_Angeles).

Status: evidence pass complete; native-engine and global CI artifact limitations are recorded below and in dossier 05. Static evidence is not native-runtime qualification; absent SDK results are **unverified in container**. No production code, PRs, or GitHub issues changed.

## Reviewed Top Ten Architectural Bottlenecks

This ordering supersedes the initial size-led candidate ordering later in this dossier. Priorities refer to actual data/control/ownership boundaries, with concrete counterexamples retained in dossiers 01/02/04; neither large files nor compatibility aliases are automatically bugs.

| Rank | Boundary | Source Evidence | Architectural Correction / Evidence Gate |
|---|---|---|---|
| 1 | Actuator commands, generalized forces, configurations and activation share one recorder channel | `src/shared/python/dashboard/recorder.py:215`, `src/shared/python/dashboard/_recorder_analysis.py:50` | Explicit nq/nv/nu and transmission/activation channels plus versioned serialization; real flagship and gear fixtures. |
| 2 | Two shared perturbation bases diverge on failure policy while both preserve fake samples/tie heuristics | `src/shared/python/perturbation/perturbation_base.py:533`, `src/shared/python/perturbation/analyzer_base.py:363` | One explicit statistical/failure contract and engine conformance before code consolidation; no lost failure ledger. |
| 3 | Canonical split and tested legacy implementation evolve separately | `src/shared/python/physics/terrain/regions.py:40`, `src/shared/python/physics/terrain_representation.py:669` | Behavior-preserving migration through authoritative public imports; move stranded fix before removing old code. |
| 4 | Test mapping, initial CLI selection, collection ownership and reach census use different definitions of covered work | `scripts/ci/pytest_fast_tier_module_selection.py:155`, `scripts/ci/pytest_unit_gate_shard.py:70`, `tests/conftest.py:1433` | Per-change decision receipts and exact node-ID execution/multiplicity contracts across events; inferred markers are a separate hygiene metric. |
| 5 | Task state, simulation-run ownership and native engine resources have disconnected lifecycles | `src/api/task_manager.py:220`, `src/api/services/simulation_runs.py:94`, `src/api/services/simulation_service.py:761` | Atomic admission, task-to-run identity, explicit engine capacity, terminal result retention and owned cleanup. |
| 6 | Component parity/path existence substitutes for reachable product journeys | `src/config/feature_parity.json:5`, `src/config/feature_parity.json:751`, `tests/config/feature_parity/test_registry.py:119` | Distinct implemented/mounted/native-qualified/scientifically-qualified states and actual route/action/API handoff tests. |
| 7 | Model interchange conflates transform encoding with tensor basis | `src/shared/python/model_generation/converters/urdf_parser.py:548`, `src/shared/python/model_generation/converters/mjcf_converter.py:209` | Canonical SE(3), compiler sequence/unit handling and tensor-basis preservation validated against native mechanics. |
| 8 | Same engine capability name spans distinct reduced modes and physics providers | `src/engines/physics_engines/putting_green/python/shared_engine.py:313`, `src/api/routes/ball_flight.py:222`, `src/shared/python/physics/ball_simulator.py:160` | State regime/provider identity and equations must agree at query, integration, reporting and calibration boundaries. |
| 9 | Parallel class/enum families and incomplete extracted modules masquerade as compatible types | `src/unreal_integration/viewer_backends/config.py:8`, `src/unreal_integration/_viewer_base.py:20`, `src/shared/python/humanoid_character_builder/interfaces/options.py:30` | Unify canonical type identity or reject foreign types explicitly; validate old/new imports before retirement; preserve healthy façade aliases. |
| 10 | Large pipeline/acceptance/CLI orchestrators combine many authority layers | `src/shared/python/motion_matching/full_body_forward_dynamics.py:1`, `src/shared/python/motion_matching/acceptance.py:1`, `src/shared/python/motion_matching/pipeline/cli.py:1` | Extract only after explicit provider/state/receipt contracts exist; preserve verdicts, public CLI and native acceptance. Size-only refactor is lower ROI than above failures. |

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

## Initial Structural Candidates (Priority Superseded by Independent Review)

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

Concrete trigger: set `service.single_run_mode=True` and issue two simultaneous requests with distinct run IDs. Both worker threads can observe an empty/non-running store before either inserts its running record. The default is False (`src/api/services/simulation_service.py:96`), so this concerns the opt-in containment guarantee and should not be described as all concurrency being broken.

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

Impact: the documented optional containment mode cannot guarantee busy/409 for simultaneous starts, creating two running records despite operator selecting single-run containment. **Review correction:** `_prepare_engine` performs another busy check at `src/api/services/simulation_service.py:443`; the admission probe replaces the downstream execution method, so it does not establish simultaneous native stepping. The actual outcome may instead be failed/busy requests. Native overlapping stepping remains unverified. Shared compatibility fields `_stats`/`_begin_last_run` are also written by both; run-specific engine isolation is a separate existing defense and is not disproven by this test.

Minimal fix: add a store-level atomic try-admit operation under one lock, both checking and creating a running record. Return busy on second caller; keep cleanup/failure paths idempotent and registration atomic. Acceptance: deterministic two-thread barrier test requires one accepted/one busy; existing independent multi-run mode tests still pass. Current busy test at `tests/unit/api/test_simulation_isolation.py:187` only pre-populates an already-running record; it does not exercise simultaneous admission.

## P02 [MEDIUM] — The Retained CLI Helper Cannot Follow Its Own Suggested Engine Route

`src/shared/python/motion_pipeline/orchestrator.py:726` defines `cli_run`; its docstring advertises `python -m motion_pipeline run ... --engine mujoco` (:730). It creates config with **both** `ik_backend=engine` and `matching_backend=engine` (:742). `make_ik_solver('mujoco')` and `'drake'` are intentionally rejected by `src/shared/python/motion_pipeline/ik/base.py:243`; 'geometric' works for IK but has no matching entry in orchestrator map (:492). Thus the blanket engine binding is stale relative to ADR0051; selecting the advertised MuJoCo route cannot reach the matcher through a working IK stage.

Independent executable symptom: package has no `__main__.py`; command below exits **1**:

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python -m src.shared.python.motion_pipeline --help
```

Output: `No module named src.shared.python.motion_pipeline.__main__; 'src.shared.python.motion_pipeline' is a package and cannot be directly executed`.

Scope: this helper is a stranded/documented entrypoint; the supported REST defaults are already geometric+MuJoCo and should not be called globally broken. We did not find an exposed installed console entrypoint for this package. Minimal direction: remove/explicitly deprecate the unsupported CLI claim or provide a small explicit wrapper separating IK/matching and routing modern full-body workloads to MatchingPlant; do not bring retired stubs back. Acceptance: actual documented invocation executes on a small fixture and records which product path it used; all retired choices remain explicit errors. User-facing config schemas should enumerate active capabilities instead of advertising retired values as ordinary choices (`src/shared/python/motion_pipeline/orchestrator.py:170`, `src/shared/python/motion_pipeline/api.py:74`).

## P03 — Important Non-Bug Qualification Distinctions for the Roadmap

1. CMC/RRA placeholders are fenced, not silently working scientific solvers. CMC returns the reference and zero fit metrics but **success=False**, production_ready=False (`src/shared/python/motion_pipeline/matching/cmc.py:255`); RRA likewise. Source scanning must not promote these into high-severity silent-success bugs.
2. MuJoCo CIR torque matcher compares reference against itself (`src/shared/python/motion_pipeline/matching/torque_mujoco.py:316`) and labels success based on nonzero inverse-dynamics torques (:328). That is not an optimized forward replay: reference identity yields low RMSE by construction. The canonical full-body pipeline's separate forward replay and acceptance receipts should be the product's scientific qualification authority. A real exactly-zero torque solution is rejected by the heuristic; that is a semantic deficiency, not proof that typical golf inputs fail. A proper status should represent native solve completion/residual rather than magnitude alone.
3. `src/shared/python/motion_matching/pipeline/fd_phase.py:12` intentionally reports address-to-impact and post-impact RMS **without** gating acceptance. This is a useful diagnostic but should not be marketed as an additional passed acceptance requirement. Any proposal to gate it must specify observability/threshold evidence.
4. Missing `joint_limits()` in the MuJoCo live editor service (`src/shared/python/pose_interchange/services/mujoco.py:258`) is an explicit TODO tracked #8887. Anatomical UI controls need a qualified limit provider plus model mapping; they cannot infer safe anatomical limits from the presence of native MuJoCo FK.

## Executed Validation Ledger

Working directory `/workspace/UpstreamDrift`; offscreen/headless environment preserved. Source tests were not edited.

- `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/motion_pipeline/test_motion_pipeline_retirement.py tests/unit/motion_pipeline/test_orchestrator_skeleton_contract.py -q --no-cov`: **exit 0**, fourteen test dots, all passed. Output `/tmp/upstream-product-tests.log`; this command does not establish native solver operation.
- Initial selected API command also named nonexistent `tests/unit/pose_interchange/test_cir_bridge.py`: **exit 4**, no qualification; corrected target list below. No test with that path exists; do not invent bridge test results.
- `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/api/test_simulation_service_async.py tests/unit/api/test_simulation_isolation.py tests/unit/pose_interchange/live_kinematics/test_capability_gating.py --no-cov --junitxml=/tmp/upstream-product-api-tests.xml`: **exit 0**, **18 passed**, 4 warnings in 4.81s. Async responsiveness, existing run isolation and capability gates work in this selected suite; the uncovered admission interleaving still reproduces.
- Package CLI command above: **exit 1**, missing `__main__` verified.
- Two-thread admission probe above: **exit 0**, both requests admitted; expected containment invariant violated.

No issue-state verification was attempted by this reviewer; parent owns read-only live issue comparison. Current-plan design needs an explicit CIR-vs-MatchingPlant migration map, not just generalized “modularize large modules” work. Keep capability-limited preview/ingestion features, retired scientific solvers and native accepted pipelines separately labeled.

## Deprecated, Stranded, and Duplicated Code — Independent Deep Review

Source baseline: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. All file:line references below describe production/source files at that SHA, even though the parent may commit documentation during this review. Review performed read-only; no repository or GitHub writes by this reviewer. Exact reproducible probe script and output: `/tmp/upstream-terrain-deprecation-repro.py` and `/tmp/upstream-terrain-deprecation-repro.log`.

### Most Important Correction to Existing Dossier 03

The current dossier says the Unreal “Factory uses underscored implementation while another tree retains matching methods.” That is incomplete and potentially reverses which tree is public:

- `src/unreal_integration/__init__.py:122` imports from the **non-underscored** `viewer_backends` package.
- `src/unreal_integration/viewer_backends/__init__.py:3` imports `.factory.create_viewer`, and `src/unreal_integration/viewer_backends/factory.py:1` imports its own canonical `.base/.config/.meshcat_backend/...` classes.
- The older `src/unreal_integration/_viewer_factory.py:3` imports a second `_viewer_base` class/type family, used directly by `tests/unreal_integration/wave6_unreal/test_viewer_backends.py:16`–17.
- Therefore there are **two reachable and separately tested trees**, not evidence that the current public factory selects the old tree. A migration must preserve old public/private paths or explicitly retire them; merely changing the newer factory cannot remove old tests' class dependencies.

### Verified New Findings

#### D01 — [HIGH] Terrain Physics Fixes Are Stranded in the Older Monolith; the Canonical Package Still Loses Material Parameters

**Current canonical path:** `src/shared/python/physics/terrain/__init__.py:5` exports `TerrainPatch/TerrainRegion` from `.regions`. The terrain engine imports this package at `src/shared/python/physics/terrain_engine.py:42`; the API imports it at `src/api/routes/terrain.py:24`; the Terrain Explorer imports it at `src/tools/terrain_engine/gui.py:30`.

**Lossy serialization:**

- Canonical `TerrainPatch.to_dict` at `src/shared/python/physics/terrain/regions.py:40` serializes only name, friction, rolling resistance, restitution, hardness and grass height. It omits `compressibility`, `compression_damping`, `turf_density`, `moisture_content`.
- Canonical `TerrainRegion.to_dict` at `src/shared/python/physics/terrain/regions.py:164` serializes only name, friction and restitution. `from_dict` at `:180` constructs `SurfaceMaterial` using only these fields and silently defaults every other physical property.
- Those material fields control effective stiffness (`src/shared/python/physics/terrain/materials.py:58`), compression depth (`:62`), progressive contact stiffness (`src/shared/python/physics/_terrain_physics.py:293`), damping (`:349`) and grass resistance (`:362`). This is scientific state loss, not cosmetic metadata loss.

**Stranded correct implementation:** `src/shared/python/physics/terrain_representation.py:669` preserves all fields for patches; `:807` and `:830` preserve and reconstruct all fields for regions. Existing test `tests/unit/physics/test_terrain_representation.py:186` tests this **old monolith**, using `tr` imported from it at `:19`, so the correct test passes while the actual package façade still loses the properties.

**Direct runtime repro, exit 0:** custom material `(compressibility=.8, damping=.9, density=300., moisture=.9)` round-trips through canonical patch **and** region as `(0., .3, 0., .3)`. Effective material stiffness changes from approximately **28,000 N/m to 100,000 N/m**. Running the identical construction through the older monolith preserves all four fields and stiffness. No engine SDK or mocks were needed.

**Scope:** Verified public serializer contract failure. This review does not claim every current GUI action performs this round-trip; current UI/API imports establish canonical class authority, while the serializer itself is independently callable and documented.

**Minimal surgical fix:** Move/preserve the complete serialization contract in the canonical terrain package; add schema-version compatibility for old region dictionaries using `friction` versus the newer `friction_coefficient`; exercise all public class serialization methods. Once public types and behavior are unified, replace the old monolith with a compatibility façade and move tests to canonical imports while retaining alias-identity tests.

**Acceptance:** Full `dataclasses.asdict(SurfaceMaterial)` equality before/after patch/region and TerrainConfig persistence; same derived compression/stiffness/damping/contact results; old-format region load accepted; no new rough-material fallback caused by mixed enums.

#### D02 — [MEDIUM] Duplicate Terrain Enum Families Can Silently Turn Bunker Into Rough

`TerrainType` is independently declared in canonical `src/shared/python/physics/terrain/materials.py:5` and legacy `src/shared/python/physics/terrain_representation.py:52`. Their values have identical printed names but are not equal or the same enum class. The legacy `TerrainPatch.get_material` at `src/shared/python/physics/terrain_representation.py:657` does a dictionary lookup and silently falls back to `rough` for an unknown enum. Canonical `TerrainPatch.get_material` at `src/shared/python/physics/terrain/regions.py:28` has the same permissive fallback.

**Direct repro, exit 0:** `terrain_representation.TerrainPatch(terrain.TerrainType.BUNKER,0,1,0,1).get_material().name` returns **`rough`**, whereas a fully canonical patch returns **`bunker`**. Public and legacy TerrainType identity is false.

**Impact:** Mixed callers can silently change contact material, even though both inputs are real repository TerrainType values. This reviewer did not find a current application caller that mixes them; the supported parallel module paths make this a verified compatibility/API hazard, not demonstrated widespread production execution.

**Minimal fix/acceptance:** Canonicalize legacy exported classes/enums to the exact same objects where compatibility allows; reject alien enum types rather than silently choosing rough. Test both spelling directions, preset construction, and round-trip serialization. Do not bulk delete the old monolith before moving the stranded correct behavior identified in D01.

#### D03 — [MEDIUM] Humanoid Character-Builder Split Modules Are Broken and Not Used by Its Working Public API

- Working public façade `src/shared/python/humanoid_character_builder/interfaces/__init__.py:7` imports all user-facing classes/helpers from `interfaces/api.py`, which still contains them (e.g. `ExportOptions` at `src/shared/python/humanoid_character_builder/interfaces/api.py:90`, `CharacterBuildResult` at `:117`, `quick_build` at `:647`).
- Extracted `src/shared/python/humanoid_character_builder/interfaces/options.py:30` evaluates `InertiaMode.PRIMITIVE`, which does not exist; the actual enum is `PRIMITIVE_APPROXIMATION` at `src/shared/python/humanoid_character_builder/mesh/inertia_calculator.py:45`.
- `src/shared/python/humanoid_character_builder/interfaces/results.py:23` imports the broken options module; `src/shared/python/humanoid_character_builder/interfaces/quick.py:14` imports the results module. All three direct imports consequently fail with `AttributeError: type object 'InertiaMode' has no attribute 'PRIMITIVE'`.

**Runtime:** The probe imports `interfaces.api` and constructs `api.ExportOptions()` successfully with `PRIMITIVE_APPROXIMATION`. It then imports options/results/quick independently and catches the same AttributeError each time. Outer probe exits 0 with all per-module failures printed. Earlier exploratory combined probe exited 1 when it first encountered quick.py; this was not a native SDK issue.

**Interpretation:** A split was copied/extracted but public wiring stayed on the original file, and the unwired copies have drifted. This is a strong example of **stranded refactoring**, not evidence that the main character builder is unusable.

**Minimal fix:** Decide one implementation family; replace broken split modules with explicit aliases to the working API for compatibility, or complete the split and migrate façade/type imports atomically. Verify class identity and existing API. Headers claiming Tools ownership in `src/shared/python/humanoid_character_builder/interfaces/options.py:1` conflict with current ownership ruling: `src/shared/python/ud_import_alias_policy.py:50` explicitly makes humanoid_character_builder UD canonical; `docs/shared_tools/seam_rulings.v1.json` records UD-canonical pending upstream. Resolve that documented ownership before editing canonical files upstream.

**Acceptance:** Fresh-interpreter imports of public façade, api/options/results/quick all work; old/new exports share type identity; primitive URDF generation and export pass; no duplicate dataclasses accepted as merely structurally equivalent without a compatibility policy.

#### D04 — [MEDIUM] Unreal Backend Compatibility Types Are Not Interchangeable Across the Two Reachable Trees

- Public enum: `src/unreal_integration/viewer_backends/config.py:8`; older enum: `src/unreal_integration/_viewer_base.py:20`.
- Public factory compares to its own enum at `src/unreal_integration/viewer_backends/factory.py:34`; old factory compares to its own family at `src/unreal_integration/_viewer_factory.py:34`.
- Both same-family factories construct a MockBackend successfully. `public_create_viewer(old_BackendType.MOCK)` and `old_create_viewer(public_BackendType.MOCK)` both raise `ValueError: Unknown backend type: BackendType.MOCK`.

**Impact:** Code mixing paths during migration can fail despite valid-looking enum values. It is not a native Meshcat renderer failure and not proof of a deployed current cross-family caller; both trees' tests remain reachable as cited above.

**Minimal fix:** Unify enum/config/base-class identity first, then retain old modules as import façades over canonical backends. Test all legacy imports and cross-family arguments before deleting duplicate implementations. Preserve native backend initializers, default semantics and constructor compatibility.

#### D05 — [MEDIUM] Deprecated-Import Hygiene Tests Flag Comments and Compatibility Definitions as Forbidden Imports

`tests/unit/repo_hygiene/test_no_deprecated_imports.py:20` is named an import scanner, but `:28` flags **any substring** `upstream_drift_tools` in Python source. Consequently it rejects intentional compatibility mechanisms (`src/shared/python/import_aliases.py:168`, `:174`) and comments/docstrings (e.g. `src/shared/python/calc_backend/routers/flow_rate.py:4`), even though that router's actual import at `:12` uses the canonical package.

**Executed result:** selected 199-test run: **197 passed, 2 failed, 3 warnings in 6.13s**, exit 1. Both failures are this scanner: 43 source paths and 6 test paths reported. This is **not evidence of 49 illegal import statements**; the substring list includes alias machinery, tests specifically verifying the aliases, comments and genuinely historical references. The independent seam alias identity tests all pass in the same run.

**AST cross-check:** An additional complete `src/` and `tests/` Python AST scan (exit 0) found **zero static `import upstream_drift_tools` / `from upstream_drift_tools...` statements in src**, and one in tests: `tests/integration/test_installed_provider_authority.py:190`, intentionally inside `pytest.deprecated_call()` in `test_old_supported_imports_delegate_correctly`, verifying supported legacy delegation. This count is limited to that deprecated top-level spelling; dynamic-import strings and qualified alias spellings require separate semantic review. It confirms that deleting 43 source files from a substring list would be unjustified.

**State:** `scripts/config/suite_marker_baseline.json:11909` lists these tests as unmarked suite debt; no matching `no_deprecated_imports` string appeared in the unit quarantine ledger. Do not infer they actually execute in every CI job without reproducing that job's marker selection. The local command below explicitly selected them and did execute them.

**Minimal fix:** Replace substring classification with AST Import/ImportFrom checks and deliberate dynamic-import literal policy. Test the scanner on real forbidden imports, harmless docstrings/comments, compatibility definitions, and tests asserting compatibility. Keep actual forbidden imports failing; do not delete compatibility machinery just to make the scanner green.

### Detailed Deprecation and Retirement Map

| Surface | Current State and Runtime Wiring | Required Action |
|---|---|---|
| Tools shared-package seam | `src/shared/python/_seam_redirect.py:62` redirects cleaned roots to canonical Tools package objects; `:80`–82 preserve split signal/theme/ui UD-only paths. `tests/unit/shared_python/test_seam_redirect.py:33` asserts exact module identity and provider origin and passed here. | **Working supported compatibility, retain.** Migrate callsites deliberately, not by wholesale namespace replacement. |
| Whole-cluster fallback | `src/__init__.py:152` refuses to fill missing children inside UD-owned clusters; `:203` enforces it. This prevents hybrid packages from falsely advertising new Sidekick lab capabilities. | **Working availability boundary, retain.** Do not “repair” absence by appending arbitrary Tools paths. |
| Private Tools mocap package | `src/shared/python/_seam_redirect.py:116` loads a self-contained pinned package under `_pinned_tools__...`, deliberately not grafted onto Sidekick. | Treat as scoped capability adapter, not orphan duplicate. Test provenance/identity and package-local relative imports before replacing. |
| Retired movement optimizer spelling | `src/shared/python/_seam_redirect.py:90` maps old `src.shared.python.movement_optimizer` to top-level Tools package with warning at `:319`. | Intentional one-release migration seam; move consumers, preserve warning until supported removal window. |
| Legacy package name upstream_drift_tools | `src/shared/python/import_aliases.py:168` maps canonical root to sidekick; `:174` preserves aliases. Legacy physical directory can be absent while old spelling remains importable. | Separate directory retirement from import compatibility. Correct D05 scanner; Sidekick #14276 hold applies. |
| Terrain physics shim | `src/shared/python/physics/terrain_physics.py:11` re-exports canonical terrain helper functions rather than copying implementation. | Healthy thin compatibility façade. Retain until callers migrated; do not spend high-ROI budget deleting 20-line shims. |
| Terrain model monolith + package | Both declare independent data models/enums; package is current API/UI/engine path while old file carries correct full material serialization. | **Broken parallel evolution D01/D02.** Consolidate after moving real fixes into canonical path. |
| Dataset model extraction | Current façade `src/shared/python/data_io/dataset_generator/__init__.py:8` exports config/models; `src/shared/python/data_io/dataset_generator/core.py:50` imports those. `src/shared/python/data_io/_dataset_models.py:16` retains older ParameterRange etc; its SimulationSample at `:203` lacks current evidence fields in `src/shared/python/data_io/dataset_generator/models.py:64`. No production import of `_dataset_models` found in tracked source search. | High-confidence dormant implementation candidate, not proven external dead code. Replace with canonical aliases or retire with compatibility notice after import inventory; do not use old sample model for new scientific exports. |
| Dataset export mixin | **Not dormant:** `src/shared/python/data_io/dataset_generator/core.py:48` imports `_DatasetExportMixin` and DatasetGenerator inherits it at `:75`; API conversion imports it at `src/api/routes/dataset.py:736`. | Keep shared export implementation. Do not group it with unused `_dataset_models` merely because both begin with underscore. |
| Dataset split structural tests | `tests/unit/test_dataset_generator_split_2456.py:25` requires `_dataset_models.py` to exist and `:45` checks its LOC, while public import tests at `:62` import the different active config/models family. | Stale structural gate protects a dormant file, not public semantics. Preserve real API/evidence tests, update retirement allowance only with approved compatibility plan; mere file-size pass does not validate the split. |
| Character-builder split | Public façade remains on api.py, while direct extracted modules fail as D03. | Either complete split or alias retired modules. Preserve UD-canonical ownership and source/test behavioral evidence. |
| Unreal backend split | Public package uses new factory; legacy tests use old factory, with independent enums/base/backend classes (D04). | Consolidate through same-identity aliases before deletion; test old and new import paths together. |
| Impact flat-module shims | `src/shared/python/physics/_impact_physics.py:20` and `src/shared/python/physics/_impact_recorder.py:18` re-export canonical package symbols. Docstrings explicitly state symbol identity. | Already completed DRY migration. Retain compatibility; avoid reporting as scientific duplicate. |
| Ball-flight coordinator | `src/shared/python/physics/ball_flight_physics.py:49`–63 re-exports current properties/launch/simulator classes. Its docstring warns about old RK4 semantics, but actual module is a façade. | Working compatibility coordinator, not a second active integration loop. Validate actual `ball_simulator`/Rust path when auditing physics. |
| Legacy CIR native IK | `src/shared/python/motion_pipeline/ik/base.py:243` intentionally rejects mujoco/opensim/drake per ADR-0051; active factories are geometric and pinocchio at `:249`/`:254`. Old classes remain for explicit errors, not hidden neutral-pose fallback. | Do not resurrect retired native stubs. Update capability/selector descriptions that still advertise them (`src/shared/python/motion_pipeline/api.py:74`, `src/shared/python/motion_pipeline/orchestrator.py:170`); route full-body work through MatchingPlant. |
| OpenSim direct CIR fallback | `src/shared/python/motion_pipeline/ik/opensim_backend.py:230` explicitly selects geometric fallback when opted in; metadata marks mode at `:208`. Factory still rejects native OpenSim per ADR. | Supported explicit surrogate path, not evidence of native OpenSim IK qualification. Preserve labeling and test reject-by-default. |
| Old RAG provider | `src/shared/python/ai/rag/context_provider.py:64` warns; current chat context builder imports Wizards at `src/shared/python/ai/adapters/base.py:423` and calls knowledge_for_context at `:425`. Search found RAGContextProvider consumers only in tests/example docstrings under source. | Deprecated compatibility library, not currently wired chat feature. New knowledge work should target Wizards; Sidekick ownership/hold first. |
| Six-vertex wedge generator | `src/bunkershot3d/geometry/clubhead.py:3` explicitly deprecated; still exported from `src/bunkershot3d/geometry/__init__.py:30` and top-level `src/bunkershot3d/__init__.py:125`, protected by public-API tests. | Supported low-fidelity legacy generator; new scientific contact work uses WedgeGeometry/build_wedge_mesh. Do not claim deleting it is safe from “tests only” runtime search. |
| Collision-geometry adapter | `src/shared/python/humanoid_character_builder/mesh/collision_geometry.py:19` delegates to collision_generator and wraps results; mesh façade still exports wrapper at `src/shared/python/humanoid_character_builder/mesh/__init__.py:8`. | Compatibility adapter with different wrapper contract, not blindly deduplicatable line clone. Test result schema before retirement. |

### Shared-Source Migration Program Assessment

`docs/shared_tools/seam_rulings.v1.json` has **44 top-level rulings** at this SHA: 20 Tools-canonical cleaned; 3 split cleaned; 5 Tools-canonical n/a; **16 pending** (5 split, 4 deferred, 4 Tools-canonical, 3 UD-canonical). These are ownership-program states, not module counts or proof all underlying files are correct.

The pending categories explain why a blanket “all shared source lives in Tools, delete local copies” plan is unsafe:

- AI and Sidekick mix overlapping canonical/provider files with UD-only product extensions.
- Humanoid builder and model_generation are explicitly UD-canonical pending upstream; `src/shared/python/ud_import_alias_policy.py:50` preserves their local authority.
- `import_aliases.py` retirement was attempted and reverted because a wider upstream finder captured still-owned UD clusters, breaking actual capability behavior. The ledger describes this concrete failed migration; alias tests must span these owners before replacement.
- `config` is a namespace collision between unrelated packages; `reporting` requires a merge, not delete.
- Realtime has an explicit split ownership contract; it is not merely a duplicated file to delete.

The existing high-level program is directionally correct because it distinguishes ownership, deferred merges and clean identity aliasing. It is insufficient if progress is measured only by deleted-file counts/LOC or old-path tests: D01/D03 prove a “split exists” can leave a working old implementation plus a broken/new unused implementation. Add import-authority and behavior-preservation acceptance to each migration.

### Comparison With Current Open Issue Snapshot

Local snapshot `/tmp/upstream-open-issues.json` contains 172 open issue records downloaded by the parent reviewer. Searches over **title and complete body**, not GitHub live writes, found no exact references to `terrain_representation`, `terrain/regions.py`, `InertiaMode.PRIMITIVE`, `interfaces/options.py`, `_viewer_factory`, `no_deprecated_imports`, or `seam_rulings`.

That means the snapshot does not concretely bind D01–D05 to an implementation acceptance plan. It **does not prove no related issue exists**: issues can describe behavior with different terms, closed issues are outside the snapshot, and exact source-match absence is only traceability evidence.

Open backlog plan #15028 mentions Sidekick packaging #14276 in C18 and says “Close #14276 and #14271.” Open assurance epic #14893 references #14276 under dependency/Rust reproducibility, requiring clean wheel/editable/locked install matrices and source provenance. Those broad contracts are useful but do not explicitly test the stranded serializer/enum/extracted-module problems above. The safe plan is to attach canonical source/type/behavior acceptance to the relevant existing workstream, coordinate with active ownership/holds, and avoid speculative duplicate issues.

Open #15648 body still describes capsule/loft defaults as its baseline, while current source/AGENTS states skinned hands/body current. This is **plan baseline staleness**, not an independent proof the live defaults remain old; another feature reviewer is checking the exact default wiring. Do not implement its original text blindly without comparing landed registry/builder changes.

### Validation Ledger

#### Direct Functional Reproduction

Working directory `/workspace/UpstreamDrift`:

```sh
PYTHONPATH=.:vendor/ud-tools/src QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg /workspace/venvs/upstream/bin/python /tmp/upstream-terrain-deprecation-repro.py > /tmp/upstream-terrain-deprecation-repro.log 2>&1
```

Exit **0**. Individual intentionally tested imports/cross-family calls are caught and their real failures printed. Script is pure Python using actual repository implementations, no monkeypatching/mocked physics. Exact output:

```text
PUBLIC TERRAIN vs LEGACY ROUND TRIPS
canonical patch fields 0.8 0.9 300.0 0.9 -> 0.0 0.3 0.0 0.3 stiffness 27999.999999999993 -> 100000.0
canonical region fields 0.8 0.9 300.0 0.9 -> 0.0 0.3 0.0 0.3
canonical public enum in local patch material bunker
legacy patch fields 0.8 0.9 300.0 0.9 -> 0.8 0.9 300.0 0.9 stiffness 27999.999999999993 -> 27999.999999999993
legacy region fields 0.8 0.9 300.0 0.9 -> 0.8 0.9 300.0 0.9
legacy public enum in local patch material rough
TERRAIN TYPE IDENTITY False
UNREAL TYPE IDENTITY False
canonical src.unreal_integration.viewer_backends.mock_backend.MockBackend
legacy src.unreal_integration._viewer_mock.MockBackend
cross_old_to_new ValueError Unknown backend type: BackendType.MOCK
cross_new_to_old ValueError Unknown backend type: BackendType.MOCK
HUMANOID EXTRACTION IMPORTS
public API imports InertiaMode.PRIMITIVE_APPROXIMATION
options AttributeError type object 'InertiaMode' has no attribute 'PRIMITIVE'
results AttributeError type object 'InertiaMode' has no attribute 'PRIMITIVE'
quick AttributeError type object 'InertiaMode' has no attribute 'PRIMITIVE'
```

#### Existing Tests

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/unit/test_terrain.py tests/unit/physics/test_terrain_representation.py tests/unit/test_dataset_generator_split_2456.py tests/unit/shared_python/test_seam_redirect.py tests/unit/repo_hygiene/test_no_deprecated_imports.py tests/unreal_integration/wave6_unreal/test_viewer_backends.py tests/unit/test_unreal_integration/test_mock_backend.py --durations=10 --junitxml=/tmp/upstream-deprecation-tests.xml > /tmp/upstream-deprecation-tests.log 2>&1
```

Exit **1**; **197 passed, 2 failed, 3 warnings in 6.13s**. Both failures are D05 scanner tests. Actual `seam_redirect` identity tests, current/old terrain suites, dataset split structure/API tests, and both selected Unreal tree tests passed. This is evidence of current behavior/coverage holes, not evidence the new D01/D03 probes are harmless. No source changes or test weakening were performed.

Two exploratory schema-print commands initially failed because the reviewer treated the JSON `rulings` mapping as a list; corrected mapping iteration produced the counts above. Those diagnostic failures are not repository defects or test results.

### Recommended Integration Into the Five Dossiers

- Dossier 02: add D01 and D03 as confirmed software/scientific defects, D02/D04 explicitly as proven cross-family API hazards with no current mixed application caller established, D05 as a reproduced test-policy defect.
- Dossier 03: correct Unreal public-factory statement; add the map above and mark full-body terrain fix as canonical-source drift rather than merely DRY debt. Differentiate healthy shims, legacy low-fidelity feature exports, dormant extraction artifacts, and current broken boundaries.
- Dossier 04: record the 197/2 test result and that canonical serialization defect is not covered by old-tree material round-trip tests. Preserve test evidence scope; do not add these results to previous counts as if they were disjoint.
- Dossier 05: move “canonical serialization/type identity and stranded-fix validation” above cosmetic duplicate cleanup. A tiny duplicated helper is lower ROI than a correct physical-material fix stranded behind the wrong import authority.

No claim that every unused module or deprecated feature has been proven unreachable. This review establishes specific source-authority/call-path distinctions, with actual behavior reproductions and migration contracts.

### Canonical-Source Reproduction Script

```python
from src.shared.python.physics import terrain, terrain_representation as old
from src.unreal_integration import BackendType, create_viewer
from src.unreal_integration._viewer_base import BackendType as LegacyType
from src.unreal_integration._viewer_factory import create_viewer as legacy_factory

print('PUBLIC TERRAIN vs LEGACY ROUND TRIPS')
for name,m in [('canonical',terrain),('legacy',old)]:
    material=m.SurfaceMaterial(name='custom',compressibility=.8,compression_damping=.9,turf_density=300.,moisture_content=.9)
    patch=m.TerrainPatch(m.TerrainType.FAIRWAY,0.,1.,0.,1.,material)
    restored=m.TerrainPatch.from_dict(patch.to_dict()).get_material()
    print(name,'patch fields',material.compressibility,material.compression_damping,material.turf_density,material.moisture_content,'->',restored.compressibility,restored.compression_damping,restored.turf_density,restored.moisture_content,'stiffness',material.get_effective_stiffness(),'->',restored.get_effective_stiffness())
    region=m.TerrainRegion.circle(m.TerrainType.FAIRWAY,0.,0.,1.,material)
    restored=m.TerrainRegion.from_dict(region.to_dict()).get_material()
    print(name,'region fields',material.compressibility,material.compression_damping,material.turf_density,material.moisture_content,'->',restored.compressibility,restored.compression_damping,restored.turf_density,restored.moisture_content)
    p=m.TerrainPatch(terrain.TerrainType.BUNKER,0.,1.,0.,1.)
    print(name,'public enum in local patch material',p.get_material().name)
print('TERRAIN TYPE IDENTITY',terrain.TerrainType is old.TerrainType)
print('UNREAL TYPE IDENTITY',BackendType is LegacyType)
for name,fn,v in [('canonical',create_viewer,BackendType.MOCK),('legacy',legacy_factory,LegacyType.MOCK),('cross_old_to_new',create_viewer,LegacyType.MOCK),('cross_new_to_old',legacy_factory,BackendType.MOCK)]:
    try:
        result=fn(v)
        print(name,type(result).__module__+'.'+type(result).__name__)
    except Exception as exc:
        print(name,type(exc).__name__,str(exc))
print('HUMANOID EXTRACTION IMPORTS')
from src.shared.python.humanoid_character_builder.interfaces import api
print('public API imports',api.ExportOptions().inertia_mode)
import importlib
for name in ['options','results','quick']:
    try:
        result=importlib.import_module('src.shared.python.humanoid_character_builder.interfaces.'+name)
        print(name,'OK',result.__file__)
    except Exception as exc:
        print(name,type(exc).__name__,str(exc))
```

### Correction / Qualification of P01

The source has a **second containment check** in `_prepare_engine` (`src/api/services/simulation_service.py:443`), after the initial `_run_simulation_sync` check. The first-pass barrier probe substituted `_execute_sync_pipeline`, so it establishes **non-atomic admission state**, not two simultaneous native steppers. With real preparations, both running records may cause one or both requests to reject busy. Do not claim the probe demonstrates native overlapping simulations. The design still needs atomic admission to avoid transient dual-running state and mutual rejection, but severity/impact should be tied to the observed state-machine interleaving rather than invented native state corruption. The existing isolated engine factory and preparation checks are real protections.

### Actual Application Readiness Receipt

Ran two fresh-process probes without replacing `app`, `lifespan`, `EngineManager`, service instances, database initialization, or native engine implementation. Database and output are redirected using supported `DATABASE_URL=sqlite:///<temporary-directory>/audit.db` and `UPSTREAM_DRIFT_OUTPUT_DIR=<temporary-directory>/output`; execution working directory `/tmp`; writable cache; offscreen/EGL settings. Development signing key generated in process via `secrets.token_urlsafe(48)`, never logged or persisted. No external messages/API mutations. Main application imports `src.api.server.app`; real `TestClient(app)` enters and exits the lifespan.

Command 1, exit **0**:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl PYTHONPATH=/workspace/UpstreamDrift:/workspace/UpstreamDrift/vendor/ud-tools/src /workspace/venvs/upstream/bin/python /tmp/upstream-api-startup-probe.py
```

Results:

- Lifespan entry after server import: 1.255 seconds. This excludes heavy module-import time and must not be reported as total cold-start duration.
- `len(app.routes)` = 174 in this FastAPI version; generated OpenAPI includes **889 paths**. Route container length and expanded schema path count are distinct metrics, not inconsistent endpoint counts.
- GET `/api/v1/healthz`, `/api/v1/readyz`, `/api/v1/launcher/manifest`, `/openapi.json`, `/healthz`, `/readyz`: **all HTTP 200**.
- Manifest response keys: `version`, `description`, `tiles`, `category_labels`.
- `/api/v1/simulate` and `/api/v1/launcher/manifest` present in main OpenAPI; `/api/v1/motion-pipeline/run` absent.
- Clean lifespan context exit observed.

Command 2, exit **0**, repeats real startup and makes a tiny actual native simulation call:

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl PYTHONPATH=/workspace/UpstreamDrift:/workspace/UpstreamDrift/vendor/ud-tools/src /workspace/venvs/upstream/bin/python /tmp/upstream-api-native-probe.py
```

The second script adds:

```python
import asyncio
from src.api.models.requests import SimulationRequest
service = app.state.simulation_service
request = SimulationRequest(
    engine_type='mujoco',
    model_path='/workspace/UpstreamDrift/src/engines/physics_engines/mujoco/models/simple_pendulum.xml',
    duration=.02,
    timestep=.01,
    run_id='audit-native-tiny',
)
result = asyncio.run(service.run_simulation(request))
record = service.get_run('audit-native-tiny')
```

Observed native result: **success=True, calculation_status=completed, frames=3, step_count=2, error=None**. Native MuJoCo 3.17.0 loaded the default golfer then the requested simple pendulum; real recorder retained initial state plus two steps; JSON persistence succeeded **only under the temporary output directory**. No mock physics or recorder. This validates the real simulation service's prepare→step→record→persist→response path for a tiny model. It does **not** exercise authenticated HTTP `/simulate`, optional analysis, full golfer stability, cancellation mid-native-step, other SDKs, or full scientific acceptance.

Before and after lifespan exit: `record.status='completed'`, `record.deadline=None`, `record.cleaned_up=False`, `record.engine is not None`. Native result artifacts were automatically removed with the probe's temporary directory after measurement.

### P04 [MEDIUM] — Run Retention / Engine Cleanup Is Not Bounded or Connected to Shutdown

Source chain:

- `SimulationRunStore._runs` owns every run for the service lifetime (`src/api/services/simulation_runs.py:94`); `create_run` inserts unconditionally (:117), `register_completed_run` retains engine, recorder, simulation data and analysis (:196).
- There is no TTL, max-count/byte budget, terminal-run eviction, or `pop`/delete method in this store. The bounded `TaskManager` dictionary is a different structure; purging task status does not free the service's run records.
- `SimulationRunStore.cleanup_run_engine` (:224) is implemented and idempotent, but source search `rg -n 'cleanup_run_engine' src` finds definitions/delegation, no lifecycle caller.
- Main lifespan shutdown only invokes `task_manager.shutdown()` (`src/api/server.py:239`), and `TaskManager.shutdown` only clears its own tasks/timestamps (`src/api/task_manager.py:411`). It does not clear simulation runs or close retained per-run engines.

Concrete observed trigger: the tiny real native run above stays retained and `cleaned_up=False` after lifespan exit. Long-lived server receives many completed requests, accumulating recorder arrays/result dictionaries/native engine data; no run-eviction policy bounds it. Retaining recent runs for analysis is intentional and useful; **unbounded lifetime retention** is the defect. The probe does not claim an OS subprocess leak or quantify memory growth.

Minimal fix: explicit terminal-run retention budget with durable result handles, bound count/bytes/age, exclude active runs from eviction, call engine cleanup on evict/error/cancel and all remaining owned engines on app shutdown. Retain run-addressable post-analysis by persisted data, rather than holding every native instance forever. Acceptance: many small native runs exceed configured retention budget without evicting active sessions; close invoked exactly once; retained-result API still works; app shutdown leaves no owned engine references.

### P05 [MEDIUM] — Generic Simulation Deadline, Cancellation, and Capacity Controls Are Partially Stranded

These are independent from the correctly working per-request bounds in `src/api/models/requests.py:102`:

1. **Wall-clock deadline never activated by ordinary requests.** `SimulationRunRecord.deadline` defaults to None (`src/api/services/simulation_runs.py:71`), and stepping checks it (`src/api/services/simulation_service.py:544`), but `rg -n '\\.deadline\\s*=|deadline=' src/api` finds no production assignment. `SimulationRequest` has duration/timestep/run_id but no wall-clock ceiling field; `create_run` cannot accept a deadline. The native probe confirms deadline=None. Simulated-duration/step-count limits are not real execution-time limits, and a native call can take much longer than its simulated time. Fix: server-owned wall-clock budget set at admission; define cooperative check granularity and native-step timeout limits. Acceptance: real bounded service job receives a deadline, times out explicitly with preserved partial data, and cannot indefinitely occupy workers under ordinary handler invocation.
2. **Generic cancellation is implemented only inside the service.** `SimulationService.cancel_run` (:761) signals the run and stepping checks cancellation (:540), but no production caller is found (`rg -n 'cancel_run\\(' src`), and actual main schema contains no simulate cancel path. `/simulate/async` returns a task_id (`src/api/routes/simulation.py:202`), whereas `run_simulation_background` does not pass that ID into `run_simulation` (:1032), so task and run identifiers can diverge. TaskManager's sticky cancelled status does not itself signal `SimulationRunRecord`. Fix: explicit task-to-run mapping and authenticated cancel route bridging the cooperative token; terminal polling must distinguish cancelled from failed. Acceptance: start actual tiny/slowed bounded job, cancel by returned task ID, observe stepping stop, partial result/cancelled status, correct engine cleanup and no cross-run effect.
3. **Configured engine semaphore is not acquired by generic route/service.** Created as `TaskManager._engine_semaphore` (`src/api/task_manager.py:95`) with property (:220), but `rg -n 'engine_semaphore' src/api` returns only creation/property, not a consumer. Generic `/simulate/async` queues BackgroundTasks directly (:212), bypassing the advertised MAX_CONCURRENT_ENGINES policy. This is a source wiring defect; no resource-exhaustion flood was executed. AnyIO's separate thread limiter still bounds general threads and should not be described as absent. Fix: acquire/release engine-slot lifecycle around actual job; bounded queue and busy/retry contract. Acceptance: concurrent harmless jobs cannot exceed configured native-engine slots, including failures/cancellation.

### Separately Deployed Ingestion API Is Not Mounted in Main API

Main app schema has no `motion-pipeline` path; source auto-discovers `src/api/routes` (`src/api/route_registry.py:371`), while CIR routes are registered only in separate `create_app()` (`src/shared/python/motion_pipeline/api.py:406`, explicit run URL :381). Documentation at `docs/motion_pipeline/README.md:12` gives a separate uvicorn factory launch. Thus absence from main server is a **deployment/entrypoint boundary**, not automatically a broken endpoint. But main `src/api/routes/motion_capture.py:501` refers to `POST /api/v1/motion-pipeline/run` as if it were a readily available companion route; users of a single main-server deployment need a clear separate-service URL or an explicitly approved mount. Do not conflate C3D marker ingestion (works on main) with modern MatchingPlant qualification.

### Readiness and Optional Features: Correct Interpretation

- Main `/readyz` requires state attributes, not a completed engine solve (`src/api/routes/observability.py:43`); its `Readiness.ready` means no required state attribute missing (:29), even when optional features are unavailable. This is useful infrastructure readiness, not scientific feature certification.
- Real startup logged **MediaPipe absent**, video disabled; **scikit-learn absent**, RAG limited. Ollama adapter initialized but no Ollama inference call was made; localhost adapter creation is not an available-model receipt.
- Manifest discovery logged provider models from **`/workspace/Tools/model_pack.yaml`**, the installed editable sibling. This environment has sibling integration, so the observed manifest does not prove a clean **pinned-only** `vendor/ud-tools` installation produces identical tiles. Pin/sibling modes need separate reproducibility receipts; do not silently certify both from this run.
- Generating main OpenAPI emitted a duplicate Operation ID warning for diagnostics alias. Routes still served, but generated-client naming stability should be validated separately; no client-generation failure was reproduced here.

### Probe Script Sources

Full scripts remain `/tmp/upstream-api-startup-probe.py` and `/tmp/upstream-api-native-probe.py`; parent can copy their content into an evidence appendix if needed. Both construct temporary directories, set supported DB/output overrides before importing application modules, generate a process-local development key without logging it, use real FastAPI TestClient lifespan, and print only status/keys/schema counts. No actual secret values or full process environment were printed. No tests, app code, model assets, package declarations, or lockfiles were modified.
