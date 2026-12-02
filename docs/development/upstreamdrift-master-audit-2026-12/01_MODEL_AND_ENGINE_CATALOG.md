# Model and Engine Catalog

Audited commit: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. `origin/main` fetched and equals HEAD. All source citations in this dossier refer to this SHA. Audit date: 2026-12-01 (America/Los_Angeles).

Status: evidence pass complete; native-engine and global CI artifact limitations are recorded below and in dossier 05. Static evidence is not native-runtime qualification; absent SDK results are **unverified in container**. No production code, PRs, or GitHub issues changed.

## Coverage and Status Rules

Whole-tree discovery used `git ls-files -z`: 24671 tracked paths; AST parsed 5982 Python files under `src/` and `scripts/`; 0 parse failures. These counts describe discovery, **not exhaustive semantic review**. `runnable` requires a successful native check; `partial` means implemented but qualification incomplete here; `stub` is explicitly synthetic; `duplicate` requires matching content. An unavailable SDK is not evidence that a model is broken. Test references below show source coverage candidates, not executed coverage percentages.

## Authoritative Engine × Model Packages

Authority: `src/config/engine_model_inventory.json:1`; runtime qualification contract: `src/engines/model_inventory.py:1`. `ready` below is the repository declaration, not this audit’s native result. Full handedness/up-axis/facing are often absent from the ledger’s `frames` field and must be checked at the adapter boundary.

| Package | Audit Status / Declared Status | Source or Generated Path | Frame Declaration | Contact Declaration | Test Coverage Candidate |
|---|---|---|---|---|---|
| mujoco/driver (`src/config/engine_model_inventory.json:45`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_driver.json`; `src.engines.physics_engines.mujoco.python.full_body_mjcf:export_full_body_mjcf` | specification body frames; MuJoCo sites for FK | `{"law": "hunt_crossley_shared", "spheres": "spec.contact.spheres"}` | `tests/unit/test_mujoco_physics_engine.py:1` |
| mujoco/iron (`src/config/engine_model_inventory.json:80`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_iron7.json`; `src.engines.physics_engines.mujoco.python.full_body_mjcf:export_full_body_mjcf` | specification body frames; MuJoCo sites for FK | `{"law": "hunt_crossley_shared", "spheres": "spec.contact.spheres"}` | `tests/unit/test_mujoco_physics_engine.py:1` |
| mujoco/legacy-golfer (`src/config/engine_model_inventory.json:115`) | partial / experimental; unverified in container unless native result below | `src/engines/physics_engines/mujoco/models/generated/golfer.xml`; `None` | MuJoCo world / body | `null` | `tests/unit/test_mujoco_physics_engine.py:1` |
| drake/driver (`src/config/engine_model_inventory.json:147`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_driver.json`; `src.shared.python.model_generation.export.model_bundle:export_model_bundle` | URDF link frames from shared document | `{"law": "hunt_crossley_shared"}` | `tests/engines/physics_engines/test_drake_engine.py:1` |
| drake/iron (`src/config/engine_model_inventory.json:179`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_iron7.json`; `src.shared.python.model_generation.export.model_bundle:export_model_bundle` | URDF link frames from shared document | `{"law": "hunt_crossley_shared"}` | `tests/engines/physics_engines/test_drake_engine.py:1` |
| drake/legacy-golfer (`src/config/engine_model_inventory.json:211`) | partial / experimental; unverified in container unless native result below | `src/engines/physics_engines/drake/models/generated/golfer.urdf`; `None` | URDF | `null` | `tests/engines/physics_engines/test_drake_engine.py:1` |
| pinocchio/driver (`src/config/engine_model_inventory.json:243`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_driver.json`; `src.shared.python.model_generation.export.model_bundle:export_model_bundle` | URDF link frames from shared document | `{"law": "hunt_crossley_shared"}` | `tests/engines/physics_engines/test_pinocchio_engine.py:1` |
| pinocchio/iron (`src/config/engine_model_inventory.json:275`) | partial / ready; unverified in container unless native result below | `docs/development/full_body_models/full_body_spec_anthro_iron7.json`; `src.shared.python.model_generation.export.model_bundle:export_model_bundle` | URDF link frames from shared document | `{"law": "hunt_crossley_shared"}` | `tests/engines/physics_engines/test_pinocchio_engine.py:1` |
| pinocchio/legacy-golfer (`src/config/engine_model_inventory.json:307`) | partial / experimental; unverified in container unless native result below | `src/engines/physics_engines/pinocchio/models/generated/golfer.urdf`; `None` | URDF | `null` | `tests/engines/physics_engines/test_pinocchio_engine.py:1` |
| opensim/driver (`src/config/engine_model_inventory.json:339`) | partial / ready; unverified in container unless native result below | `src/engines/physics_engines/opensim/models/generated/full_body_anthro_driver.osim`; `src.engines.physics_engines.opensim.python.full_body_osim` | OpenSim body frames; 34 tour markers | `{"law": "hunt_crossley", "spheres": 6}` | `tests/engines/physics_engines/test_opensim_engine.py:1` |
| opensim/iron (`src/config/engine_model_inventory.json:374`) | partial / ready; unverified in container unless native result below | `src/engines/physics_engines/opensim/models/generated/full_body_anthro_iron7.osim`; `src.engines.physics_engines.opensim.python.full_body_osim` | OpenSim body frames; 34 tour markers | `{"law": "hunt_crossley", "spheres": 6}` | `tests/engines/physics_engines/test_opensim_engine.py:1` |
| opensim/native-golf-humanoid (`src/config/engine_model_inventory.json:409`) | partial / experimental; unverified in container unless native result below | `src/engines/physics_engines/opensim/models/golf_humanoid.osim`; `scripts/build_humanoid_osim.py` | Rajagopal OpenSense coordinates | `null` | `tests/engines/physics_engines/test_opensim_engine.py:1` |
| myosuite/driver (`src/config/engine_model_inventory.json:457`) | partial / ready; unverified in container unless native result below | `shared/models/myosuite/golf/body/golfer_myobody_driver.xml`; `src.engines.physics_engines.myosuite.python.golfer_scene:generate_golfer_scene` | myo_sim myobody_simpleupper @ 33f3ded946f5 + dual-grip club | `{"law": "hunt_crossley_coulomb_shared", "spheres": "four_foot_markers_contype0", "note": "Spheres are non-colliding markers for the shared contact law; stock MuJoCo contact is not claimed equivalent."}` | `tests/engines/physics_engines/test_myosuite_engine.py:1` |
| myosuite/iron (`src/config/engine_model_inventory.json:511`) | partial / ready; unverified in container unless native result below | `shared/models/myosuite/golf/body/golfer_myobody_iron.xml`; `src.engines.physics_engines.myosuite.python.golfer_scene:generate_golfer_scene` | myo_sim myobody_simpleupper @ 33f3ded946f5 + dual-grip club | `{"law": "hunt_crossley_coulomb_shared", "spheres": "four_foot_markers_contype0", "note": "Spheres are non-colliding markers for the shared contact law; stock MuJoCo contact is not claimed equivalent."}` | `tests/engines/physics_engines/test_myosuite_engine.py:1` |
| simscape/driver (`src/config/engine_model_inventory.json:565`) | partial / ready; unverified in container unless native result below | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`; `None` | Simscape Multibody body frames | `{"law": "simscape_contact"}` | No name-matched test; not proof of absence |
| simscape/iron (`src/config/engine_model_inventory.json:605`) | partial / ready; unverified in container unless native result below | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`; `None` | Simscape Multibody body frames | `{"law": "simscape_contact"}` | No name-matched test; not proof of absence |
## Tracked Native Model Assets

This is the complete tracked `src/` XML/URDF/SDF/OpenSim asset discovery. XML includes possible non-model configuration; root tags distinguish candidates. The line-1 citation locates the asset; it does not establish physical validity.

| Asset | Root Tag | Status |
|---|---|---|
| `src/engines/physics_engines/drake/models/generated/golfer.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/models/generated/golfer.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/models/simple_pendulum.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/myo_sim/arm/myoarm_simple.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/myo_sim/body/myobody.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/myo_sim/body/myoupperbody.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/keyframes.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/left_hand.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/right_hand.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_both.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_left.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_right.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/left_hand.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/right_hand.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/scene_left.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/scene_right.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/engines/physics_engines/opensim/models/generated/full_body_anthro_driver.osim:1` | `ParseError` | partial — native qualification unverified in container |
| `src/engines/physics_engines/opensim/models/generated/full_body_anthro_iron7.osim:1` | `ParseError` | partial — native qualification unverified in container |
| `src/engines/physics_engines/opensim/models/golf_humanoid.osim:1` | `OpenSimDocument` | partial — native qualification unverified in container |
| `src/engines/physics_engines/opensim/models/golf_humanoid_scaled.osim:1` | `OpenSimDocument` | partial — native qualification unverified in container |
| `src/engines/physics_engines/pinocchio/models/generated/golfer.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/engines/physics_engines/pinocchio/models/generated/golfer_ik.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/models/opensim/examples/pendulum_1dof.osim:1` | `OpenSimDocument` | partial — native qualification unverified in container |
| `src/shared/python/model_generation/library/bundled/mujoco_humanoid/humanoid.xml:1` | `mujoco` | partial — native qualification unverified in container |
| `src/shared/python/model_generation/library/bundled/quadruped/quadruped.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/python/model_generation/library/bundled/simple_arm/arm.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/python/model_generation/library/bundled/simple_humanoid/humanoid.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/python/optimization/examples/two_link_arm.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/urdf/arm.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/urdf/golf_clubs/driver/driver.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/urdf/golf_clubs/putter/pendulum_putter.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/urdf/golf_clubs/putter/pendulum_robot_base.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/shared/urdf/simple_humanoid.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/tools/model_explorer/bundled_assets/human_models/human_subject_with_meshes/humanSubjectWithMesh.urdf:1` | `robot` | partial — native qualification unverified in container |
| `src/tools/model_explorer/bundled_assets/human_models/human_subject_with_meshes/model.urdf:1` | `robot` | partial — native qualification unverified in container |
## Simulation Classes and Entry Points

AST discovery: engine/backend classes, engine-directory `main` functions and module main guards, and declared project console scripts. Auxiliary CLI guards outside engine paths are included separately below. Frame/contact qualification follows the package or engine contract, not the CLI wrapper.

| Symbol / Entry | Exact Source | Status |
|---|---|---|
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/calibrate_club_target_to_sim.py:207` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/compare_simulated_club_motion.py:173` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/create_reference_body_state.py:46` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/evaluate_matching_workflow.py:807` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/export_torque_polynomials.py:210` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/extract_club_datasets.py:225` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/frame_search_replay_diagnostics.py:368` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/optimize_body_kinematics_for_club.py:185` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/optimize_torques_for_desired_kinematics.py:197` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/prepare_club_target_trajectory.py:120` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/prepare_frame_by_frame_search.py:329` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/replay_matching_workflow.py:395` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/run_matching_pareto_sweep.py:543` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/slice_club_target.py:125` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/two_stage_runner.py:100` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/MachineLearning/validate_club_calibration.py:617` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/tools/runner_decision.py:331` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/golf_gui_r0/golf_main_application.py:734` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/golf_gui_r0/golf_visualizer_implementation.py:12` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/detailed_data_analysis.py:163` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_gui_application.py:284` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/golf_wiffle_main.py:763` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Simscape Multibody Data Plotters/Python Version/integrated_golf_gui_r0/wiffle_data_loader.py:655` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/c3d_viewer.py:725` | partial — implementation discovered, runtime unverified |
| `RendererBackend` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_backend.py:22` | partial — implementation discovered, runtime unverified |
| `Viewer3DBackendDecision` | `src/engines/Simscape_Multibody_Models/3D_Golf_Model/python/src/apps/ui/tabs/viewer_3d_backend.py:30` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/Simscape_Multibody_Models/python/tour_checkpoints.py:91` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/lower_body_model/launch_pyqt6.py:390` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/lower_body_model/main.py:15` | partial — implementation discovered, runtime unverified |
| `LowerBodySimulator` | `src/engines/lower_body_model/simulator.py:11` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/pendulum_models/python/pendulum_launcher.py:23` | partial — implementation discovered, runtime unverified |
| `DrakePhysicsEngine` | `src/engines/physics_engines/drake/python/drake_physics_engine.py:88` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/drake/python/full_body_fit.py:652` | partial — implementation discovered, runtime unverified |
| `GolfModelParams` | `src/engines/physics_engines/drake/python/src/drake_golf_model.py:64` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/drake/python/src/drake_gui_app.py:604` | partial — implementation discovered, runtime unverified |
| `GolfModelParams` | `src/engines/physics_engines/drake/python/src/drake_gui_app.py:74` | partial — implementation discovered, runtime unverified |
| `JaxSimBackend` | `src/engines/physics_engines/jaxsim/jaxsim_backend.py:40` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/add_defusedxml_to_robotics_env.py:143` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/add_qt_dependencies.py:129` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/dump_names.py:10` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/example_dynamic_stance.py:324` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/example_golf_swing.py:118` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/example_humanoid.py:12` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/inspect_geoms.py:10` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/inspect_humanoid.py:10` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/measure_height.py:10` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker/verify_dm_control.py:11` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/docker_test_dependencies.py:140` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/examples/example_featherstone_algorithms.py:40` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/examples/example_screw_theory.py:17` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/golf_suite_launcher.py:179` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/humanoid_launcher.py:301` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/__main__.py:382` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/cli_runner.py:321` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_joint_analysis.py:225` | partial — implementation discovered, runtime unverified |
| `MuJoCoPhysicsEngine` | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py:66` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/mujoco/rebuild_docker.py:52` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/myosuite/python/__main__.py:22` | partial — implementation discovered, runtime unverified |
| `MyoSuitePhysicsEngine` | `src/engines/physics_engines/myosuite/python/myosuite_physics_engine.py:42` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/myosuite/python/myosuite_physics_engine.py:99` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/myosuite/python/replay.py:540` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/full_body_osim.py:893` | partial — implementation discovered, runtime unverified |
| `BushingGripSimulator` | `src/engines/physics_engines/opensim/python/grip_bushing_sim.py:234` | partial — implementation discovered, runtime unverified |
| `ContactGripSimulator` | `src/engines/physics_engines/opensim/python/grip_contact_osim_sim.py:329` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/msk_club_calibration.py:536` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/opensim_force_recording.py:152` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/opensim_gui.py:708` | partial — implementation discovered, runtime unverified |
| `OpenSimPhysicsEngine` | `src/engines/physics_engines/opensim/python/opensim_physics_engine.py:66` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/spine/distribution_sensitivity.py:749` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/spine/study.py:708` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/opensim/python/tour_matching/cli.py:377` | partial — implementation discovered, runtime unverified |
| `GolfModelVariant` | `src/engines/physics_engines/opensim/python/tour_matching/model_variants.py:203` | partial — implementation discovered, runtime unverified |
| `GolfModelAdapter` | `src/engines/physics_engines/opensim/python/tour_matching/model_variants.py:311` | partial — implementation discovered, runtime unverified |
| `NativeEffortBackend` | `src/engines/physics_engines/opensim/python/tour_matching/native_muscle_effort_runtime.py:33` | partial — implementation discovered, runtime unverified |
| `_OpenSimNativeEffortBackend` | `src/engines/physics_engines/opensim/python/tour_matching/native_muscle_effort_runtime.py:142` | partial — implementation discovered, runtime unverified |
| `PendulumPhysicsEngine` | `src/engines/physics_engines/pendulum/python/pendulum_physics_engine.py:36` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/candidate_playback.py:40` | partial — implementation discovered, runtime unverified |
| `BackendType` | `src/engines/physics_engines/pinocchio/python/dtack/backends/backend_factory.py:23` | partial — implementation discovered, runtime unverified |
| `BackendFactory` | `src/engines/physics_engines/pinocchio/python/dtack/backends/backend_factory.py:31` | partial — implementation discovered, runtime unverified |
| `MuJoCoBackend` | `src/engines/physics_engines/pinocchio/python/dtack/backends/mujoco_backend.py:21` | partial — implementation discovered, runtime unverified |
| `PINKBackend` | `src/engines/physics_engines/pinocchio/python/dtack/backends/pink_backend.py:35` | partial — implementation discovered, runtime unverified |
| `PinocchioBackend` | `src/engines/physics_engines/pinocchio/python/dtack/backends/pinocchio_backend.py:62` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/dtack/gui/main_window.py:514` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/full_body_fit.py:926` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui.py:451` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/pinocchio_golf/poly_torque_util.py:42` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/python/pinocchio_golf/ui/main_window.py:215` | partial — implementation discovered, runtime unverified |
| `PinocchioPhysicsEngine` | `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:80` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/physics_engines/pinocchio/scripts/verify_pipeline.py:19` | partial — implementation discovered, runtime unverified |
| `main` | `src/engines/pinocchio/benchmarks/aba_timing.py:96` | partial — implementation discovered, runtime unverified |
| `PhysicsEngineProtocol` | `src/engines/protocols.py:23` | partial — implementation discovered, runtime unverified |
| `_ODEPhysicsEngineAdapter` | `src/shared/python/data_io/dataset_generator/adapters.py:202` | partial — implementation discovered, runtime unverified |
| `BasePhysicsEngine` | `src/shared/python/engine_core/base_physics_engine.py:84` | partial — implementation discovered, runtime unverified |
| `PhysicsEngine` | `src/shared/python/engine_core/interfaces.py:73` | partial — implementation discovered, runtime unverified |
| `MockPhysicsEngine` | `src/shared/python/engine_core/mock_engine.py:47` | stub |
| `PhysicsEngineProtocol` | `src/shared/python/physics/terrain_engine.py:50` | partial — implementation discovered, runtime unverified |
| `upstream-drift = launch_upstream_drift:main` | `pyproject.toml:376` | partial — CLI discovery |
| `sidekick = sidekick.__main__:main` | `pyproject.toml:380` | partial — CLI discovery |
| `ud-sim = src.sim_run.cli:main` | `pyproject.toml:382` | partial — CLI discovery |
| `ud-sim-mcp = src.sim_run.mcp:main` | `pyproject.toml:384` | partial — CLI discovery |
## Additional Module Main Guards

Complete AST-indexed main-guard discovery outside engine directories; these are entry candidates, not all physics launchers.

- `scripts/_add_audit_tiles.py:227`
- `scripts/_extract_dims.py:49`
- `scripts/_urdf_campaign_issues.py:91`
- `scripts/_urdf_dedup_guards.py:76`
- `scripts/address_foot_progression_engines.py:528`
- `scripts/address_knee_engine_check.py:255`
- `scripts/agent-check-hook-bridge.py:161`
- `scripts/allocate_swing_torques.py:189`
- `scripts/analyze_completist_data.py:495`
- `scripts/apply_de_leva_whole_rows.py:266`
- `scripts/apply_tibial_torsion.py:77`
- `scripts/architecture_map_contract.py:183`
- `scripts/assess_repository.py:523`
- `scripts/assets/source_asset_inventory.py:230`
- `scripts/audit_optimization_effort.py:115`
- `scripts/audit_solver_convergence_9967.py:192`
- `scripts/automerge_guard.py:968`
- `scripts/benchmark_capture_responsiveness.py:139`
- `scripts/benchmark_mjx_knot_solvers.py:411`
- `scripts/benchmark_reference_sampling.py:96`
- `scripts/benchmarks/loop_nullspace_closure_alternatives.py:138`
- `scripts/benchmarks/loop_nullspace_solvers.py:103`
- `scripts/build_humanoid_models.py:419`
- `scripts/build_humanoid_osim.py:361`
- `scripts/capture_character_builder_screenshots.py:109`
- `scripts/check_agent_docs_consistency.py:301`
- `scripts/check_alembic_drift.py:82`
- `scripts/check_core_install_isolation.py:72`
- `scripts/check_coverage_gates.py:396`
- `scripts/check_declared_route_producers.py:252`
- `scripts/check_dependency_direction.py:174`
- `scripts/check_design_manual_governance.py:445`
- `scripts/check_doc_catalog.py:146`
- `scripts/check_doc_size_budget.py:142`
- `scripts/check_docs_governance.py:311`
- `scripts/check_document_title_case.py:360`
- `scripts/check_duplicates.py:148`
- `scripts/check_engine_loaders.py:116`
- `scripts/check_engine_tiers.py:119`
- `scripts/check_fleet_merge_settings.py:158`
- `scripts/check_forbidden_artifacts.py:123`
- `scripts/check_formatter_guidance.py:143`
- `scripts/check_github_actions_pinned.py:127`
- `scripts/check_heavy_dep_parity.py:151`
- `scripts/check_integrations.py:372`
- `scripts/check_launcher_logo_families.py:288`
- `scripts/check_local_only_workflows.py:195`
- `scripts/check_module_size_budget.py:270`
- `scripts/check_mypy_exclusion_budget.py:473`
- `scripts/check_native_engine_imports.py:122`
- `scripts/check_no_print_calls.py:164`
- `scripts/check_provider_compatibility.py:72`
- `scripts/check_pytest_intree_testpaths.py:78`
- `scripts/check_root_clutter.py:133`
- `scripts/check_spec_paths.py:189`
- `scripts/check_system_health.py:152`
- `scripts/check_test_layout.py:207`
- `scripts/check_vendor_updates.py:298`
- `scripts/check_version_consistency.py:575`
- `scripts/check_workflow_inventory.py:273`
- `scripts/check_workflow_run_trust_boundary.py:158`
- `scripts/check_workflows_no_silent_failures.py:105`
- `scripts/chore/patch_analyzers.py:129`
- `scripts/ci/apply_fleet_merge_queue_settings.py:118`
- `scripts/ci/archive_devlog_with_headroom.py:82`
- `scripts/ci/assert_checkout_complete.py:198`
- `scripts/ci/assert_required_parity_ran.py:133`
- `scripts/ci/audit_suite_marker_reach.py:155`
- `scripts/ci/audit_workflow_cancellation_semantics.py:218`
- `scripts/ci/bootstrap_conformance_deps.py:174`
- `scripts/ci/capture_web_force_overlay_screenshot.py:257`
- `scripts/ci/check_adr_numbering.py:68`
- `scripts/ci/check_architecture_budget.py:689`
- `scripts/ci/check_clean_install_smoke.py:226`
- `scripts/ci/check_config_secret_separation.py:224`
- `scripts/ci/check_deleted_test_files.py:333`
- `scripts/ci/check_dockerfile_contracts.py:387`
- `scripts/ci/check_dry_duplication_gate.py:574`
- `scripts/ci/check_engine_test_floor.py:68`
- `scripts/ci/check_error_handling_ratchet.py:214`
- `scripts/ci/check_file_size_budget.py:253`
- `scripts/ci/check_gitignore_dotenv.py:31`
- `scripts/ci/check_gui_thread_blocking_ratchet.py:157`
- `scripts/ci/check_hardcoded_style_ratchet.py:159`
- `scripts/ci/check_leaderboard_freshness.py:136`
- `scripts/ci/check_lod.py:373`
- `scripts/ci/check_motion_runtime.py:637`
- `scripts/ci/check_no_engine_loader.py:333`
- `scripts/ci/check_phantom_guard_paths.py:390`
- `scripts/ci/check_pinocchio_dynamics_api.py:64`
- `scripts/ci/check_pip_audit_waivers.py:190`
- `scripts/ci/check_pr_diff_size.py:242`
- `scripts/ci/check_private_path_leaks.py:172`
- `scripts/ci/check_python_version_coherence.py:252`
- `scripts/ci/check_rust_parity_wheel_gates.py:149`
- `scripts/ci/check_spec_changelog_duplicates.py:262`
- `scripts/ci/check_spec_freshness.py:142`
- `scripts/ci/check_subsystem_status.py:209`
- `scripts/ci/check_suite_marker_ratchet.py:226`
- `scripts/ci/check_suite_marker_reach.py:139`
- `scripts/ci/check_suppression_ratchet.py:157`
- `scripts/ci/check_tauri_capabilities.py:98`
- `scripts/ci/check_todo_discipline.py:138`
- `scripts/ci/check_tutorial_imports.py:113`
- `scripts/ci/check_unit_gate_quarantine.py:269`
- `scripts/ci/check_unrun_suite_exclusions.py:208`
- `scripts/ci/check_urdf_layering.py:167`
- `scripts/ci/check_ux_coverage_ratchet.py:188`
- `scripts/ci/check_version_consistency.py:104`
- `scripts/ci/check_workflow_contexts.py:121`
- `scripts/ci/check_workflow_pytest_paths.py:56`
- `scripts/ci/ci_lane_quarantine.py:248`
- `scripts/ci/classify_event_tier.py:103`
- `scripts/ci/docker_feature_probe.py:123`
- `scripts/ci/export_pinocchio_force_overlay_evidence.py:370`
- `scripts/ci/export_video_force_overlay_evidence.py:350`
- `scripts/ci/generate_portfolio_demo_output.py:204`
- `scripts/ci/image_content_size.py:133`
- `scripts/ci/import_built_rust_wheels.py:166`
- `scripts/ci/opensim_workflow_triage.py:403`
- `scripts/ci/package_coverage_ratchet.py:269`
- `scripts/ci/prepare_rust_environment.py:57`
- `scripts/ci/pytest_fast_tier_module_selection.py:228`
- `scripts/ci/qualify_checkout_depth.py:182`
- `scripts/ci/reconcile_development_log_active_pr_states.py:255`
- `scripts/ci/rehydrate_docker_context.py:172`
- `scripts/ci/require_junit_test_passed.py:127`
- `scripts/ci/restore_shot_pattern_illustrated_figures.py:283`
- `scripts/ci/run_actionlint.py:144`
- `scripts/ci/run_code_quality_check.py:166`
- `scripts/ci/run_full_mypy_baseline.py:318`
- `scripts/ci/run_mypy.py:120`
- `scripts/ci/run_native_engine_lane.py:822`
- `scripts/ci/shared_buildkit.py:248`
- `scripts/ci/start_api_server.py:125`
- `scripts/ci/ud_sim_headless_smoke.py:190`
- `scripts/ci/validate_committed_evidence.py:57`
- `scripts/ci/verify_impact_explorer_bundle.py:237`
- `scripts/ci/verify_installation.py:417`
- `scripts/ci/verify_release_artifacts.py:215`
- `scripts/classify_ci_changes.py:220`
- `scripts/compact_swing_dataset.py:713`
- `scripts/companion_catalog.py:1117`
- `scripts/companion_evidence.py:953`
- `scripts/companion_publication.py:993`
- `scripts/companion_workflow_tasks.py:447`
- `scripts/companion_workflows.py:867`
- `scripts/compare_clubhead_traces.py:146`
- `scripts/compare_optimization_bundles.py:115`
- `scripts/compute_segment_net_power_limits.py:87`
- `scripts/config/coverage_enforcer.py:241`
- `scripts/config/generate_untested_dashboard.py:49`
- `scripts/create_cropped_robot_icon.py:59`
- `scripts/create_favicon.py:50`
- `scripts/create_high_quality_favicon.py:54`
- `scripts/create_issues_from_assessment.py:146`
- `scripts/create_windows_optimized_icon.py:60`
- `scripts/db_migrate.py:237`
- `scripts/demo_surrogate_match.py:723`
- `scripts/diagnose_address_leg_yaw.py:312`
- `scripts/diagnose_candidate100_plateau.py:85`
- `scripts/diagnose_clubhead_speed.py:287`
- `scripts/diagnose_icon_quality.py:84`
- `scripts/diagnose_initial_state.py:137`
- `scripts/diagnose_input_pose.py:221`
- `scripts/diagnose_mocap_camera_rig.py:194`
- `scripts/diagnostics/frozen_capture_trc.py:218`
- `scripts/diagnostics/native_path_work.py:216`
- `scripts/diagnostics/native_pelvis_geometry.py:305`
- `scripts/diagnostics/native_pelvis_registration.py:165`
- `scripts/diagnostics/native_runtime_identity.py:233`
- `scripts/docker/explorer_cli.py:526`
- `scripts/docker/install_features.py:335`
- `scripts/docs/build_manual_toc.py:150`
- `scripts/export_player_models.py:791`
- `scripts/export_putt_scene.py:58`
- `scripts/export_simscape_appearance.py:356`
- `scripts/export_simscape_grip_contact_inputs.py:61`
- `scripts/export_simscape_grip_kernel.py:74`
- `scripts/export_simscape_grip_topology.py:88`
- `scripts/f02_native_manifold_receipt.py:213`
- `scripts/f03_native_marker_receipt.py:202`
- `scripts/f04_native_coupling_receipt.py:278`
- `scripts/f05_native_paired_receipt.py:170`
- `scripts/f05b_native_paired_receipt.py:204`
- `scripts/f05c_native_tangent_receipt.py:177`
- `scripts/f05d_native_manifold_receipt.py:251`
- `scripts/f05e_native_activation_receipt.py:205`
- `scripts/fetch_myofullbody.py:46`
- `scripts/finalize_comprehensive_assessment.py:213`
- `scripts/finalize_golfer_delivery.py:429`
- `scripts/find_stubs.py:144`
- `scripts/foot_progression_report.py:82`
- `scripts/fork_pr_runner_guard.py:283`
- `scripts/gen_monolith_register.py:156`
- `scripts/generate_affine_drift_theory_links.py:189`
- `scripts/generate_agent_hook_adapters.py:75`
- `scripts/generate_appearance_defaults_ts.py:54`
- `scripts/generate_assessment_summary.py:284`
- `scripts/generate_barbell_squat_evidence.py:184`
- `scripts/generate_capability_atlas.py:70`
- `scripts/generate_capability_baseline.py:298`
- `scripts/generate_club_head_assets.py:103`
- `scripts/generate_docs_map.py:226`
- `scripts/generate_engine_matrix.py:498`
- `scripts/generate_feature_parity_matrix.py:155`
- `scripts/generate_fresh_assessment.py:116`
- `scripts/generate_glyph_set_examples.py:137`
- `scripts/generate_golfer_reference_specs.py:79`
- `scripts/generate_grip_builder_goldens.py:89`
- `scripts/generate_industrial_readiness_index.py:283`
- `scripts/generate_launch_monitor_contract.py:153`
- `scripts/generate_lift_bundle.py:261`
- `scripts/generate_matched_swing_status.py:535`
- `scripts/generate_mocap_user_guide.py:136`
- `scripts/generate_model_matching_status.py:163`
- `scripts/generate_myosuite_parity_receipt.py:142`
- `scripts/generate_opencv_glyph_example.py:169`
- `scripts/generate_reference_calibration_guide.py:29`
- `scripts/generate_sim_run_mcp_inventory.py:143`
- `scripts/generate_studio_attribution.py:148`
- `scripts/generate_studio_greens.py:125`
- `scripts/generate_studio_impact.py:131`
- `scripts/generate_studio_sg.py:217`
- `scripts/generate_studio_units.py:106`
- `scripts/generate_todo_fixme_register.py:50`
- `scripts/generate_ui_api_types.py:324`
- `scripts/golfer_reviewed_digest.py:94`
- `scripts/grip/grip_loss_offline_report.py:98`
- `scripts/grip/grip_size_sweep.py:89`
- `scripts/grip/grip_style_parity_report.py:308`
- `scripts/grip/mujoco_grip_margin_swing_receipt.py:98`
- `scripts/grip/mujoco_mu_crit_calibration.py:48`
- `scripts/grip/opensim_net_moment_diagnosis.py:144`
- `scripts/grip_closure_report.py:100`
- `scripts/ground_support/check_receipt_canonical_match.py:40`
- `scripts/historical_capture.py:217`
- `scripts/inspect_drake_vs_simscape.py:199`
- `scripts/inspect_opensim_vs_simscape.py:191`
- `scripts/inspect_pinocchio_vs_simscape_poses.py:209`
- `scripts/install_spec_merge_driver.py:197`
- `scripts/jaxsim/check_jaxsim_pin.py:109`
- `scripts/jaxsim/plot_parameter_sensitivity.py:204`
- `scripts/launch_simulation_viewer.py:196`
- `scripts/legal/check_license_ledger.py:123`
- `scripts/lifting/render_pack_stills.py:51`
- `scripts/lifting/run_pack_parity_baseline.py:85`
- `scripts/maintain_workflows.py:50`
- `scripts/match_pinocchio_c3d.py:644`
- `scripts/matlab/materialize_ms61_topology_receipts.py:331`
- `scripts/matlab/materialize_run102_candidate_package.py:111`
- `scripts/measure_lift_bar_path_parity.py:151`
- `scripts/measure_lift_kinetics_parity.py:140`
- `scripts/measure_loaded_foot_tracking.py:216`
- `scripts/measure_opensim_lift_ik_id.py:114`
- `scripts/measure_opensim_lift_joint_reactions.py:636`
- `scripts/measure_opensim_lift_muscles.py:545`
- `scripts/measure_opensim_predictive_deadlift.py:657`
- `scripts/migrate_api_keys.py:366`
- `scripts/mirror_spec_left_hip.py:133`
- `scripts/mirror_spec_right_knee.py:64`
- `scripts/model_matching_trend.py:127`
- `scripts/motion_capture/camera_subsets_evidence.py:144`
- `scripts/motion_capture/sparse_fit_evidence.py:211`
- `scripts/motion_capture/upper_body_planarity_receipt.py:160`
- `scripts/msk_turn_audit.py:202`
- `scripts/myosuite_neck_flexion_sign.py:130`
- `scripts/mypy_autofix_agent.py:753`
- `scripts/neural_motion/ml_ws5_record_corpus_receipt.py:206`
- `scripts/nsx_salvage_inventory.py:189`
- `scripts/opensim/analyze_retained_activation_residual.py:620`
- `scripts/opensim/derive_generic_shoulder_lamina.py:90`
- `scripts/opensim/emit_buet_hamner_assembly_receipt.py:42`
- `scripts/opensim/emit_zero_custom_mtp_receipt.py:51`
- `scripts/opensim/emit_zero_mtp_receipt.py:71`
- `scripts/opensim/triangle_lamina_provider_worker.py:86`
- `scripts/opensim_address_foot_progression.py:77`
- `scripts/opensim_scaling_check.py:100`
- `scripts/package_golfer_delivery.py:336`
- `scripts/packaging/build_sidekick_binary.py:198`
- `scripts/packaging/pinned_tools_provenance.py:75`
- `scripts/packaging/resolve_tools_gitlink_sha.py:110`
- `scripts/packaging/sidekick_binary_entrypoint.py:5`
- `scripts/plot_swing_wrist_readout.py:143`
- `scripts/post_spec_reminder.py:268`
- `scripts/pragmatic_programmer_review.py:272`
- `scripts/pre_push_agent_check.py:57`
- `scripts/pre_push_hook.py:37`
- `scripts/pre_push_scope.py:161`
- `scripts/prepare_golfer_delivery.py:450`
- `scripts/provision_local_embedding_model.py:77`
- `scripts/putting_cross_frontend_golden.py:201`
- `scripts/pytest_quarantine.py:515`
- `scripts/refactor_dry_orthogonality.py:536`
- `scripts/refresh_completist_data.py:72`
- `scripts/refresh_player_skins.py:101`
- `scripts/regenerate_club_face_fixtures.py:406`
- `scripts/remove_icon_backdrops.py:146`
- `scripts/render_address_engine_stills.py:242`
- `scripts/render_best_matches.py:286`
- `scripts/render_cc0_face_detail.py:81`
- `scripts/render_foot_progression_engine_diagrams.py:192`
- `scripts/render_foot_progression_stills.py:161`
- `scripts/render_force_overlay_gallery.py:489`
- `scripts/render_forces_showcase.py:508`
- `scripts/render_golfer_realism_showcase.py:534`
- `scripts/render_hair_styles.py:90`
- `scripts/render_hand_backend_comparison.py:269`
- `scripts/render_hand_backend_roll_evidence.py:284`
- `scripts/render_head_gaze_clips.py:261`
- `scripts/render_head_gaze_engines.py:249`
- `scripts/render_head_visuals.py:91`
- `scripts/render_historical_portraits.py:112`
- `scripts/render_lifting_showcase.py:352`
- `scripts/render_model_appearance.py:113`
- `scripts/render_msk_club.py:444`
- `scripts/render_myofullbody_swing.py:278`
- `scripts/render_osim_ik_states.py:168`
- `scripts/render_osl8_videos.py:92`
- `scripts/render_period_hats.py:84`
- `scripts/render_tiger_2000_comparison.py:666`
- `scripts/render_watson_1980.py:69`
- `scripts/replay_pinocchio_in_mujoco.py:56`
- `scripts/report_back_squat_trajectory_metrics.py:161`
- `scripts/requeue_stalled_merges.py:187`
- `scripts/research/hrg_c3_pelvis_revision.py:133`
- `scripts/research/motionbert_eval.py:333`
- `scripts/research/proximal_distal_energy/articulated_crba_replay_report.py:308`
- `scripts/research/proximal_distal_energy/articulated_crba_requalification.py:357`
- `scripts/research/proximal_distal_energy/articulated_distributed_smoke_registration.py:273`
- `scripts/research/proximal_distal_energy/articulated_uncertainty_study.py:366`
- `scripts/research/proximal_distal_energy/audit_results_chapter.py:127`
- `scripts/research/proximal_distal_energy/audit_transmission_stability.py:93`
- `scripts/research/proximal_distal_energy/audit_uncertainty_stability.py:190`
- `scripts/research/proximal_distal_energy/build_claim_numeric_comparison_evidence.py:80`
- `scripts/research/proximal_distal_energy/claim_adjudication_summary.py:551`
- `scripts/research/proximal_distal_energy/claim_audit.py:789`
- `scripts/research/proximal_distal_energy/claim_evidence_integrity.py:160`
- `scripts/research/proximal_distal_energy/e1b_bounded_torque.py:202`
- `scripts/research/proximal_distal_energy/e1c_impact_sensitivity.py:246`
- `scripts/research/proximal_distal_energy/e1d_parameter_sensitivity.py:249`
- `scripts/research/proximal_distal_energy/e1e_smooth_command_sensitivity.py:238`
- `scripts/research/proximal_distal_energy/external_source_review.py:259`
- `scripts/research/proximal_distal_energy/extract_wscg_charts.py:144`
- `scripts/research/proximal_distal_energy/generate_articulated_shaft_structural_basis.py:70`
- `scripts/research/proximal_distal_energy/grf_source_reconciliation.py:359`
- `scripts/research/proximal_distal_energy/hybrid_system_contract.py:376`
- `scripts/research/proximal_distal_energy/make_advanced_biological_bridge_figures.py:421`
- `scripts/research/proximal_distal_energy/make_articulated_contact_projection_figure.py:76`
- `scripts/research/proximal_distal_energy/make_articulated_drift_contact_attribution_figure.py:119`
- `scripts/research/proximal_distal_energy/make_articulated_forward_contact_figure.py:106`
- `scripts/research/proximal_distal_energy/make_articulated_ground_figure.py:246`
- `scripts/research/proximal_distal_energy/make_articulated_inertia_cross_engine_figure.py:84`
- `scripts/research/proximal_distal_energy/make_articulated_native_constraint_discrepancy_figure.py:132`
- `scripts/research/proximal_distal_energy/make_articulated_shaft_figure.py:214`
- `scripts/research/proximal_distal_energy/make_articulated_slack_figure.py:125`
- `scripts/research/proximal_distal_energy/make_bounded_event_reachability_figure.py:206`
- `scripts/research/proximal_distal_energy/make_closed_state_forward_bridge_figure.py:78`
- `scripts/research/proximal_distal_energy/make_counterfactual_figures.py:210`
- `scripts/research/proximal_distal_energy/make_distributed_grip_figure.py:185`
- `scripts/research/proximal_distal_energy/make_event_topology_robustness_figure.py:251`
- `scripts/research/proximal_distal_energy/make_figures.py:348`
- `scripts/research/proximal_distal_energy/make_force_source_optimization_figure.py:125`
- `scripts/research/proximal_distal_energy/make_forward_contact_validity_horizon_figure.py:105`
- `scripts/research/proximal_distal_energy/make_forward_two_arm_figures.py:402`
- `scripts/research/proximal_distal_energy/make_interaction_force_figures.py:317`
- `scripts/research/proximal_distal_energy/make_joint_matched_proximal_rate_figures.py:103`
- `scripts/research/proximal_distal_energy/make_mechanism_ladder_figures.py:467`
- `scripts/research/proximal_distal_energy/make_moving_base_flexible_figures.py:347`
- `scripts/research/proximal_distal_energy/make_moving_base_modal_shaft_figures.py:281`
- `scripts/research/proximal_distal_energy/make_phase_event_stability_figure.py:97`
- `scripts/research/proximal_distal_energy/make_proximal_acceleration_transfer_figures.py:82`
- `scripts/research/proximal_distal_energy/make_rotating_base_torso_velocity_figures.py:164`
- `scripts/research/proximal_distal_energy/make_scapulothoracic_contact_figures.py:155`
- `scripts/research/proximal_distal_energy/make_shaft_beam_reference_figures.py:226`
- `scripts/research/proximal_distal_energy/make_shaft_contribution_figures.py:414`
- `scripts/research/proximal_distal_energy/make_shoulder_velocity_strategy_figures.py:160`
- `scripts/research/proximal_distal_energy/make_shoulder_velocity_transfer_figures.py:183`
- `scripts/research/proximal_distal_energy/make_spatial_forward_contact_figures.py:387`
- `scripts/research/proximal_distal_energy/make_spatial_full_body_figures.py:275`
- `scripts/research/proximal_distal_energy/make_subject_scaled_closed_contact_figures.py:172`
- `scripts/research/proximal_distal_energy/make_subject_scaled_spatial_geometry_figures.py:156`
- `scripts/research/proximal_distal_energy/make_torque_allocation_preload_figures.py:217`
- `scripts/research/proximal_distal_energy/make_trajectory_control_authority_figure.py:159`
- `scripts/research/proximal_distal_energy/make_transmission_robustness_figures.py:307`
- `scripts/research/proximal_distal_energy/make_two_hand_wscg_figures.py:418`
- `scripts/research/proximal_distal_energy/make_uncertainty_control_figures.py:312`
- `scripts/research/proximal_distal_energy/measured_trajectory_metric_registration.py:396`
- `scripts/research/proximal_distal_energy/measured_trajectory_source_registry.py:258`
- `scripts/research/proximal_distal_energy/migrate_claim_adjudication_v2.py:749`
- `scripts/research/proximal_distal_energy/momentum_question_readiness.py:167`
- `scripts/research/proximal_distal_energy/nonlinear_controller_plant_transport.py:324`
- `scripts/research/proximal_distal_energy/nonlinear_controller_qualification.py:355`
- `scripts/research/proximal_distal_energy/nonlinear_controller_registration.py:398`
- `scripts/research/proximal_distal_energy/optimize_article_pdf.py:141`
- `scripts/research/proximal_distal_energy/optimize_figure_pdfs.py:65`
- `scripts/research/proximal_distal_energy/publication_quality.py:318`
- `scripts/research/proximal_distal_energy/qualify_open_release.py:178`
- `scripts/research/proximal_distal_energy/register_articulated_contact_projection_claims.py:177`
- `scripts/research/proximal_distal_energy/register_articulated_drift_contact_attribution_claims.py:192`
- `scripts/research/proximal_distal_energy/register_articulated_forward_contact_claims.py:175`
- `scripts/research/proximal_distal_energy/register_articulated_ground_claims.py:541`
- `scripts/research/proximal_distal_energy/register_articulated_inertia_claims.py:251`
- `scripts/research/proximal_distal_energy/register_articulated_manufactured_solution_claims.py:249`
- `scripts/research/proximal_distal_energy/register_articulated_native_constraint_discrepancy_claims.py:512`
- `scripts/research/proximal_distal_energy/register_articulated_shaft_claims.py:347`
- `scripts/research/proximal_distal_energy/register_articulated_slack_claims.py:322`
- `scripts/research/proximal_distal_energy/register_bilateral_wrench_identifiability_claims.py:193`
- `scripts/research/proximal_distal_energy/register_bilateral_wrench_sensor_qualification_claims.py:206`
- `scripts/research/proximal_distal_energy/register_bounded_event_reachability_claims.py:391`
- `scripts/research/proximal_distal_energy/register_closed_loop_singularity_margin_claims.py:397`
- `scripts/research/proximal_distal_energy/register_closed_state_forward_bridge_claims.py:205`
- `scripts/research/proximal_distal_energy/register_constraint_internal_force_claims.py:337`
- `scripts/research/proximal_distal_energy/register_distributed_grip_claims.py:299`
- `scripts/research/proximal_distal_energy/register_double_pendulum_identifiability_claims.py:438`
- `scripts/research/proximal_distal_energy/register_event_topology_robustness_claims.py:437`
- `scripts/research/proximal_distal_energy/register_force_source_claims.py:287`
- `scripts/research/proximal_distal_energy/register_forward_contact_validity_horizon_claims.py:247`
- `scripts/research/proximal_distal_energy/register_forward_modal_claims.py:174`
- `scripts/research/proximal_distal_energy/register_frames_biology_claims.py:229`
- `scripts/research/proximal_distal_energy/register_momentum_question_claims.py:192`
- `scripts/research/proximal_distal_energy/register_nonlinear_controller_claims.py:390`
- `scripts/research/proximal_distal_energy/register_numeric_claim_evidence.py:161`
- `scripts/research/proximal_distal_energy/register_phase_event_stability_claims.py:384`
- `scripts/research/proximal_distal_energy/register_proximal_dose_claims.py:164`
- `scripts/research/proximal_distal_energy/register_remaining_claim_reviews.py:503`
- `scripts/research/proximal_distal_energy/register_results_chapter_claims.py:208`
- `scripts/research/proximal_distal_energy/register_subject_scaled_spatial_geometry_claims.py:602`
- `scripts/research/proximal_distal_energy/register_torque_allocation_claims.py:218`
- `scripts/research/proximal_distal_energy/register_trajectory_control_authority_claims.py:371`
- `scripts/research/proximal_distal_energy/register_transmission_claims.py:157`
- `scripts/research/proximal_distal_energy/register_uncertainty_claims.py:206`
- `scripts/research/proximal_distal_energy/release_claim_review.py:525`
- `scripts/research/proximal_distal_energy/run_advanced_biological_bridge.py:201`
- `scripts/research/proximal_distal_energy/run_articulated_contact_projection.py:29`
- `scripts/research/proximal_distal_energy/run_articulated_distributed_smoke.py:533`
- `scripts/research/proximal_distal_energy/run_articulated_drift_contact_attribution.py:29`
- `scripts/research/proximal_distal_energy/run_articulated_forward_contact.py:29`
- `scripts/research/proximal_distal_energy/run_articulated_ground_atlas.py:26`
- `scripts/research/proximal_distal_energy/run_articulated_ground_diagnostic.py:23`
- `scripts/research/proximal_distal_energy/run_articulated_ground_posthoc_sensitivity.py:20`
- `scripts/research/proximal_distal_energy/run_articulated_inertia_cross_engine.py:29`
- `scripts/research/proximal_distal_energy/run_articulated_manufactured_solution.py:778`
- `scripts/research/proximal_distal_energy/run_articulated_native_constraint_discrepancy.py:79`
- `scripts/research/proximal_distal_energy/run_articulated_shaft_atlas.py:26`
- `scripts/research/proximal_distal_energy/run_articulated_shaft_time_step_diagnostic.py:21`
- `scripts/research/proximal_distal_energy/run_articulated_slack_atlas.py:29`
- `scripts/research/proximal_distal_energy/run_bilateral_wrench_identifiability_study.py:213`
- `scripts/research/proximal_distal_energy/run_bilateral_wrench_sensor_qualification.py:180`
- `scripts/research/proximal_distal_energy/run_bounded_event_reachability.py:846`
- `scripts/research/proximal_distal_energy/run_closed_loop_singularity_margin.py:435`
- `scripts/research/proximal_distal_energy/run_closed_state_forward_bridge.py:71`
- `scripts/research/proximal_distal_energy/run_constraint_internal_force_diagnostics.py:424`
- `scripts/research/proximal_distal_energy/run_counterfactual_ensemble.py:258`
- `scripts/research/proximal_distal_energy/run_distributed_grip_atlas.py:26`
- `scripts/research/proximal_distal_energy/run_double_pendulum_identifiability.py:280`
- `scripts/research/proximal_distal_energy/run_event_topology_channel_matrix.py:645`
- `scripts/research/proximal_distal_energy/run_event_topology_robustness.py:441`
- `scripts/research/proximal_distal_energy/run_event_topology_stress_extension.py:241`
- `scripts/research/proximal_distal_energy/run_experimental_protocol_dry_run.py:63`
- `scripts/research/proximal_distal_energy/run_experiments.py:415`
- `scripts/research/proximal_distal_energy/run_force_source_optimization.py:109`
- `scripts/research/proximal_distal_energy/run_forward_contact_validity_horizon.py:62`
- `scripts/research/proximal_distal_energy/run_forward_two_arm_study.py:487`
- `scripts/research/proximal_distal_energy/run_grf_drift_study.py:439`
- `scripts/research/proximal_distal_energy/run_hand_path_attribution_study.py:1016`
- `scripts/research/proximal_distal_energy/run_interaction_force_study.py:206`
- `scripts/research/proximal_distal_energy/run_joint_matched_proximal_rate_study.py:284`
- `scripts/research/proximal_distal_energy/run_local_linear_diagnostics.py:588`
- `scripts/research/proximal_distal_energy/run_mechanism_ladder_study.py:451`
- `scripts/research/proximal_distal_energy/run_momentum_geometry_atlas.py:478`
- `scripts/research/proximal_distal_energy/run_moving_base_flexible_study.py:436`
- `scripts/research/proximal_distal_energy/run_moving_base_modal_shaft_study.py:394`
- `scripts/research/proximal_distal_energy/run_observer_recovery_study.py:365`
- `scripts/research/proximal_distal_energy/run_participant_twin_calibration.py:44`
- `scripts/research/proximal_distal_energy/run_phase_event_stability.py:784`
- `scripts/research/proximal_distal_energy/run_proximal_acceleration_transfer_study.py:216`
- `scripts/research/proximal_distal_energy/run_rotating_base_torso_velocity_study.py:448`
- `scripts/research/proximal_distal_energy/run_scapulothoracic_contact_screen.py:27`
- `scripts/research/proximal_distal_energy/run_shaft_beam_reference.py:120`
- `scripts/research/proximal_distal_energy/run_shaft_contribution_study.py:469`
- `scripts/research/proximal_distal_energy/run_shoulder_velocity_strategy_study.py:373`
- `scripts/research/proximal_distal_energy/run_shoulder_velocity_transfer_study.py:340`
- `scripts/research/proximal_distal_energy/run_spatial_forward_contact_study.py:323`
- `scripts/research/proximal_distal_energy/run_spatial_full_body_study.py:218`
- `scripts/research/proximal_distal_energy/run_subject_scaled_closed_contact.py:71`
- `scripts/research/proximal_distal_energy/run_subject_scaled_spatial_geometry.py:72`
- `scripts/research/proximal_distal_energy/run_timing_failure_mode_study.py:116`
- `scripts/research/proximal_distal_energy/run_timing_viability_study.py:649`
- `scripts/research/proximal_distal_energy/run_torque_allocation_preload_study.py:221`
- `scripts/research/proximal_distal_energy/run_trajectory_control_authority.py:940`
- `scripts/research/proximal_distal_energy/run_transmission_robustness_study.py:598`
- `scripts/research/proximal_distal_energy/run_two_hand_wscg_analysis.py:459`
- `scripts/research/proximal_distal_energy/run_typed_slack_dynamic_study.py:210`
- `scripts/research/proximal_distal_energy/run_typed_slack_study.py:69`
- `scripts/research/proximal_distal_energy/run_uncertainty_control_study.py:483`
- `scripts/research/proximal_distal_energy/scaffold_numeric_claim_contracts.py:414`
- `scripts/research/proximal_distal_energy/two_hand_preactivation_hypothesis.py:389`
- `scripts/research/proximal_distal_energy/wscg_model_selection.py:333`
- `scripts/research/proximal_distal_energy/wscg_ztcf_additivity.py:210`
- `scripts/research/proximal_distal_energy/wscg_ztcf_additivity_charts.py:176`
- `scripts/research/shot_pattern_analysis/archive_data.py:181`
- `scripts/research/shot_pattern_analysis/build_final_figures.py:1034`
- `scripts/research/shot_pattern_analysis/build_final_report.py:528`
- `scripts/research/shot_pattern_analysis/build_pdf.py:566`
- `scripts/research/shot_pattern_analysis/build_pilot_preview.py:169`
- `scripts/research/shot_pattern_analysis/fetch_release_assets.py:275`
- `scripts/research/shot_pattern_analysis/revise_supplement_figures.py:96`
- `scripts/review_club_catalog.py:44`
- `scripts/run_agent_api_conformance.py:157`
- `scripts/run_assessment.py:171`
- `scripts/run_cross_engine_leaderboard.py:630`
- `scripts/run_cross_option_leaderboard.py:875`
- `scripts/run_musculoskeletal_spec_swing.py:51`
- `scripts/run_musculoskeletal_swing.py:101`
- `scripts/run_myofullbody_swing.py:60`
- `scripts/run_tests_in_docker.py:72`
- `scripts/same_input_bundle.py:394`
- `scripts/same_input_opensim_parity.py:211`
- `scripts/same_input_pointwise_parity.py:126`
- `scripts/scan_for_incomplete_code.py:52`
- `scripts/security/sbom_tiers.py:122`
- `scripts/security/triage_osv_findings.py:289`
- `scripts/security/write_spdx_sbom.py:87`
- `scripts/set_spec_club_markers.py:138`
- `scripts/set_spec_grip_rotation.py:95`
- `scripts/setup_hooks.py:228`
- `scripts/shadow_tracker/model_probe.py:216`
- `scripts/shared_tools/check_seam_drift.py:290`
- `scripts/shared_tools/check_tools_pins.py:172`
- `scripts/shared_tools/divergence_inventory.py:911`
- `scripts/show_physics_parameters.py:27`
- `scripts/spec_rows_merge_driver.py:187`
- `scripts/summarize_fd_neck_tracking.py:76`
- `scripts/summarize_gaze_sweep.py:140`
- `scripts/sweep_gaze_weight.py:94`
- `scripts/sync_environment_yml.py:194`
- `scripts/testing/enumerate_test_surface.py:288`
- `scripts/update_biomech_vendor.py:232`
- `scripts/ux/generate_field_metadata_ts.py:116`
- `scripts/validate_parity_capability_matrix.py:390`
- `scripts/validate_phase1_upgrades.py:422`
- `scripts/validate_physics.py:110`
- `scripts/validate_suite.py:396`
- `scripts/validate_surrogate_structure.py:133`
- `scripts/validation/cross_engine_differential_report.py:379`
- `scripts/validation/generate_cross_engine_perturbation_receipt.py:19`
- `scripts/validation/generate_drive_mode_sensitivity_receipt.py:127`
- `scripts/verify_backends.py:87`
- `scripts/verify_companion_screenshots.py:186`
- `scripts/verify_physics.py:158`
- `scripts/wave2_manifest_validator.py:301`
- `src/api/local_server.py:1171`
- `src/api/server.py:410`
- `src/bunkershot3d/calibration/calibrate_all.py:161`
- `src/bunkershot3d/calibration/f1_continuum.py:529`
- `src/config/putting_parity_loader.py:160`
- `src/launchers/_shot_tracer_gui.py:704`
- `src/launchers/about_dialog.py:165`
- `src/launchers/assets/generate_tile_images.py:280`
- `src/launchers/assets/optimize_assets.py:171`
- `src/launchers/cross_engine_dashboard.py:1199`
- `src/launchers/desktop_shortcuts.py:371`
- `src/launchers/document_proxy.py:46`
- `src/launchers/drake_dashboard.py:121`
- `src/launchers/exercise_dashboard.py:231`
- `src/launchers/jaxsim_dashboard.py:205`
- `src/launchers/launcher_diagnostics.py:1177`
- `src/launchers/mujoco_dashboard.py:99`
- `src/launchers/pinocchio_dashboard.py:94`
- `src/launchers/shot_tracer.py:49`
- `src/launchers/upstream_drift_launcher.py:1192`
- `src/motion_capture/c3d_simscape_preview.py:161`
- `src/motion_capture/freemocap_ingest/__main__.py:186`
- `src/motion_capture/freemocap_ingest/launcher.py:340`
- `src/motion_capture/freemocap_ingest/output_adapter.py:509`
- `src/motion_capture/reconstruct/__main__.py:161`
- `src/motion_capture/reconstruct/model/simscape.py:363`
- `src/motion_capture/reference/fit_job.py:152`
- `src/motion_capture/rig/__main__.py:1117`
- `src/motion_capture/simscape_c3d_video_overlay.py:574`
- `src/reinforcement_learning/trajectory_funnel_benchmark.py:443`
- `src/shared/models/myosuite/examples/train_elbow_policy.py:205`
- `src/shared/models/opensim/examples/build_simple_arm_model.py:252`
- `src/shared/python/ai/_onnx_preflight.py:123`
- `src/shared/python/ai/mcp/notebooklm_server.py:565`
- `src/shared/python/biomechanics/activation_dynamics.py:172`
- `src/shared/python/biomechanics/hill_muscle.py:263`
- `src/shared/python/biomechanics/multi_muscle.py:357`
- `src/shared/python/biomechanics/muscle_equilibrium.py:385`
- `src/shared/python/biomechanics/myosuite_adapter.py:317`
- `src/shared/python/club_fitting/__main__.py:108`
- `src/shared/python/estimation/mosaic/reference_evidence.py:240`
- `src/shared/python/feature_registry/__main__.py:9`
- `src/shared/python/humanoid_character_builder/__main__.py:68`
- `src/shared/python/injury/injury_risk.py:570`
- `src/shared/python/injury/joint_stress.py:661`
- `src/shared/python/injury/spinal_load_analysis.py:845`
- `src/shared/python/injury/swing_modifications.py:353`
- `src/shared/python/lifting/lift_body.py:146`
- `src/shared/python/loop_nullspace/nsx94_tradeoff_report.py:298`
- `src/shared/python/loop_nullspace/variability_cli.py:132`
- `src/shared/python/model_generation/cli/main.py:869`
- `src/shared/python/model_generation/explorer/model_explorer.py:538`
- `src/shared/python/motion_matching/__main__.py:244`
- `src/shared/python/motion_matching/capture_audit.py:89`
- `src/shared/python/motion_matching/club_only/matrix_qualification.py:966`
- `src/shared/python/motion_matching/club_only/reproduction.py:846`
- `src/shared/python/motion_matching/contact_identification.py:736`
- `src/shared/python/motion_matching/coordinate_slice.py:319`
- `src/shared/python/motion_matching/execution/downswing.py:441`
- `src/shared/python/motion_matching/execution/driver.py:30`
- `src/shared/python/motion_matching/execution/mjx_export.py:226`
- `src/shared/python/motion_matching/execution/spec_builder.py:1190`
- `src/shared/python/motion_matching/full_body_v2_showpiece.py:80`
- `src/shared/python/motion_matching/kinetic_match.py:445`
- `src/shared/python/motion_matching/parity_report.py:662`
- `src/shared/python/motion_matching/pipeline/cli.py:1614`
- `src/shared/python/motion_matching/pipeline/finish_feasibility_cli.py:124`
- `src/shared/python/motion_matching/pipeline/receipt_schema.py:449`
- `src/shared/python/motion_matching/surrogate/perstep/extract_dataset.py:153`
- `src/shared/python/motion_matching/surrogate/perstep/optimize.py:771`
- `src/shared/python/motion_matching/surrogate/perstep/train.py:485`
- `src/shared/python/motion_matching/surrogate/train_10k.py:145`
- `src/shared/python/motion_pipeline/api.py:429`
- `src/shared/python/motion_pipeline/orchestrator.py:800`
- `src/shared/python/optimization/examples/bioptim_tracking_example.py:133`
- `src/shared/python/optimization/examples/optimize_arm.py:143`
- `src/shared/python/optimization/swing_optimizer.py:583`
- `src/shared/python/pendulum_simulator/__main__.py:156`
- `src/shared/python/pose_estimation/mediapipe_gui.py:305`
- `src/shared/python/pose_estimation/mediapipe_models.py:178`
- `src/shared/python/pose_estimation/openpose_gui.py:287`
- `src/shared/python/pose_estimation/openpose_models.py:113`
- `src/shared/python/pose_estimation/rtmpose_models.py:150`
- `src/shared/python/reporting/swing_report/__main__.py:9`
- `src/shared/python/security/env_validator.py:587`
- `src/shared/python/sg_optimizer/cli.py:277`
- `src/shared/python/sg_optimizer/shot_model/dispersion_table.py:483`
- `src/shared/python/sidekick/calculators/conversion/flow_rate_converter.py:708`
- `src/shared/python/sidekick/process_calculators/ode_solver.py:130`
- `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/fitting_loss_coefficients.py:471`
- `src/shared/python/sidekick/process_calculators/pressure_drop_calculator/utils/gas_properties.py:923`
- `src/shared/python/sidekick/process_calculators/scrubber/tests/test_scrubber_engine.py:81`
- `src/shared/python/sidekick/tests/process_calculators/test_scrubber_engine.py:126`
- `src/shared/python/sidekick/ui/widgets/unit_converter_widget.py:570`
- `src/shared/python/simulation_backends/compare_cli.py:209`
- `src/shared/python/tools/scientific_auditor.py:117`
- `src/shared/python/tour_baselines/discovery.py:726`
- `src/shared/python/training/runtime/worker_main.py:339`
- `src/shared/python/ui/qt/widgets/signal_toolkit_widget.py:247`
- `src/shared/python/validation_pkg/kaggle_validation.py:375`
- `src/shared/python/validation_pkg/validation.py:333`
- `src/shared/python/workspace/necromatcher_fit_worker.py:13`
- `src/shared/python/workspace/necromatcher_fit_worker.py:526`
- `src/shared/python/workspace/necromatcher_hypothesis_worker.py:11`
- `src/shared/python/workspace/necromatcher_hypothesis_worker.py:184`
- `src/shared/python/workspace/necromatcher_impact_worker.py:244`
- `src/shared/python/workspace/necromatcher_projection_worker.py:35`
- `src/shared/python/workspace/necromatcher_video_worker.py:162`
- `src/sim_run/__main__.py:6`
- `src/sim_run/cli.py:175`
- `src/sim_run/figure_run_map.py:196`
- `src/sim_run/mcp.py:304`
- `src/sim_run/native_export_jobs.py:195`
- `src/sim_run/worker.py:340`
- `src/tools/anatomical_event_table/__main__.py:20`
- `src/tools/ball_flight_gui/gui.py:619`
- `src/tools/bunker_shot_gui/gui.py:1176`
- `src/tools/canonical_core/__main__.py:35`
- `src/tools/canonical_core/comparison.py:7`
- `src/tools/canonical_core/estimation.py:7`
- `src/tools/capture_rig/__main__.py:19`
- `src/tools/capture_rig/reference_calibration/worker.py:203`
- `src/tools/character_builder/__main__.py:33`
- `src/tools/check_markdown_links.py:230`
- `src/tools/code_quality_check.py:348`
- `src/tools/contraction/__main__.py:62`
- `src/tools/drift_control/__main__.py:44`
- `src/tools/freemocap_sidecar/run_freemocap.py:338`
- `src/tools/golf_environment/gui.py:339`
- `src/tools/golf_environment/shots_cli.py:189`
- `src/tools/golf_simulation_suite/__main__.py:93`
- `src/tools/grip_build_preview/__main__.py:9`
- `src/tools/grip_build_preview/cli.py:90`
- `src/tools/grip_wrench_plots/__main__.py:21`
- `src/tools/ground_reaction_plots/__main__.py:21`
- `src/tools/hmr2_sidecar/run_hmr2.py:418`
- `src/tools/impact_parameters_panel/__main__.py:20`
- `src/tools/launch_monitor_analytics/__main__.py:21`
- `src/tools/launch_monitor_analytics/gui.py:385`
- `src/tools/matched_swing_browser/__main__.py:20`
- `src/tools/matlab_utilities/scripts/matlab_quality_check.py:252`
- `src/tools/model_converter/__main__.py:9`
- `src/tools/model_converter/build_models.py:271`
- `src/tools/model_explorer/launch_model_explorer.py:31`
- `src/tools/model_explorer/main_window.py:213`
- `src/tools/model_explorer/urdf_editor_window.py:576`
- `src/tools/motion_matching/__main__.py:36`
- `src/tools/native_viewer_export/__main__.py:29`
- `src/tools/native_viewer_export/backends/mujoco_worker.py:266`
- `src/tools/native_viewer_export/backends/myosuite_worker.py:184`
- `src/tools/native_viewer_export/backends/opensim_worker.py:489`
- `src/tools/native_viewer_export/ball_position_sweep.py:240`
- `src/tools/native_viewer_export/shot_dispersion_cli.py:125`
- `src/tools/necromatcher/__main__.py:19`
- `src/tools/pose_studio/__main__.py:35`
- `src/tools/pose_subscriber_demo/__main__.py:47`
- `src/tools/putting_analytics_gui/__main__.py:23`
- `src/tools/putting_green_gui/__main__.py:77`
- `src/tools/putting_green_gui/gui.py:779`
- `src/tools/sg_optimizer/__main__.py:21`
- `src/tools/shadow_tracker/__main__.py:66`
- `src/tools/shot_pattern_analysis/__main__.py:168`
- `src/tools/shot_pattern_analysis/assumption_band.py:292`
- `src/tools/shot_pattern_analysis/headline_dataset.py:186`
- `src/tools/shot_pattern_analysis/matched_matrix.py:438`
- `src/tools/shot_pattern_analysis/matched_supplement.py:224`
- `src/tools/shot_pattern_analysis/matched_supplement_pipeline.py:1097`
- `src/tools/shot_pattern_analysis/matrix.py:148`
- `src/tools/shot_pattern_analysis/numerics.py:123`
- `src/tools/shot_pattern_analysis/overview.py:474`
- `src/tools/shot_pattern_analysis/report_tables.py:475`
- `src/tools/shot_pattern_analysis/rescored_statistics.py:212`
- `src/tools/shot_pattern_analysis/sensitivity.py:404`
- `src/tools/simulation_backends_launcher/__main__.py:31`
- `src/tools/simulation_backends_launcher/gui.py:868`
- `src/tools/spine_viewer/__main__.py:32`
- `src/tools/starting_pose_matcher/__main__.py:37`
- `src/tools/starting_pose_matcher/gui.py:137`
- `src/tools/swing_flight_pipeline/gui.py:595`
- `src/tools/swing_report_package/gui.py:175`
- `src/tools/swing_report_package/regenerate_and_loadback.py:279`
- `src/tools/swing_report_package/registry_docs.py:362`
- `src/tools/theme_tokens_codemod.py:26`
- `src/tools/tour_matching_viewer/__main__.py:26`
- `src/tools/training_controller/__main__.py:17`

## Native Engine Evidence

Command: `/workspace/venvs/audit/bin/python /tmp/native_probe.py`, working directory `/workspace/UpstreamDrift`, exit **0**. The probe catches individual model errors; exit 0 does NOT mean every asset passed. It enumerated tracked `src/**/*.xml`, selected XML root `mujoco`, loaded each with `mujoco.MjModel.from_xml_path`, created `MjData`, called `mj_forward`, then `mj_step` ten times. No altered XML or mocked dynamics.

| Exact Asset | Native Result | Scope / Limitation |
|---|---|---|

| `src/engines/physics_engines/mujoco/models/generated/golfer.xml:1` | runnable | nq=50, nv=49, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/models/simple_pendulum.xml:1` | runnable | nq=1, nv=1, t=0.09999999999999999 s |

| `src/engines/physics_engines/mujoco/myo_sim/arm/myoarm_simple.xml:1` | runnable | nq=4, nv=4, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/myo_sim/body/myobody.xml:1` | runnable | nq=12, nv=11, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/myo_sim/body/myoupperbody.xml:1` | runnable | nq=11, nv=10, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/keyframes.xml:1` | partial — include fragment, not standalone model | Error: keyframe 'scissors': invalid qpos size, expected 0, got 24 Element name 'scissors', id 0; standalone failure is expected for an include fragment, not a confirmed product bug |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/left_hand.xml:1` | runnable | nq=24, nv=24, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/right_hand.xml:1` | runnable | nq=24, nv=24, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_both.xml:1` | broken in native probe | XML Error: repeated default class name Element 'default', line 0  |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_left.xml:1` | runnable | nq=31, nv=30, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/shadow_hand/scene_right.xml:1` | runnable | nq=31, nv=30, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/left_hand.xml:1` | runnable | nq=16, nv=16, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/right_hand.xml:1` | runnable | nq=16, nv=16, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/scene_left.xml:1` | runnable | nq=23, nv=22, t=0.020000000000000004 s |

| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/hand_assets/wonik_allegro/scene_right.xml:1` | runnable | nq=23, nv=22, t=0.020000000000000004 s |

| `src/shared/python/model_generation/library/bundled/mujoco_humanoid/humanoid.xml:1` | runnable | nq=28, nv=27, t=0.029999999999999995 s |

Generated golfer also rendered natively with `MUJOCO_GL=egl /workspace/venvs/audit/bin/python` and the inline snippet below, exit **0**: `(64,64,3)` uint8 RGB, range 21–250. This validates the MuJoCo render dependency path, not overlay correctness, anatomical validity, or a full export pipeline. Mesa reported a read-only shader cache and disabled caching; rendering still completed.

```python
import mujoco
m = mujoco.MjModel.from_xml_path('src/engines/physics_engines/mujoco/models/generated/golfer.xml')
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
with mujoco.Renderer(m, 64, 64) as r:
    r.update_scene(d)
    im = r.render()
    print(im.shape, im.dtype, im.min(), im.max())
```

SDK discovery in `/workspace/venvs/audit`: MuJoCo present; Pinocchio, Drake, OpenSim, MyoSuite, JaxSim unavailable — **unverified in container**. PyQt6 was subsequently installed in the separate upstream test environment. MATLAB R2025b was not provisioned or executed. A bare MuJoCo compile of a MyoSuite asset does not establish a registered MyoSuite Gym task (`src/engines/model_inventory.py:56`).

## Frames, Contact, and Rendering Boundaries

| Boundary | File-and-Line Evidence | Finding |
|---|---|---|
| Canonical export | `src/shared/python/pose_interchange/pose_io.py:495` | Explicit `z_up_right_handed`. Golfer-facing direction is not derivable from handedness/up alone; use per-model spec/pose, not an engine-wide assumption. |
| OpenSim native → overlay | `src/engines/physics_engines/opensim/python/opensim_force_torque.py:24`, `src/engines/physics_engines/opensim/python/opensim_force_torque.py:106` | Native Y-up is common; generated Z-up models also exist. Select a proper det +1 rotation using gravity; never assume every OpenSim model is Y-up. |
| Pinocchio contact | `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:149`, `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py:459` | Capabilities correctly report no contact solver; external normal+friction samples can be injected. Without samples the legacy query returns zero. |
| Package contact | `src/config/engine_model_inventory.json:49` | Each package row above preserves the declared contact law. Shared-document Hunt–Crossley declarations must not be confused with native SDK defaults. |
| Simplified pendulums | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:1`, `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:1`, `src/engines/physics_engines/pendulum/python/pendulum_physics_engine.py:1` | Analytical planar models; partial runtime qualification here, not full-body substitutes. Their 2D sign/angle conventions require mapping before 3D comparison. |
| Lower body | `src/engines/lower_body_model/simulator.py:1`, `src/engines/lower_body_model/builder.py:1` | Additional simplified model family; native-runtime qualification unverified. |
| Mock engine | `src/shared/python/engine_core/mock_engine.py:1` | Explicit synthetic test engine; **stub**, not native physics qualification. |

## 3D Visualization and Force-Component Seam Map

| Feature | Exact Source | Existing Path / Missing or Limited Seam |
|---|---|---|
| Backend selection | `src/tools/native_viewer_export/backends/registry.py:50` | MuJoCo, MyoSuite, Drake, Pinocchio, OpenSim backends already registered. A blanket claim of missing direct model rendering would be false. |
| MuJoCo direct geometry | `src/engines/native_direct_model_provider.py:18`, `src/tools/native_viewer_export/backends/mujoco_native.py:1` | Direct MJCF loading and native renderer exist; generated golfer rendered in this audit. Full CLI export not exercised. |
| FSP/ISP and ribbon | `src/shared/python/force_overlay/swing_plane_glyphs.py:199`, `src/tools/native_viewer_export/swing_plane_feed.py:203` | World-space quad, discs, rails feed the overlay; CLI wiring at `src/tools/native_viewer_export/cli.py:260`. |
| MacKenzie net force | `src/tools/native_viewer_export/swing_plane_feed.py:150` | `mass * COM acceleration` is net force, not a separately isolated hand/contact wrench; do not subtract or add gravity without preserving the quantity’s definition. |
| ZTCF/ZVCF | `src/shared/python/simulation_backends/ztcf_zvcf.py:14`, `src/shared/python/simulation_backends/constrained_ztcf_zvcf.py:1` | Exact fixed-state drift/control definitions, closed-loop reactions handled separately. Not additive integrated trajectories. Legacy approximate diagnostic is visibly deprecated (`src/shared/python/biomechanics/ztcf.py:221`); not newly reported as a silent bug. |
| Least-cancellation hand split | `src/tools/native_viewer_export/nullspace_ztcf_3d_feed.py:96` | Strict Pinocchio-backed 3D feed exists. Native Pinocchio solve unverified in container. Hold: hand-model coordination before changing this path. |
| GRF/CoP vectors | `src/shared/python/biomechanics/ground_reaction.py:290`, `src/shared/python/biomechanics/ground_reaction.py:385` | Per-foot world wrenches and observability-aware CoP path exists. Legacy GRF extractor has confirmed dimensional/zero-contact defects (F01/F02 in dossier 02). |
| Compression/tension | `src/shared/python/body_part_viz/axial_loads.py:16`, `src/shared/python/force_overlay/conversions.py:316` | `N = -F_parent_on_segment · unit(proximal→distal)`, positive tension, negative compression. Segment shading is **axial**, not total load. |
| Shear retained in full wrench | `src/shared/python/force_overlay/conversions.py:363` | `frame_with_axial_loads` retains original `wrenches`. Axial scalar projection does not erase the original 3D reaction. |
| Shear omitted from axial shading | `src/shared/python/force_overlay/bundle_provider.py:123`, `src/shared/python/body_part_viz/axial_loads.py:16` | `AxialLoadFrame` reports the scalar axial component only. A separate transverse vector/magnitude field and glyph policy are needed to show segment shear; do not label axial color as resultant loading. |
| Hand transverse force/couple | `src/shared/python/grip_contact/force_decomposition.py:90` | Transverse internal force is explicitly computed as internal minus axial projection; couple magnitude is transverse norm × hand separation. This is a hand decomposition, not per-segment joint shear. |
| Measured plate shear | `src/shared/python/force_plates/conversion.py:1`, `src/shared/python/force_plates/overlay.py:1` | Vertical-only plates deliberately leave shear unobserved/NaN. This is correct sensor observability, not dropped known physics. |
| OpenSim grip reaction | `src/engines/physics_engines/opensim/python/opensim_force_torque.py:180` | Explicit unavailable grip data because no multipliers/per-hand wrenches are computed. Missing physical source prevents qualified hand-force overlays; filling zero would be incorrect. |
| OpenSim native 3D overlay | `src/tools/native_viewer_export/backends/opensim_simbody.py:1` | Native Simbody model capture exists, but overlays are projected 2D; dynamic 3D decorations unavailable through this Python route. Need a supported native-decoration bridge or alternate 3D scene adapter plus frame/depth parity tests. |
| OpenSim per-frame body colors | `src/tools/native_viewer_export/backends/registry.py:70` | Explicitly excluded from shading engines because Simbody caches geometry/color at `initSystem`. This is a concrete limitation, not absence of OpenSim rendering. |

Coverage candidates for these paths include `tests/unit/force_overlay/test_conversions.py:1`, `tests/unit/force_overlay/test_contracts.py:1`, `tests/unit/force_overlay/test_swing_plane_glyphs_16057.py:1`, and `tests/visual/force_overlay/test_golden_force_overlays.py:1`. Executed versus discovered tests are separated in dossier 04.


## Additional Tracked Model Assets Outside `src/`

Whole-repository tracked discovery (not installed dependency caches or initialized submodule internals). XML root classification prevents treating workflow/test configs as physics models. Paths are source locators, not model qualification. Exact engine model package/asset tables above remain primary.

| Asset | Root Tag | Status |
|---|---|---|
| `docs/development/feedback_controls/experiments/native_moco_ladder_856803317e/plain/source.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/feedback_controls/experiments/native_moco_mesh20_e1548c5179/plain/source.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/feedback_controls/experiments/native_moco_refinement_solve_cecfcd98_root_20261011T080500Z/plain/source.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/feedback_controls/experiments/native_moco_refinement_solve_cecfcd98_root_20261011T080500Z/solution_control_replay_inputs_final/source.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/full_body_models/evidence/ground_support/anthro_driver/mjx_package.xml:1` | mujoco | partial — native execution unverified in container |
| `docs/development/full_body_models/evidence/visual_layer/full_body_visual.xml:1` | mujoco | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/grid-preserving/grid-preserving-final-mesh-10/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/grid-preserving/grid-preserving-final-mesh-20/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/grid-preserving/grid-preserving-final-mesh-40/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/grid-preserving/grid-preserving-final-mesh-80/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/public-mesh-10-final/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/moco_state_binding_11791/evidence/public-mesh-20-final/synthetic_native_muscle.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os3_stride20/golf_humanoid_tour_markers.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os3_unlocked_stride20/base_unlocked.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os3_unlocked_stride20/golf_humanoid_tour_markers.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os7_moco_g1/golf_humanoid_scaled_tour_markers_moco.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os7_moco_g1/inputs/golf_humanoid_scaled_tour_markers.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `docs/development/opensim_tour_matching/evidence/os9_address_registration/golf_humanoid_scaled_tour_markers_address_registered.osim:1` | OpenSimDocument | partial — native execution unverified in container |
| `rust_core/upstream-urdf/tests/fixtures/simple_pendulum.xml:1` | mujoco | partial — native execution unverified in container |
| `rust_core/upstream-urdf/tests/fixtures/two_link_arm.xml:1` | mujoco | partial — native execution unverified in container |
| `shared/models/myosuite/golf/body/golfer_myobody_driver.xml:1` | mujoco | partial — native execution unverified in container |
| `shared/models/myosuite/golf/body/golfer_myobody_iron.xml:1` | mujoco | partial — native execution unverified in container |
| `shared/models/myosuite/golf/hand/myohand_bilateral_driver.xml:1` | mujoco | partial — native execution unverified in container |
| `shared/models/myosuite/golf/hand/myohand_bilateral_iron.xml:1` | mujoco | partial — native execution unverified in container |
| `tests/assets/simple_arm.urdf:1` | robot | partial — native execution unverified in container |
| `tests/fixtures/feedback_controls/native_floating_muscle_11958.xml:1` | mujoco | partial — native execution unverified in container |
| `tests/fixtures/jaxsim/single_link.sdf:1` | sdf | partial — native execution unverified in container |
| `tests/fixtures/models/double_pendulum.urdf:1` | robot | partial — native execution unverified in container |
| `tests/fixtures/models/simple_pendulum.urdf:1` | robot | partial — native execution unverified in container |
| `tests/unit/tools/model_converter/golden/canonical.mjcf.xml:1` | mujoco | partial — native execution unverified in container |
| `tests/unit/tools/model_converter/golden/canonical.urdf.xml:1` | robot | partial — native execution unverified in container |
| `tests/unit/tools/model_converter/golden/synthetic.mjcf.xml:1` | mujoco | partial — native execution unverified in container |
| `tests/unit/tools/model_converter/golden/synthetic.urdf.xml:1` | robot | partial — native execution unverified in container |

## Analytical and Simplified Model Symbols

| Model Symbol | Exact Source | Status |
|---|---|---|
| HipRotationSample | `src/engines/lower_body_model/hip_rotation.py:12` | partial — class discovered; not a claim of executed native physics |
| InclinedPlaneHipRotationTarget | `src/engines/lower_body_model/hip_rotation.py:21` | partial — class discovered; not a claim of executed native physics |
| ControlPanel | `src/engines/lower_body_model/launch_pyqt6.py:35` | partial — class discovered; not a claim of executed native physics |
| LowerBodySimulator | `src/engines/lower_body_model/simulator.py:11` | partial — class discovered; not a claim of executed native physics |
| ExpressionFunction | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:53` | partial — class discovered; not a claim of executed native physics |
| SegmentProperties | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:183` | partial — class discovered; not a claim of executed native physics |
| LowerSegmentProperties | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:203` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumParameters | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:247` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumState | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:295` | partial — class discovered; not a claim of executed native physics |
| JointTorques | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:307` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumDynamics | `src/engines/pendulum_models/python/double_pendulum_model/physics/double_pendulum.py:316` | partial — class discovered; not a claim of executed native physics |
| TripleSegmentProperties | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:26` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumParameters | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:44` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumState | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:74` | partial — class discovered; not a claim of executed native physics |
| TripleJointTorques | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:84` | partial — class discovered; not a claim of executed native physics |
| PolynomialProfile | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:92` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumDynamics | `src/engines/pendulum_models/python/double_pendulum_model/physics/triple_pendulum.py:273` | partial — class discovered; not a claim of executed native physics |
| UIEntryConfig | `src/engines/pendulum_models/python/double_pendulum_model/ui/double_pendulum_gui.py:72` | partial — class discovered; not a claim of executed native physics |
| UserInputs | `src/engines/pendulum_models/python/double_pendulum_model/ui/double_pendulum_gui.py:79` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumApp | `src/engines/pendulum_models/python/double_pendulum_model/ui/double_pendulum_gui.py:99` | partial — class discovered; not a claim of executed native physics |
| SimulationConfig | `src/engines/pendulum_models/python/double_pendulum_model/ui/pendulum_pyqt_app.py:95` | partial — class discovered; not a claim of executed native physics |
| PendulumCanvas | `src/engines/pendulum_models/python/double_pendulum_model/ui/pendulum_pyqt_app.py:104` | partial — class discovered; not a claim of executed native physics |
| PendulumController | `src/engines/pendulum_models/python/double_pendulum_model/ui/pendulum_pyqt_app.py:131` | partial — class discovered; not a claim of executed native physics |
| PendulumRendererMixin | `src/engines/pendulum_models/python/double_pendulum_model/ui/pendulum_renderer.py:37` | partial — class discovered; not a claim of executed native physics |
| ChaoticPendulumController | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:30` | partial — class discovered; not a claim of executed native physics |
| FreeOscillationDemo | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:90` | partial — class discovered; not a claim of executed native physics |
| ResonanceDrivenDemo | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:112` | partial — class discovered; not a claim of executed native physics |
| PIDStabilizationDemo | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:143` | partial — class discovered; not a claim of executed native physics |
| SwingUpControlDemo | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:207` | partial — class discovered; not a claim of executed native physics |
| ChaosExplorationDemo | `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/examples_chaotic_pendulum.py:262` | partial — class discovered; not a claim of executed native physics |
| GolfSwingPendulumEngine | `src/engines/physics_engines/pendulum/python/golf_swing_physics_engine.py:121` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumAdapter | `src/engines/physics_engines/pendulum/python/motion_matching/adapters.py:152` | partial — class discovered; not a claim of executed native physics |
| GolferFeasibilityReport | `src/engines/physics_engines/pendulum/python/motion_matching/adapters_golfer.py:109` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumAdapter | `src/engines/physics_engines/pendulum/python/motion_matching/adapters_triple.py:126` | partial — class discovered; not a claim of executed native physics |
| MatchMatrixOutcome | `src/engines/physics_engines/pendulum/python/motion_matching/club_match_matrix.py:47` | partial — class discovered; not a claim of executed native physics |
| PendulumMatchMatrix | `src/engines/physics_engines/pendulum/python/motion_matching/club_match_matrix.py:83` | partial — class discovered; not a claim of executed native physics |
| _TripleBernstein | `src/engines/physics_engines/pendulum/python/motion_matching/club_pendulum_match.py:178` | partial — class discovered; not a claim of executed native physics |
| PendulumFitSwingProvider | `src/engines/physics_engines/pendulum/python/motion_matching/provider.py:322` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumFitSwingProvider | `src/engines/physics_engines/pendulum/python/motion_matching/provider_triple.py:130` | partial — class discovered; not a claim of executed native physics |
| EvaluatedRollouts | `src/engines/physics_engines/pendulum/python/motion_matching/qualification.py:131` | partial — class discovered; not a claim of executed native physics |
| BernsteinTorqueProfile | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization.py:40` | partial — class discovered; not a claim of executed native physics |
| FitTrajectoryResult | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization.py:91` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumFitOptions | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization.py:192` | partial — class discovered; not a claim of executed native physics |
| DoublePendulumFitTarget | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization.py:204` | partial — class discovered; not a claim of executed native physics |
| BernsteinGolferTorqueProfile | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:53` | partial — class discovered; not a claim of executed native physics |
| GolferRolloutResult | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:106` | partial — class discovered; not a claim of executed native physics |
| GolferFitTarget | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:213` | partial — class discovered; not a claim of executed native physics |
| GolferFitOptions | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:224` | partial — class discovered; not a claim of executed native physics |
| GolferFitOutcome | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_golfer.py:235` | partial — class discovered; not a claim of executed native physics |
| BernsteinTripleTorqueProfile | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_triple.py:41` | partial — class discovered; not a claim of executed native physics |
| TripleFitTrajectoryResult | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_triple.py:99` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumFitOptions | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_triple.py:116` | partial — class discovered; not a claim of executed native physics |
| TriplePendulumFitTarget | `src/engines/physics_engines/pendulum/python/motion_matching/torque_optimization_triple.py:129` | partial — class discovered; not a claim of executed native physics |
| CaptureSourceClock | `src/engines/physics_engines/pendulum/python/motion_matching/upper_body_capture.py:17` | partial — class discovered; not a claim of executed native physics |
| CaptureFrameCalibration | `src/engines/physics_engines/pendulum/python/motion_matching/upper_body_capture.py:31` | partial — class discovered; not a claim of executed native physics |
| PlanarityLowerBoundAssessment | `src/engines/physics_engines/pendulum/python/motion_matching/upper_body_capture.py:55` | partial — class discovered; not a claim of executed native physics |
| PendulumPhysicsEngine | `src/engines/physics_engines/pendulum/python/pendulum_physics_engine.py:36` | partial — class discovered; not a claim of executed native physics |
| PendulumScrewKinematics | `src/engines/physics_engines/pendulum/python/pendulum_screw_kinematics.py:36` | partial — class discovered; not a claim of executed native physics |

## Native Probe Source

Exact `/tmp/native_probe.py` used for the per-asset receipts above (exit 0 with per-item failures explicitly captured). An include fragment is not a standalone model; classify those failures using the table rather than the raw probe label.

```python
from pathlib import Path
import subprocess,xml.etree.ElementTree as ET,json
import mujoco
files=subprocess.check_output(['git','ls-files','src/**/*.xml'],text=True).splitlines()
for f in files:
 try:r=ET.parse(f).getroot()
 except ET.ParseError:continue
 if r.tag!='mujoco':continue
 try:
  m=mujoco.MjModel.from_xml_path(str(Path(f).resolve()));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
  for _ in range(10):mujoco.mj_step(m,d)
  print(json.dumps({'file':f,'status':'runnable','scope':'compile + forward + 10 native steps; no visual or scientific qualification','nq':m.nq,'nv':m.nv,'time':d.time}))
 except Exception as e: print(json.dumps({'file':f,'status':'broken in native probe','error':str(e)[:450]}))
```

## Independent Product Reachability Review

Audited production SHA: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Read-only source audit; no repository files, source, tests, branch, or GitHub state changed by this reviewer. Findings distinguish component implementation, registered API, user-visible entrypoint, native engine qualification, and empirical scientific qualification.

## Concrete Findings

### W1 — [HIGH] OpenCap Web Parity Is Claimed for an Unmounted Component

- Claim: `src/config/feature_parity.json:5`–12 labels OpenCap import + OpenSim handoff **parity** and names `OpenCapImportModal.tsx` as web surface.
- Actual desktop trace: Import button `src/engines/physics_engines/opensim/python/opensim_gui.py:435` → `_import_opencap_dialog` / `OpenCapImportAction(target_engine=self)` at `:496`–500 → loader and handoff in `src/engines/physics_engines/opensim/python/opencap_import_action.py:58`, `:73`, model/kinematics adapters at `:90` and `:103`; GUI `load_opencap_session` updates loaded model/session at `src/engines/physics_engines/opensim/python/opensim_gui.py:503`.
- Actual API trace: route registry lists `opencap` at `src/api/route_registry.py:127`; mandatory route discovery includes routers at `:404`–411. Endpoints `src/api/routes/opencap.py:96` and `:121` inspect/import local session paths. The import endpoint invokes the loader, returns metadata/column names (`:127`–141), but does not hand a session to an active engine, mutate engine manager, or return the complete trajectory.
- Actual React trace: `ui/src/components/opencap/OpenCapImportModal.tsx:43` defines component; its button only invokes a supplied `onImport` callback at `:69`–75. `rg -n 'OpenCapImportModal' ui/src --glob '!*.test.tsx'` returns only this definition/interface/docstring file, no production import/mount. No OpenCap request consumer is present in UI pages/API other than generated request types. UI routes (`ui/src/routes.ts:8`) expose generic Motion Capture, not an OpenCap parent action.
- Trigger: user opens the shipping React UI expecting the OpenCap trial selector/handoff advertised by parity. There is no mounted action that can invoke it.
- Impact: real backend and unit-tested component are stranded; component tests can pass while end-user OpenCap flow does not exist. This is a reachability/claim defect, not evidence the underlying OpenCap parser fails.
- Minimal repair: add a mounted session selection action with server-path/upload/access semantics, inspect→trial selection→import requests, and explicit imported-session handoff/playback contract. Until then, mark registry gap or qualify as component-only. API’s metadata-only result cannot by itself reproduce the desktop handoff.
- Acceptance: navigate from a real page, inspect a known session fixture, select nondefault trial, import via actual API, verify active engine/result state contains the chosen model/kinematics (or explicitly supported playback output). Assert no simulator data is invented when native OpenSim is absent. Do not accept `render(<OpenCapImportModal>)` alone as parity.
- Existing route tests: `tests/unit/api/test_routes_opencap.py:38`, `:62`; they validate endpoint responses, not React mounting or active-engine handoff.

### W2 — [MEDIUM] Swing Report Dialogs Are Intentionally Component-Complete but Stranded From Product Navigation

- `src/config/feature_parity.json:744`–751 marks report dialog **parity**, but notes **"Neither dialog is wired to a launcher tile or page yet."** This is admitted component parity, not hidden absence. The registry lacks a separate reachability status, so dashboards/agents can overread the green parity cell.
- React implementation `ui/src/components/analysis/swingReport/SwingReportDialog.tsx:61` invokes server-validated view at `:72` and exports package at `:98` through `ui/src/api/swingReport.ts:80`/`:94`. API handler exists (`src/api/routes/swing_report.py:73`) and uses shared `ReportViewModel`. This work should be reused, not rewritten.
- `rg -n 'SwingReportDialog' ui/src --glob '!*.test.*'` returns only component definition/docs; test mounts it explicitly at `ui/src/components/analysis/swingReport/SwingReportDialog.test.tsx:11`. `rg -n 'SwingReportDialog|swing_report_dialog' src --glob '*.py'` locates class definition `src/shared/python/ui/swing_report_dialog.py:44` and API docs, no production constructor/mount. No launcher tile is declared (registry `tiles: []`, `src/config/feature_parity.json:750`).
- Trigger/impact: researcher with an existing swing-report-v1 document has no product page/tile/menu action to reach the Full/Custom dialog, despite working library/API/component code. CLI/package consumers remain available; do not call the entire reporting feature broken.
- Minimal repair: mount existing component in Results/Model Explorer with an admitted serialized report document and provenance; desktop action reuses canonical dialog; add “reachable/entrypoint” dimension to parity authority. Avoid two independently invented report builders.
- Acceptance: a saved admitted result/report enters through real navigation and reaches dialog; withheld quantities remain disabled; selected Full/Custom package downloads and validates. Test absence of `report` gracefully. One mounted journey test per supported surface, beyond isolated component fixtures.

### W3 — [MEDIUM] Dataset UI Advertises Three Formats the Concrete Writer Rejects

Co-discovered with deprecated-architecture reviewer; independently reproduced here.

- Actual catalog: `src/api/routes/dataset.py:691` returns hdf5/sqlite/csv/**mat/json/c3d** at `:697`–707.
- Actual writer: `src/shared/python/data_io/_dataset_export_mixin.py:332` accepts only hdf5/sqlite/db/csv. Dispatch at `:356`–365 implements the same set.
- UI path: `ui/src/api/useDatasetGenerator.ts:176` fetches `/api/dataset/export/formats`; `ui/src/pages/DatasetGenerator.tsx:290` renders every format as a selectable option; its fallback still advertises JSON at `:297`. Export conversion `_converted_export_path` in `src/api/routes/dataset.py:727` calls the writer at `:740` and returns 400 on unsupported format (`:743`).
- Repro command below exited 0; actual outputs confirm all three advertised options are rejected before any writer executes. The arbitrary non-None object is sufficient for the format precondition, not a pretend valid dataset or native simulation.

```sh
PYTHONPATH=.:vendor/ud-tools/src /workspace/venvs/upstream/bin/python - <<'PY'
import asyncio
from src.api.routes.dataset import get_export_formats
from src.shared.python.data_io._dataset_export_mixin import _DatasetExportMixin
print('advertised', [x['format'] for x in asyncio.run(get_export_formats())])
for fmt in ['mat','json','c3d']:
    try: _DatasetExportMixin().export(object(), '/tmp/unused-audit-export', format=fmt)
    except Exception as exc: print(fmt, type(exc).__name__, str(exc).splitlines()[0])
    else: print(fmt, 'UNEXPECTED SUCCESS')
PY
```

Output: advertised six formats; `mat`, `json`, `c3d` each raise `PreconditionError: Export format must be one of: hdf5, sqlite, db, csv`. No files were generated. Contract hierarchy inherits ValueError (`src/shared/python/core/contracts/exceptions.py:18`, `:45`), so route conversion is expected to return 400 rather than a successful export. Full endpoint generation/export path not executed in this probe.

- Minimal repair: derive exposed formats and requirements from the actual writer registry. If MAT/JSON/C3D are product requirements, implement distinct dataset-schema-aware writers, not an unrelated recording serializer graft. Remove unsupported UI fallback options until implementations and dependency checks are real.
- Acceptance: for **each** advertised format create a valid small dataset, export through the public endpoint, reopen/roundtrip values/schema/provenance; missing optional dependency yields unavailable format reason rather than an unworkable selection. Existing API export test is CSV-only (`tests/unit/api/test_routes_dataset.py:159`).

## What Already Works Structurally and Must Not Be Misreported as Broken

1. Launcher distinguishes route/native-window/unavailable: `ui/src/pages/Dashboard.tsx:66`–91 resolves action, navigates valid routes, reports blocked reason, otherwise POSTs native launch. `ui/src/api/launcherReachability.ts:20` encodes the three outcomes; `ui/src/routes.ts:8` enumerates valid routes. A desktop-only feature refusing remote-browser execution is intentional, not a stranded route.
2. PINN tiles are deliberately library-only: `src/config/models.yaml:1188` and `:1202` advertise modes; dedicated `PhysicsInformedHandler` at `src/launchers/launcher_model_handlers.py:967` explicitly reports missing front-end (`:1000`) and returns no dockable UI (`:1006`). `src/launchers/task_launch_truthfulness.py:129`/`:142` ties these to measured-residual dataset blocker #11028. Installing JAX does **not** produce the absent front-end or residual dataset. Build a real task surface only after shipping-UI decision and scientific dataset admission; do not “fix” handler by reporting success.
3. Native viewer exports are a real CLI + desktop export-dialog + REST/MCP service, not missing whole feature. `src/tools/model_explorer/gui.py:607` opens Export Clips; `:620` Run Simulation; agent routes at `src/api/routes/agent_sim_run.py:69`/`:80`/`:91`/`:102` describe/validate/run/status. Browser clip playback/download is explicitly absent (`src/config/feature_parity.json:23`–31); this is a remaining product surface, not absence of native exporter.
4. Putting Studio JS physics is an intentionally retained compatibility implementation, not automatically deprecated dead code. `src/apps/putting_studio/SUNSET.md:29` retains the offline JS copy; parity fixture and no-network budget gates at `:31`–35 are explicit. Do not remove it merely to obey generic DRY. The notice at `:43`–45 explicitly avoids calibrated scientific claims.
5. models.yaml itself says readiness statuses are superseded by Matched Swing Program at `src/config/models.yaml:1`–6. “launcher.status: ready” is not engine dynamics qualification.
6. Bootstrap has an observable failure list (`src/launchers/embedded_tool_bootstrap.py:307`) and missing-adapter detector (`:263`–275). Warning emission is opt-in by environment for default manifest (`:278`–284), so absence of log warnings is not proof every tile embedded; integrate failure reporting in runtime readiness checks, do not infer all imports succeeded from bootstrap completion alone.

## Current Plan Review Using Read-Only Issue Snapshot

Snapshot files supplied by parent `/tmp/upstream-open-issues-page{1,2}.json` contain first 200 open issue/PR records. They are **not** an exhaustive historical issue search; absence from those pages cannot establish no existing issue. Source evidence remains pinned to audited SHA; issue bodies are live planning statements, not proof merged code implements them.

- **#14264 (Shipping UI Decision):** explicitly asks ADR deciding React/Tauri versus PyQt classic. This is a real dependency for new mounted UI work. Repo policy still calls PyQt canonical (CLAUDE feature-parity section), default launch/product direction differs. Recommend decide before doubling every feature control. Even if PyQt freezes, preserve analysis/service providers and explain deliberate exemptions in parity registry.
- **#15794 (Cross-Engine Feature Parity):** B2 immutable SimulationOutput/DynamicsQuery split and B6 serialized report/playback consumption are appropriate. They directly address the need for reusable report/consumer data. Add explicit product entrypoint journey tests to B6; otherwise component equivalence can remain green while reports stay unreachable (W2). B1 evidence-cell rules should represent UI reachability separately from native numerical qualification.
- **#16020 (React ISP Ribbon/MacKenzie):** issue body currently only links parent #16015; this child alone has no concrete integration/acceptance detail. Before implementation specify mounted Analysis/Simulation host, canonical state/frame/time source, control registration, dynamic ribbon/glyph update, unknown/degenerate ISP behavior, and real browser depth/occlusion test. Do not duplicate existing native world-glyph definition or infer UI operation from imported component alone.
- **#14276 (Packaging):** live body explicitly says Sidekick packaging remains on hold: docs/triage only. Do not mutate aliases/provider ownership as part of these UX repairs. Explain package/process discovery without turning packaging on.
- W1 OpenCap and W3 dataset formats did not appear explicitly in the reviewed 200-record snapshot. This is a search limit, **not** a recommendation to open duplicate issues. Compare original #11409/#11419 and broader UI epic before filing or implementing anything.

## Verification Ledger

Command (repository working directory):

```sh
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg XDG_CACHE_HOME=/workspace/cache /workspace/venvs/upstream/bin/python -m pytest tests/config/feature_parity/test_registry.py tests/launchers/test_task_launch_truthfulness.py tests/unit/api/test_routes_opencap.py -q --no-cov > /tmp/upstream-feature-tests.log 2>&1
```

Exit **0**, all 50 displayed test items passed. Unit/API tests do not mount real React routes or native OpenSim; passing them alongside W1/W2 demonstrates their coverage boundary, not contradictory evidence. `tests/config/feature_parity/test_registry.py:3`–8 describes schema/path/coverage checks; `:119` checks path existence, not production import reachability. No browser runtime, native OpenSim, actual OpenCap engine trajectory, or full dataset-export request was run by this reviewer.

## Complete Declared Feature-Gap Inventory

Registry totals: {'parity': 51, 'gap': 17, 'exempt': 19}. These are declared statuses, not newly executed acceptance results.

| Feature | Exact Registry Source | Declared Tracking Issue | Existing Surface |
|---|---|---|---|
| tools.native_viewer_export | `src/config/feature_parity.json:23` | #15150 | pyqt=src/tools/native_viewer_export/cli.py; api=src/api/routes/agent_sim_run.py; web=None |
| motion_matching.kinetic_match | `src/config/feature_parity.json:33` | #15150 | pyqt=src/shared/python/motion_matching/kinetic_match.py; api=src/api/routes/agent_sim_run.py; web=None |
| tools.golf_environment | `src/config/feature_parity.json:43` | #15150 | pyqt=src/tools/golf_environment/gui.py; api=None; web=None |
| tools.swing_report_package | `src/config/feature_parity.json:62` | #15725 | pyqt=src/tools/swing_report_package/gui.py; api=None; web=None |
| launcher.min_maturity | `src/config/feature_parity.json:90` | #15150 | pyqt=src/launchers/launcher_orchestrator.py; api=src/api/routes/launcher.py; web=None |
| tools.model_explorer.results_playback | `src/config/feature_parity.json:464` | #12878 | pyqt=src/tools/model_explorer/results_playback_panel.py; api=None; web=None |
| tools.model_explorer.playback_shot_card | `src/config/feature_parity.json:474` | #12878 | pyqt=src/tools/model_explorer/playback_flight_panel.py; api=None; web=None |
| tools.model_explorer.run_simulation_dock | `src/config/feature_parity.json:484` | #15150 | pyqt=src/tools/model_explorer/run_dock.py; api=None; web=None |
| tools.model_explorer.results_playback_ball | `src/config/feature_parity.json:494` | #15150 | pyqt=src/tools/model_explorer/playback_ball_overlay.py; api=None; web=None |
| tools.model_explorer.frankenstein_assembly | `src/config/feature_parity.json:504` | #11651 | pyqt=src/tools/model_explorer/frankenstein_editor/assembly_panel.py; api=src/api/routes/model_explorer_assembly.py; web=None |
| tools.rate_of_closure | `src/config/feature_parity.json:541` | #11987 | pyqt=vendor/ud-tools/src/rate_of_closure/launch_pyqt6.py; api=src/api/local_server.py; web=ui/src/pages/ImpactExplorer.tsx |
| tools.bunkershot3d_workbench | `src/config/feature_parity.json:570` | #12536 | pyqt=src/tools/bunker_shot_gui/gui.py; api=src/api/routes/bunker_workbench.py; web=ui/src/pages/BunkerWorkbench.tsx |
| lifting.five_lift_viewing | `src/config/feature_parity.json:699` | #11748 | pyqt=src/launchers/exercise_dashboard.py; api=src/api/routes/lifting.py; web=ui/src/pages/LiftBaseline.tsx |
| simulation.swing_flight_pipeline | `src/config/feature_parity.json:780` | #15150 | pyqt=src/tools/swing_flight_pipeline/gui.py; api=None; web=None |
| matching.tour_matching_viewer | `src/config/feature_parity.json:790` | #15150 | pyqt=src/tools/tour_matching_viewer/__main__.py; api=None; web=None |
| tools.training_controller | `src/config/feature_parity.json:800` | #15150 | pyqt=src/tools/training_controller/__main__.py; api=None; web=None |
| biomech.physics_informed_models | `src/config/feature_parity.json:810` | #15150 | pyqt=None; api=None; web=None |

## Independent Pipeline and Lifecycle Map

Audited source SHA: `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`. Read-only source investigation; no repository file, Git state, or GitHub mutation. This review covers concrete high-level paths, not a claim of exhaustive native qualification. All line citations refer to that source SHA even when the parent checkpoints documentation commits.

## How the Paths Actually Divide

| Path | Trace and Source Evidence | What Works / What Is Limited |
|---|---|---|
| Modern full-body matched swing | ADR0051 designates `MatchingPlant`+receipts canonical (`docs/adr/0051-matched-swing-abstraction.md:29`). CLI `src/shared/python/motion_matching/pipeline/cli.py:1604` -> `run_pipeline` -> `_simulate_and_receipt` at :1589; plant protocol `src/shared/python/motion_matching/pipeline/plant.py:1`; receipt acceptance calls `evaluate(..., Horizon.G3)` in `src/shared/python/motion_matching/pipeline/receipt.py:217`. | This is the intended full-body optimization, tracking, native forward-dynamics and attested acceptance path. A plot/kinematic fit from the CIR path does NOT establish this acceptance. Native cross-engine full pipeline not executed by this reviewer. |
| CIR observation ingestion and retained simple matching | `src/shared/python/motion_pipeline/api.py:255` -> `MotionPipeline` -> adapter/preprocess/scaling/IK/matching; default geometric IK (`src/shared/python/motion_pipeline/orchestrator.py:168`) and MuJoCo matching (:172). Coarse matcher selection maps MuJoCo/Drake/Pinocchio to concrete solver classes (:492). Failed matcher result remains failed (:530), no silent success promotion. | CIR ingestion remains supported for MS-85 (ADR0051 :54); not all old solver choices are supported. Adapters and defaults have moved ahead of portions of documentation/helpers. |
| Retired native IK and placeholder matching | `src/shared/python/motion_pipeline/ik/base.py:243` refuses MuJoCo, OpenSim and Drake; surviving geometric and Pinocchio constructors at :249/:254. Matching factory refuses experimental backends unless explicit opt-in (`src/shared/python/motion_pipeline/matching/base.py:609`); RRA returns success=False (`src/shared/python/motion_pipeline/matching/rra.py:64`); CMC likewise (`src/shared/python/motion_pipeline/matching/cmc.py:255`). | These are intentionally retired/fail-closed, not hidden native implementations to revive indiscriminately. Source class presence is not functional availability. Existing test `tests/unit/motion_pipeline/test_motion_pipeline_retirement.py:37` enforces retirement. |
| CIR/canonical pose bridge | `src/shared/python/pose_interchange/cir_bridge.py:50` maps canonical pose to CIR, meters and degree->radian conversions at :68. | Implemented interoperability seam; not proof that arbitrary model joint names/semantic axes map anatomically. No bridge native accuracy claim made here. |
| Pose Studio lightweight live kinematics | `src/shared/python/pose_interchange/services/mujoco.py:264` returns native service if installed, otherwise named MockKinematicsService. Mock FK uses canonical landmark positions and identity rotation (`src/shared/python/pose_interchange/services/_mock.py:1`). | Intentional sketch/editor capability; not scientific full-body dynamics. Mock `.step` explicitly raises CapabilityError (:117). Do NOT classify this as a silent physics substitute without tracing a caller ignoring capabilities. Native MuJoCo service `.joint_limits` returns empty mapping (:258), an explicit unwired anatomical-limit source (#8887), not an engine validation guarantee. |
| API simulation lifecycle | `src/api/services/simulation_service.py:928` offloads CPU work through anyio worker thread (:960); `_run_simulation_sync` reserves run state (:808), executes preparation/recording/analysis/persistence; `_execute_sync_pipeline` records actual timing/meta (:892), register_completed_run (:901), then returns response. Store cleanup isolates owned engine (`src/api/services/simulation_runs.py:224`). | This is materially implemented, not just a mock route. Existing async/isolation tests execute and pass, but the optional single-run containment admission has an atomicity gap (P01 below). Persistent successful run status is not equivalent to physics qualification. |
| C3D playback versus scientific match | `src/api/routes/motion_capture.py:498` explicitly imports C3D into a playback-ready recording and optional pipeline config uses geometric/MuJoCo defaults (:490). | Marker recording/playback is a useful product feature even if a full-body dynamics fit is not accepted; distinguish recording availability from solver qualification in UI/roadmap. |

### Second Pass — Installed UI Toolchain, Mounted Analysis Paths, and Polling Lifecycle

Production source SHA remains `c2ca26a95243b1f1ffe006fcc8cc1fae5a778528`; audit-only documentation commits by the parent do not change these source citations.

#### Existing UI Toolchain Validation

`ui/package.json:11` defines `build = tsc -b && vite build`; `:22` defines `type-check = tsc -b --noEmit --force`; `:17` defines `test:run = vitest run`. Installed `ui/node_modules` was present, so no package installation, dependency declaration, or lockfile update was needed. Used the existing type-check rather than a build which would rewrite `ui/dist`. TypeScript build-info caches are configured under ignored `node_modules/.tmp` (`ui/tsconfig.app.json:4`, `ui/tsconfig.node.json:4`), not production source.

Both commands ran in `/workspace/UpstreamDrift/ui`:

```sh
npm run type-check > /tmp/upstream-ui-typecheck.log 2>&1
```

Exit **0**. This type-checks the installed dependency graph; it is not a native Tauri bundle or real-browser scientific test.

```sh
npm run test:run -- src/api/launcherReachability.test.tsx src/api/useDatasetGenerator.test.ts src/pages/DatasetGenerator.test.tsx src/components/analysis/CounterfactualPanel.test.tsx src/components/analysis/LoopNullSpacePanel.test.tsx src/components/visualization/IspStaticScene.test.tsx > /tmp/upstream-ui-wiring-tests.log 2>&1
```

Exit **0**; **6 files / 61 tests passed**, 5.16 seconds. Network/render environments are mocked or jsdom in these existing suites. They establish those component/contract assertions; they do not establish actual API+browser+native-engine end-to-end operation or invalidate the missing-mount findings.

#### Three Trace Results

| Route / Feature | Production Entry → Component → Data Hook → Server | What Works / What Remains |
|---|---|---|
| Counterfactual analysis | `/tools/analysis` (`ui/src/routes.ts:21`) → `AnalysisToolsPage` imports at `ui/src/pages/AnalysisTools.tsx:14`, mounts `CounterfactualPanel` at `:189` → `useCounterfactual` (`ui/src/components/analysis/CounterfactualPanel.tsx:127`) → GET kinds at `ui/src/api/useCounterfactual.ts:95`, POST run at `:110`, poll `/api/simulate/status/...` at `:118` → actual server capability/run endpoints `src/api/routes/analysis.py:87` and `:112` | This feature **is mounted and connected**, unlike the OpenCap/report fragments. The hook checks `isMountedRef` after response and delay (`ui/src/api/useCounterfactual.ts:114`, `:121`, `:133`), providing a useful lifecycle pattern. Optional engine/native numerical behavior remains separately qualified; unit tests passing is not cross-engine scientific proof. |
| Loop-nullspace analysis | Same analysis page imports `LoopNullSpacePanel` at `ui/src/pages/AnalysisTools.tsx:18`, mounts at `:202` → `ui/src/components/analysis/LoopNullSpacePanel.tsx:47` uses job hook; request assembled at `:112` and submitted at `:119` → `ui/src/api/useLoopNullspaceJob.ts:58` → concrete POST/GET/DELETE functions in `ui/src/api/loopNullSpace.ts:474`, `:486`, `:496` | Preset-driven launch, job polling and cancel are actually wired. Lifecycle unmount race W4 below is a concrete defect in this otherwise reachable feature. |
| Dataset export | `/tools/dataset` (`ui/src/routes.ts:20`) → `DatasetGeneratorPage` consumes `useDatasetGenerator` → catalog fetch `ui/src/api/useDatasetGenerator.ts:176` → selector `ui/src/pages/DatasetGenerator.tsx:290` → page `handleExport` at `:77` → hook Blob GET `ui/src/api/useDatasetGenerator.ts:270` → `src/api/routes/dataset.py:790` export route and converter `:727` | Mounted and connected; download URL/object URL cleanup exists (`ui/src/api/useDatasetGenerator.ts:271`–278). Concrete defect is the catalog/writer mismatch W3, not general absence of export wiring. Existing page tests manually construct JSON format objects (`ui/src/pages/DatasetGenerator.test.tsx:76`) and only assert export handler CSV arguments (`:159`), so passing tests do not validate every actual advertised server format. |

#### W4 — [MEDIUM] Nullspace Polling Can Restart After Component Unmount

- Source: `ui/src/api/useLoopNullspaceJob.ts:34` registers only `stopTimer` as effect cleanup. `stopTimer` at `:29` clears a pending timer but neither aborts a fetch nor increments `run.current`.
- Trigger: a polling timeout callback has fired, and its `await getLoopNullspaceJob(jobId)` at `:39` is in flight when the user leaves the Analysis page. Cleanup runs, then the in-flight response resolves with a nonterminal job.
- The token guard at `:40` still passes because unmount did not invalidate the generation. Callback writes state at `:41` and recursively schedules another timer at `:42`. Thus a detached panel continues polling until terminal/error; repeated navigation can retain background network work/state closures. This does not require a native engine, only an in-progress async job.
- Minimal surgical repair: unmount cleanup invalidates `run.current`, clears timer and aborts in-flight request via AbortController passed through the existing `getLoopNullspaceJob(..., signal)` seam (`ui/src/api/loopNullSpace.ts:486`). Ensure a stale POST response cannot start polling after unmount either (`ui/src/api/useLoopNullspaceJob.ts:58`–62). Preserve cancel/generation semantics for rapid successive runs.
- Acceptance: real React `renderHook` with deferred POST and deferred poll response; start → unmount while each request is pending → resolve response → advance timers. Assert no post-unmount GETs or new timers, aborted request signal where supported, and remount/new run still polls correctly. Existing 61 tests passed without this scenario; no test was changed to add coverage in this audit.
- Reproduction: `node /tmp/upstream-poll-unmount-probe.cjs`, repository working directory, exit **0**. It transpiles the **unchanged actual hook source** with the installed TypeScript package and executes it with an isolated hook/scheduler test double, captures the real registered effect cleanup, defers the real hook’s poll-await completion, then resolves it after cleanup. This is exact closure/lifecycle logic evidence, not a full browser or React-runtime reproduction. Output:

```text
timers just after unmount cleanup 0
timers after in-flight response resolves 1 post-cleanup state writes 1
```

Exact probe source retained here for persistence:

```javascript
const fs = require('fs');
const vm = require('vm');
const ts = require('/workspace/UpstreamDrift/ui/node_modules/typescript');
const source = fs.readFileSync('/workspace/UpstreamDrift/ui/src/api/useLoopNullspaceJob.ts', 'utf8');
const output = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
let cleanup, resolvePoll, nextId = 0;
const pending = new Map();
let cleanupHasRun = false, lateStateWrites = 0;
const react = {
  useRef: x => ({ current: x }), useCallback: fn => fn,
  useState: x => [x, () => { if (cleanupHasRun) lateStateWrites++; }],
  useEffect: fn => { cleanup = fn(); },
};
const api = {
  LOOP_NULLSPACE_POLL: { initialMs: 10 },
  submitLoopNullspaceJob: async () => ({ job_id: 'job-1', status: 'running' }),
  getLoopNullspaceJob: () => new Promise(r => resolvePoll = r),
  isTerminalLoopNullspaceJob: x => x.status === 'completed',
  nextLoopNullspaceDelay: x => x * 2,
};
const context = {
  exports: {}, require: name => name === 'react' ? react : api,
  setTimeout: fn => { const id = ++nextId; pending.set(id, fn); return id; },
  clearTimeout: id => pending.delete(id),
};
vm.runInNewContext(output, context);
(async () => {
  const hook = context.exports.useLoopNullspaceJob();
  await hook.start({ source_id: 'x', engine: 'mujoco' });
  const [id, callback] = pending.entries().next().value;
  pending.delete(id);
  const inFlight = callback();
  cleanup(); cleanupHasRun = true;
  console.log('timers just after unmount cleanup', pending.size);
  resolvePoll({ job_id: 'job-1', status: 'running' });
  await inFlight;
  console.log('timers after in-flight response resolves', pending.size, 'post-cleanup state writes', lateStateWrites);
  if (pending.size !== 1 || lateStateWrites !== 1) process.exitCode = 1;
})();
```

#### React ISP — Implemented Static Geometry, Stranded Product Scene, Dynamic Controls Still Pending

- `ui/src/components/visualization/IspStaticScene.tsx:107` is a real Three.js/React component supporting disc, wedge, FSP and combined modes. It accepts already parsed `scene` and externally controlled `frameIndex`; mode selection exists at `:125` and mesh rendering at `:153`–167. It disposes old generated geometries in effects (`:121`–123), so there is no demonstrated geometry leak here.
- Frame conversion **is already correct**: helper declares proper right-handed world-Z-up→Three-Y-up `(x,z,-y)` (`ui/src/types/ispScene.ts:40`) and actual geometry applies it to hub and bases (`ui/src/components/visualization/IspStaticScene.tsx:28`, `:48`–51). A Y-up grid/camera alone is therefore not evidence of a frame bug. Tests assert determinant +1 (`ui/src/components/visualization/IspStaticScene.test.tsx:27`).
- Runtime scene schema enforces expected `world_z_up` and monotonic timestamps (`ui/src/types/ispScene.ts:117`–124). Its type already carries `mackenzie_force`, `omega_plane_rad_s`, `inclination_rate_deg_s` (`:17`–24), but static component does not render force arrows or these readouts, nor a dynamic ribbon.
- `rg -n 'IspStaticScene|isp_scene|IspScene' ui/src --glob '!*.test.*'` finds definitions/types/fixture plus the component itself, **no production page mount, scene loader API hook, or player feeding frameIndex**. This is implemented static work waiting for integration, not a broken native MuJoCo renderer.
- #16020 WP-5 is therefore correctly directed at the missing dynamic/mounted layer. Reuse the current schema/geometry/conversion and add actual route host plus scene transport, timeline and ribbon/force/readout controls. Acceptance must navigate a real page, load a saved admitted scene, advance a frame, verify geometry and force/readouts update, verify invalid frame withholds values, and test depth/occlusion in actual browser WebGL. Jsdom’s mocked Canvas/OrbitControls is not enough for final visual qualification.

## Deeper Native Readiness Correction

The native MuJoCo generated golfer is runnable/renderable but its generic API/dashboard recording and analysis are **broken** for the actual `nq=50`, `nv=49`, `nu=43` shape: recorder accepts actuator commands into generalized-force buffers. Even `nu=nv` is not sufficient: a native gear-5 actuator yields fivefold wrong ZVCF attribution. Detailed real SDK repro, output and source are preserved as E01/E02 in dossier 02 (`src/shared/python/dashboard/recorder.py:215`, `src/shared/python/dashboard/_recorder_recording.py:40`, `src/shared/python/dashboard/_recorder_analysis.py:50`). Therefore “model runnable” does not mean its entire product workflow works.

Astra also corrected raw bilateral Shadow-hand status: direct XML load fails, while the public namespacing builder at `src/engines/physics_engines/mujoco/python/grip_lab_adapter.py:295` succeeds natively. The supported grip lab is not labeled broken on raw-asset evidence.

## Real Application and Provider Readiness Summary

Actual main FastAPI lifespan, SQLite initialization, manifest and OpenAPI generation ran in fresh processes without mocked services. Six health/readiness/manifest/schema requests returned HTTP 200. Expanded schema contains 889 paths; this is route discovery, not 889 executed endpoint tests. A direct actual native service call on the small MuJoCo pendulum completed two steps with three samples and temporary JSON persistence. It did not exercise authenticated HTTP `/simulate`, optional full-golfer analysis or missing native SDKs. Full commands, isolation and source are retained in dossier 03's application-readiness receipt.

Provider identity matters: REST ball flight invokes the SciPy constant-spin model and completed 600 samples, while matched-swing/core flight correctly refuses the missing versioned Rust kernel. Those are distinct physics providers, not interchangeable validation receipts (`src/api/routes/ball_flight.py:222`, `src/shared/python/physics/ball_simulator.py:160`). Bunker F1 is explicitly 2D plane strain, not resolved 3D grains (`src/bunkershot3d/solvers/capability.py:1`). The current putting integrator has its 5/7 rolling correction; the active generic adapter still violates slope/bias query identities (B01 in dossier 02).

### Working Versus Incomplete Path Matrix

| Product Boundary | Executed or Inspected Evidence | Current Disposition |
|---|---|---|
| Main server startup/readiness | Real lifespan + six HTTP 200 responses; `src/api/routes/observability.py:43` | Infrastructure readiness works; optional SDK/inference/scientific acceptance is not part of this check. |
| Generic simulation, simple pendulum | Real service prepare → native step → record → persist → response | Working on the tiny fully actuated fixture. |
| Generic simulation analysis, flagship golfer | Actual model 50/49/43; E01/E02 | Recorder dimension handling broken; actuator transmission misattribution can silently occur even with matching dimensions. |
| Modern full-body matching | `docs/adr/0051-matched-swing-abstraction.md:29` | Canonical MatchingPlant/receipts path; full native multi-engine qualification unverified here. |
| Retained CIR ingestion | Geometric+MuJoCo defaults and passing retirement/skeleton tests | Supported limited ingestion; old advertised single-engine CLI binds retired IK and is stranded. |
| React analysis | Type-check and 61 selected Vitest tests | Counterfactual/null-space/dataset paths mounted; no real browser end-to-end claim. |
| React OpenCap / old Full-Custom report dialog / static ISP | W1/W2/W4 and source reachability | Implemented components/providers with missing production mounts or lifecycle refinements; do not rewrite working geometry/parsers. |
| Prepared bilateral Shadow-hand lab | Astra native build/forward/step | Working supported product loader; raw include asset direct load alone fails. |
| Generic run cancellation/deadline/retention | P04/P05; real completed engine retained after shutdown | Helpers exist but important lifecycle connections are stranded. No stress/flood or memory-growth benchmark performed. |
| Tools compatibility seams | 44 ownership rulings, selected identity tests | 16 pending ownership rulings; healthy aliases coexist with proven stranded fixes. Sidekick packaging hold remains. |
