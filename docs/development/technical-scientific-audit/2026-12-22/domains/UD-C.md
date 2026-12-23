# UD-C: MuJoCo, MyoSuite and JAXSim Engine Layers

Findings in this domain: 24 (6 High, 17 Medium, 1 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The MuJoCo engine adapter itself (`physics_engine.py`: `compute_inverse_dynamics`, `compute_ztcf`,
`compute_zvcf_v2`/`zvcf_same_branch.py`, contact-force extraction, energy readout) is in good shape and
matched independent references in every check run. The problems are in the **analysis layer built
around it**, which is older, largely duplicated, and only shape/finite-tested:

- The documented motion-capture inverse-dynamics solver returns **zero torque for any acceleration**
  (UD-C-01, Critical) because `mj_forward` overwrites the prescribed `qacc` before `mj_inverse` runs.
- Torque and power telemetry report `ctrl` and `actuator_force·qvel`, ignoring actuator gear, while the
  shipped golf models use gears of 15–150 (UD-C-02); the same models' `gear × ctrlrange` gives joint
  torque limits of 10–19.5 kN·m where the docs state 100–150 N·m (UD-C-03).
- The counterfactual `residual` advertised as an oracle check is algebraically zero and cannot detect a
  wrong component (UD-C-04). A second, GUI-facing counterfactual implementation disagrees with the
  engine's ZTCF and uses the pre-SPEC-§4 naming (UD-C-08).
- MyoSuite muscle analysis produces sign-reversed muscle joint torques and corrupted moment arms for
  every muscle after the first (UD-C-05); its ZTCF leaves muscle forces switched on (UD-C-06).
- The "MyoSuite musculoskeletal" models offered in the MuJoCo tab are 4–5-motor stick-figure
  placeholders documented as 290-muscle validated models (UD-C-07).

**Environment disclosure.** All reproductions ran on **mujoco 4.2.0** (shared audit venv), whereas the
repository pins `mujoco>=3.6.0,<4.0.0` (`pyproject.toml:33`, `:153`). Every reproduced defect is a logic
error independent of that version difference, but an implementer must re-run the reproduction on the
pinned 3.x line. `jax`, `jaxsim` and `myosuite` are **not installed**: the JAXSim backend was audited by
reading only, and the MyoSuite muscle/drift code was exercised on a raw-MuJoCo muscle model through a
minimal `sim` shim (it only needs `sim.model`, `sim.data`, `sim.forward()`).

Counts: 1 Critical, 8 High, 14 Medium, 1 Low.

## Coverage Ledger

Paths are relative to `src/engines/physics_engines/` unless they start with `src/`, `tests/` or `docs/`.
`MHG` = `mujoco/python/mujoco_humanoid_golf`.

**Read in full**

- `MHG/physics_engine.py`, `MHG/zvcf_same_branch.py`, `MHG/counterfactuals.py`, `MHG/drift_control.py`
- `MHG/kinematic_forces/analyzer.py`, `MHG/kinematic_forces/types.py`, `MHG/jacobian_utils.py`,
  `MHG/_effective_mass_kernel.py`
- `MHG/power_flow.py`, `MHG/interface_power.py`, `MHG/mujoco_rw_joint.py`,
  `MHG/segment_kinetic_energy_provider.py`
- `MHG/_id_core.py`, `MHG/_id_solver_mixin.py`, `MHG/_id_export.py`, `MHG/_id_models.py`,
  `MHG/inverse_dynamics.py`
- `MHG/rigid_body_dynamics/induced_acceleration.py`, `MHG/rigid_body_dynamics/common.py`
- `myosuite/python/_dynamics.py`, `myosuite/python/_drift_control.py`
- `mujoco/myo_sim/body/myobody.xml` (first 60 lines; whole kinematic tree and option block)
- `tests/unit/engines/mujoco/test_inverse_dynamics.py`,
  `tests/unit/engines/mujoco/test_qacc_oracle_residual_16537.py`

**Read in part (line ranges)**

- `MHG/biomechanics.py` 1–560; `MHG/gui/tabs/plotting_tab.py` 255–430; `MHG/gui/tabs/physics_tab.py` 196–240
- `MHG/rigid_body_dynamics/rnea.py` 1–120; `MHG/pinocchio_interface.py` 140–154, 290–300, 529–560
- `MHG/control_system.py` 276–300; `MHG/_advanced_controller.py` 400–425; `MHG/verification.py` 70–100
- `mujoco/_golf_swing_upper_body_xml.py` 1–60, 136–218; `mujoco/_golf_swing_full_body_xml.py` 253–270;
  `mujoco/_golf_swing_advanced_xml.py` 403–412; `mujoco/pendulum_models_xml.py` 1–25;
  `MHG/models_pendulum.py` 1–18
- `myosuite/python/muscle_analysis.py` 60–420; `myosuite/python/_engine_init.py` (body);
  `myosuite/python/_muscle_interface.py` (body); `myosuite/python/golfer_scene.py` 110–135, 600–640
- `jaxsim/jaxsim_backend.py` 235–262, 325–405, 500–548, 620–708
- `mujoco/docs/MUSCULOSKELETAL_MODELS.md`, `mujoco/docs/GOLF_SWING_MODELS.md` (grep-located claims only)

**Swept (grep / structural only)**

- `jaxsim/parameter_gradients.py` (function list; autodiff-vs-central-difference validator present)
- `MHG/telemetry.py`, `MHG/force_torque_source.py`, `MHG/ground_contacts.py`, `MHG/grip_efc.py`,
  `MHG/advanced_kinematics.py`, `MHG/joint_analysis.py`, `MHG/sim_*_mixin.py`, `MHG/motion_optimization.py`,
  `MHG/grip_contact_sim.py`, `MHG/grip_bushing.py`, `MHG/muscle_mechanics.py` — pattern sweep for
  `placeholder|synthetic|simplified|approximat|fallback|M = np.eye|NotImplemented`
- All compiled MJCF strings/files listed under "Executed checks" (parameter sweep, not line reading)
- Assertion-strength count over nine `tests/unit/engines/mujoco/test_*.py` files

**Not examined**

- `MHG/motion_matching/**`, `MHG/perturbation/analyzer.py`, `MHG/native_*` replays, `MHG/screw_theory/**`,
  `MHG/rigid_body_dynamics/{aba,crba}.py` (planned numeric cross-check against MuJoCo not run),
  `MHG/spatial_algebra/**` (thin re-exports), all `MHG/gui/**` except the two tabs above, video/recording
  modules, `mujoco/docker/**` (`iaa_helper.py`, `sim.py`), all MATLAB files under `mujoco/`
- `myosuite/python/` other than the files above: `replay.py`, `native_*`, `perturbation/analyzer.py`,
  `force_adapter.py`, `canonical_adapter.py`, `golfer_grip_adapter.py`, `muscle_mechanics`-related
  modules, `coordinate_map_anthro.json`, `motion_matching/AUDIT.md`
- `jaxsim/` rollout (`jaxsim_backend.py` 262–325), capability table, loader/probe, README
- `MHG/models/generated/golfer.xml` beyond the compile-level sweep; mesh/skin assets

**Executed checks** (scripts in `<audit-workdir>/UD-C/`;
run as `. ./env.sh && timeout 120 $PY <script>`)

| Script                    | What it checks                                                                                                                                                        | Result                                                                                           |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `r01_inverse_dynamics.py` | `InverseDynamicsSolver` vs `M a + qfrc_bias`; `compute_induced_accelerations`; `decompose_forces`                                                                     | FAIL ×3 (UD-C-01, -10, -21); `RecursiveNewtonEuler.compute` PASS                                 |
| `r02_batch.py`            | counterfactual residual with seeded bug; servo actuators; two ZTCF paths; gear in power; Coriolis matrix; centrifugal direction; KE components; effective mass        | FAIL (UD-C-04, -11, -08, -02, -12, -13); KE and effective mass PASS                              |
| `r03_batch.py`            | interface power; free joint; multi-joint body; contact forces; stale mass matrix; null-space projector; induced accelerations; live-state mutation; body acceleration | FAIL (UD-C-14, -17, -15, -09, -16); contact forces and body acceleration PASS                    |
| `r04_models.py`           | compile + parameter sweep of 13 MJCF models                                                                                                                           | 2 compile failures (UD-C-18); torque limits (UD-C-03); no inertia triangle-inequality violations |
| `r05_golf_models.py`      | default-pose contacts, equality violation, passive stability of 4 golf models                                                                                         | UD-C-19; no NaN/instability warnings in 0.5 s passive                                            |
| `r06_myosuite.py`         | MyoSuite moment arms / muscle torques / ZTCF on a 2-muscle MuJoCo model                                                                                               | FAIL (UD-C-05, -06)                                                                              |
| `r07_shaft.py`            | flexible-shaft state after 200 driven steps                                                                                                                           | FAIL (UD-C-23)                                                                                   |
| `r08_pendulum_xml.py`     | compile every MJCF string in `pendulum_models_xml.py` and `models_pendulum.py`                                                                                        | 2 FAIL (UD-C-18), 6 compile                                                                      |

## Verified Correct

- `MuJoCoPhysicsEngine.compute_inverse_dynamics` (`MHG/physics_engine.py:660-691`): sets `qacc` then calls
  `mj_inverse` with no intervening `mj_forward`; by reading, and consistent with the reference in r01.
- `RecursiveNewtonEuler.compute` (`MHG/_id_core.py:181-246`): returned `[8.74234871 0.83833069]`, identical
  to `M a + qfrc_bias` on the double pendulum (r01).
- `MuJoCoPhysicsEngine.compute_ztcf` (`MHG/physics_engine.py:897-957`) uses actuation-disabled forward
  dynamics on scratch data and includes passive forces (r02-C: `[-26.73 87.09]`, equal to the oracle).
- `zvcf_same_branch.py` and `compute_zvcf_v2`: difference of two forward solves on one frozen constraint
  branch, branch tuple compared, matches ADR-0062 / SPEC §4 (by reading).
- `compute_contact_forces` / `get_contact_forces`: 2 kg box at rest gives `[~0, ~0, 19.62]` N = m·g (r03-M).
- `KinematicForceAnalyzer.compute_kinetic_energy_components`: total `0.8204180476763663` vs
  `½vᵀMv = 0.8204180476763667` (r02-H). `compute_effective_mass`: `0.7327043416` vs `0.7327043417` (r02-I).
- `compute_coriolis_forces_rne` and `decompose_coriolis_forces` (`analyzer.py:262-348`) by reading.
- `InducedAccelerationAnalyzer._body_world_acceleration`: free-falling body gives `[0 0 -9.81]` (r03-R).
- Robertson–Winter joint power from `cfrc_int` (`mujoco_rw_joint.py`): child + parent power `[6.0, 6.0]`
  equals `τ·q̇` for single-joint bodies (r03-J). (The other fields of that frame are wrong — UD-C-14.)
- `BiomechanicalAnalyzer.compute_energies` reads `data.energy` as `[potential, kinetic]`, the correct order.
- `power_flow._compute_energy_conservation_residual` derivation (`power_flow.py:222-249`) by reading.
- All compiled models satisfy the inertia triangle inequality; total masses are plausible
  (49.6–87.4 kg); integrators/timesteps are RK4 at 1–2 ms (r04).
- JAXSim `[linear; angular] ↔ [angular; linear]` permutations are applied consistently to vectors,
  matrices (rows and columns) and Jacobians (`jaxsim_backend.py:645-708`); `compute_mass_matrix` asserts
  SPD; missing JAXSim raises `ImportError` rather than falling back to another engine (by reading).
- MyoSuite `compute_zvcf_v2` fails closed for any model with activation states, limits or non-joint
  transmissions (`_drift_control.py` `verified_force_elements`), so it cannot silently mis-attribute
  muscle models (by reading).

## Prior-Review Status

| Prior ID                       | Title                                                                                       | Status now                                                                                 | Evidence                                                                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| F-UD-003                       | MuJoCo→Pinocchio wrapper feeds raw `qvel` to Pinocchio (free-joint velocity frame mismatch) | **Still open** — unchanged                                                                 | `MHG/pinocchio_interface.py:147` and `:297` `v = self.data.qvel.copy()`; quaternion is reordered for `q` but `v` is passed through |
| F-UD-034                       | `PinocchioWrapper` energy test asserts only `KE >= 0`                                       | **Still open** — unchanged                                                                 | `tests/unit/engines/mujoco/test_pinocchio_interface.py:133` `assert ke >= 0.0`                                                     |
| #8870 (remediation doc)        | JaxSim has engine/loader/probe/ADR but no launcher tile                                     | Not re-verified (launcher config is outside this slice)                                    | —                                                                                                                                  |
| #16537 (in code)               | Counterfactual residual must be a `data.qacc` oracle, not tautological                      | **Claimed fixed, not fixed** for the counterfactual component                              | UD-C-04                                                                                                                            |
| #16729 (in code)               | Drift path must carry zero actuator torque                                                  | Fixed in `drift_control.py` and `physics_engine.compute_ztcf`; **not** applied in MyoSuite | UD-C-06                                                                                                                            |
| F-UD-008 / F-UD-028 / F-UD-042 | Shared `ztcf_zvcf` / mosaic regressor                                                       | Outside slice; not re-checked                                                              | —                                                                                                                                  |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                                        |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ------------------------------------------------------------------------------------------------------------ |
| [`UD-C-01`](../issues/UD-C-01-make-inversedynamicssolver-compute-required-torques-use-the.md)  | High     | implementation-bug  | Confirmed-Reproduced | S    | Make `InverseDynamicsSolver.compute_required_torques` Use the Prescribed Acceleration                        |
| [`UD-C-02`](../issues/UD-C-02-report-actuator-torque-and-power-in-joint-space-include-gear.md) | High     | units               | Confirmed-Reproduced | S    | Report Actuator Torque and Power in Joint Space (Include Gear)                                               |
| [`UD-C-03`](../issues/UD-C-03-correct-golf-model-actuator-limits-gear-ctrlrange-is-10-19-5.md) | High     | scientific-accuracy | Confirmed-Reproduced | M    | Correct Golf-Model Actuator Limits (`gear × ctrlrange` Is 10–19.5 kN·m)                                      |
| [`UD-C-04`](../issues/UD-C-04-replace-the-tautological-counterfactual-residual-with-a-real.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Replace the Tautological Counterfactual `residual` With a Real Oracle Check                                  |
| [`UD-C-05`](../issues/UD-C-05-fix-myosuite-moment-arms-and-the-sign-of-muscle-joint-torque.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Fix MyoSuite Moment Arms and the Sign of Muscle Joint Torques                                                |
| [`UD-C-06`](../issues/UD-C-06-make-myosuite-ztcf-drift-remove-muscle-forces-not-only-ctrl.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Make MyoSuite ZTCF/Drift Remove Muscle Forces, Not Only `ctrl`                                               |
| [`UD-C-07`](../issues/UD-C-07-stop-presenting-placeholder-stick-figures-as-validated-myosu.md) | High     | docs-vs-code        | Confirmed-Reproduced | S    | Stop Presenting Placeholder Stick Figures as Validated MyoSuite Musculoskeletal Models                       |
| [`UD-C-08`](../issues/UD-C-08-retire-or-repair-biomechanicalanalyzer-compute-counterfactua.md) | High     | scientific-accuracy | Confirmed-Reproduced | M    | Retire or Repair `BiomechanicalAnalyzer.compute_counterfactuals`                                             |
| [`UD-C-09`](../issues/UD-C-09-fix-induced-acceleration-totals-per-actuator-contributions-a.md) | High     | scientific-accuracy | Confirmed-Reproduced | M    | Fix Induced-Acceleration Totals, Per-Actuator Contributions and Their GUI Labels                             |
| [`UD-C-10`](../issues/UD-C-10-repair-compute-induced-accelerations-non-existent-qfrc-actua.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Repair `compute_induced_accelerations` (Non-Existent `qfrc_actuation`, Stale Gravity Kinematics)             |
| [`UD-C-11`](../issues/UD-C-11-make-the-zvcf-control-component-consistent-across-counterfac.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make the ZVCF Control Component Consistent Across `counterfactuals.py` and `drift_control.py`                |
| [`UD-C-12`](../issues/UD-C-12-compute-coriolis-matrix-returns-2-c-not-a-matrix-satisfying.md)  | Medium   | numerical-method    | Confirmed-Reproduced | S    | `compute_coriolis_matrix` Returns `2·C`, Not a Matrix Satisfying `C q̇ = c`                                   |
| [`UD-C-13`](../issues/UD-C-13-club-head-centrifugal-force-depends-on-the-world-origin.md)      | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Club-Head "Centrifugal Force" Depends on the World Origin                                                    |
| [`UD-C-14`](../issues/UD-C-14-fix-interface-power-frame-fields-zero-coordinate-actuator-po.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Fix Interface-Power Frame Fields (Zero Coordinate/Actuator Power, `nq ≠ nv` Crash, Multi-Joint Double Count) |
| [`UD-C-15`](../issues/UD-C-15-use-a-dynamically-consistent-null-space-projector-in-compute.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Use a Dynamically Consistent Null-Space Projector in `compute_torques_with_posture`                          |
| [`UD-C-16`](../issues/UD-C-16-stop-analysis-methods-from-mutating-the-live-simulation-stat.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Stop Analysis Methods From Mutating the Live Simulation State                                                |
| [`UD-C-17`](../issues/UD-C-17-compute-mass-matrix-get-full-state-return-a-stale-mass-matri.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | `compute_mass_matrix` / `get_full_state` Return a Stale Mass Matrix                                          |
| [`UD-C-18`](../issues/UD-C-18-chaotic-pendulum-xml-and-double-pendulum-xml-in-pendulum-mod.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | `CHAOTIC_PENDULUM_XML` and `DOUBLE_PENDULUM_XML` in `pendulum_models_xml.py` Do Not Compile                  |
| [`UD-C-19`](../issues/UD-C-19-golf-humanoid-models-start-in-a-constraint-violating-self-pe.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Golf Humanoid Models Start in a Constraint-Violating, Self-Penetrating Default Pose                          |
| [`UD-C-20`](../issues/UD-C-20-net-power-balance-in-inter-segment-transfer-is-not-a-balance.md) | Medium   | scientific-accuracy | Confirmed-By-Reading | M    | `net_power_balance` in Inter-Segment Transfer Is Not a Balance; First Sample Uses a Hard-Coded `dt`          |
| [`UD-C-21`](../issues/UD-C-21-inverse-dynamics-decomposition-partial-id-and-validation-emi.md) | Medium   | validation-gap      | Confirmed-Reproduced | M    | Inverse-Dynamics Decomposition, Partial ID and Validation Emit Placeholders Instead of Computed Values       |
| [`UD-C-22`](../issues/UD-C-22-remove-silent-fallbacks-in-the-myosuite-dynamics-and-muscle.md)  | Medium   | implementation-bug  | Confirmed-By-Reading | S    | Remove Silent Fallbacks in the MyoSuite Dynamics and Muscle Interfaces                                       |
| [`UD-C-23`](../issues/UD-C-23-flexible-shaft-interface-accepts-configuration-but-never-sim.md) | Medium   | docs-vs-code        | Confirmed-Reproduced | S    | Flexible-Shaft Interface Accepts Configuration but Never Simulates It                                        |
| [`UD-C-24`](../issues/UD-C-24-small-certain-inaccuracies-batch.md)                             | Low      | implementation-bug  | Confirmed-Reproduced | S    | Small Certain Inaccuracies (Batch)                                                                           |

## Open Questions

1. **Passive muscle force in ZTCF (UD-C-06).** Should the passive fibre force of a MuJoCo/MyoSuite muscle
   (the `bias` term at zero activation) be part of the drift (plant) or of the control component? SPEC §4
   says "declared applied torque"; for muscles the declaration is missing. Needs an owner decision.
2. **Do all entry points apply an address pose before simulating (UD-C-19)?** The repository has
   address-pose machinery and tests (`tests/unit/engines/mujoco/test_address_pose.py`,
   `test_address_posture_settings.py`) that this audit did not read. If every GUI/API/CLI path applies a
   consistent address pose first, UD-C-19's impact is limited to direct `MjModel.from_xml_string` users
   (tests, examples); the model-level defect remains.
3. **JAXSim drift definition (not run — `jaxsim` not installed).** `JaxSimBackend.compute_drift_acceleration`
   (`jaxsim/jaxsim_backend.py:390-395`) returns `M⁻¹(−h)` from free-floating bias forces, while `step()`
   integrates the full JAXSim system including terrain contact (capabilities list `contact_step` as
   PARTIAL). For a floating-base model in ground contact, is the drift intended to exclude contact
   forces? If not, drift + control ≠ stepped acceleration. Needs a run with JAXSim installed.
4. **Actuator convention (UD-C-03).** Gear-1 with `ctrlrange` in N·m, or normalised `ctrl ∈ [−1, 1]` with
   gear in N·m? Existing controllers/tests encode whichever was assumed.
5. **Keep or delete `InverseDynamicsSolver`?** `MuJoCoPhysicsEngine.compute_inverse_dynamics` and
   `RecursiveNewtonEuler.compute` already do the core computation correctly; the prior review proposed
   deleting `PinocchioWrapper` (F-UD-034) on similar grounds. Consolidation would remove UD-C-01, -10,
   -15, -16, -21 as a class.
6. **MuJoCo version.** Reproductions ran on mujoco 4.2.0; the repository pins `<4.0.0`. The audit found no
   version-specific behaviour in the reproduced defects, but none was re-run on 3.x.
7. **Not cross-checked numerically:** the custom Featherstone `rnea/aba/crba` in
   `MHG/rigid_body_dynamics/`, `screw_theory/`, `motion_matching/`, the MuJoCo and MyoSuite perturbation
   analyzers, all native replay modules, and the docker `iaa_helper.py`. These remain unaudited.
8. **F-UD-003 remains open** (`pinocchio_interface.py:147`, `:297`): raw MuJoCo `qvel` is passed to
   Pinocchio for free-joint models. Whether to fix (`world-linear → body-linear` conversion) or delete the
   wrapper is still undecided from the prior review.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-C](../evidence/UD-C/).
