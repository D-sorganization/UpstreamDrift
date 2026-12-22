# UD-D: Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency

Findings in this domain: 16 (1 High, 8 Medium, 7 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The two generic adapters (`PinocchioPhysicsEngine`, `DrakePhysicsEngine`) agree with each other and with raw
`pinocchio.rnea` to 1e-15 on an **undamped, fully actuated** revolute chain: mass matrix, bias, gravity, inverse
dynamics, and frame Jacobians (block order, reference frame, reference point) all match, and the Pinocchio Jacobian
matches a finite difference of frame position to 2e-11. The kernel API usage is correct in that regime.

The defects are in everything the committed parity fixture does not exercise:

- **Passive forces.** Drake's drift / ZTCF path omits joint damping (and spring force elements), so it does not
  return the plant's own zero-actuation acceleration, violates SPEC §4 / ADR-0062, and disagrees with the Pinocchio
  adapter by up to 16 rad/s² on a 2-DOF damped pendulum. The shipped `golfer.urdf` has 43 damped joints. The shared
  superposition conformance helper encodes the same undamped identity, so it **passes the wrong adapter and fails
  the right one**.
- **Stepping and control.** Drake `step(dt)` is only correct when `dt` is a whole multiple of the plant's 1 ms
  discrete period; Drake `set_control` is actuator-space with actuator ordering (a permutation of joint order even on
  a 2-joint URDF) while Pinocchio's is joint-space; the shipped golfer URDF has no actuators at all in Drake.
- **Integrator.** Pinocchio "rk4" is second order on free-flyer / spherical joints (measured 2.00).
- **Labels.** The Drake and Pinocchio GUI analyzers call the static gravity holding torque "ZVCF" and serve it under
  the `zvcf_accel` key; their ZTCF and "total" exclude damping.
- **Validation.** The CC-7 conformance harness has only ever been run against a mock that echoes the reference; no
  required PR check executes real Drake/Pinocchio adapter code; `parity_scorecard_gate.py` rejects the very files it
  names as protected.

16 findings: 0 Critical, 1 High, 8 Medium, 7 Low. 11 are Confirmed-Reproduced, 5 Confirmed-By-Reading.

Environment used for reproduction (private venv inside the work directory, shared venv untouched): Python 3.13,
`drake 1.60.0`, `pin` (pinocchio) 4.1.0, `mujoco 4.2.0`, numpy 2.5.5. `PYTHONPATH=<checkouts>/UpstreamDrift:<checkouts>/Tools/src`
(the `vendor/ud-tools` submodule is empty in this checkout, so the sibling Tools checkout stands in for the pin).
CI pins `mujoco>=3.6.0,<4.0.0`; MuJoCo was used here only to print its default gravity.

## Coverage Ledger

**Read in full**

- `src/engines/protocols.py`, `src/engines/tiers.py`
- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (845 lines)
- `src/engines/physics_engines/pinocchio/python/pinocchio_closed_loop_zvcf.py`
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/induced_acceleration.py`, `.../manipulability.py`
- `src/engines/physics_engines/drake/python/drake_physics_engine.py` (782 lines), `.../drake_forces.py`
- `src/shared/python/engine_core/_dynamics_interface.py`, `zvcf_adapter.py`, `canonical_state_io.py`,
  `counterfactual_conformance.py`, `cross_engine_validator.py` (944 lines)
- `src/shared/python/physics/cross_engine_parity_contract.py`, `parity_scorecard_gate.py`
- `tests/integration/cross_engine/test_conformance_harness.py`, `tests/engines/drake/test_drake_real_api_parity.py`,
  `tests/analytical/test_engine_zvcf_jacobian_parity.py`

**Swept (targeted reads / grep)**

- `src/engines/physics_engines/drake/python/src/drake_analysis.py` (1–366), `drake_gui_analysis.py`, `drake_gui_sim.py`
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui_simulation.py`, `pinocchio_recorder.py`;
  `pinocchio/python/simulate_with_coefficients.py`; `pinocchio/python/grip_bushing.py` (grep only)
- `src/shared/python/engine_core/_simulation_interface.py`, `velocity_conventions.py`
- MuJoCo adapter `mujoco_humanoid_golf/physics_engine.py` (ID, drift, `set_control`, Jacobian, contact) for
  cross-adapter semantics; `mujoco_humanoid_golf/pinocchio_interface.py` (prior finding F-UD-003 only)
- `src/sim_run/engine_run.py`, `src/sim_run/worker.py`, `src/api/services/simulation_service.py`,
  `src/api/routes/simulation_ws.py`, `src/api/services/simulation_data_utils.py`
- `src/shared/python/dashboard/_recorder_recording.py`, `widgets.py`
- `src/shared/python/physics/ground_reaction_forces.py` (488–575), `src/shared/python/simulation_backends/ztcf_zvcf.py` (326–345)
- `src/shared/python/opensim_parity/*` (module headers, function inventory), `src/shared/python/validation_pkg/*`
  (function inventory; `validate_inertia_matrix` read)
- `src/engines/common/*` (function inventory)
- `src/engines/CROSS_ENGINE_PARITY_SPEC.md` §2.9, `SPEC.md` §4, `docs/adr/0062-canonical-zvcf-v2-affine-decomposition.md`,
  `docs/validation/cross_engine_v1.md`, `docs/engines/parity_scorecard.md`
- `.github/workflows/cross-engine-equivalence.yml`, `heavy-tests-opt-in.yml`, `ci-standard.yml` (marker selection)
- `tests/cross_engine/test_four_engine_parity.py`, `test_pinocchio_mujoco_rnea_jacobian_parity.py`,
  `tests/integration/cross_engine/test_drake_pinocchio_snapshot.py` (headers, markers, tolerances)
- Prior reviews: `docs/development/adversarial-review/2026-10-16/README.md`, `findings/F-UD-003/008/013/034`

**Not examined**

- Pinocchio: `closed_loop_derivatives.py`, `contact_derivatives.py`, `pinocchio_force_torque.py`, `force_adapter.py`,
  `pinocchio_screw_kinematics.py`, `native_torque_replay.py`, `shaft_springs.py`, `dtack/**`, `motion_matching/**`,
  GUI modules other than those listed
- Drake: `drake_force_torque.py`, `force_adapter.py`, `closed_loop_autodiff.py`, `native_torque_replay.py`,
  `grip_bushing.py`, `grip_contact_sim.py`, `full_body_model.py`, `src/manipulability.py`, `motion_matching/**`,
  GUI modules other than those listed
- `src/engines/pinocchio/**` (not opened; existence not checked)
- `src/engines/preflight.py`, `loaders.py`, `model_inventory.py`, `feedback_*.py`, `myosuite_project_*.py`,
  `native_*`, `project_task_replay_artifacts.py`
- `src/engines/common/physics.py` (ball aerodynamics), `state.py`, `export.py`, `simulation_control.py`,
  `jacobian_diagnostics.py` bodies
- `src/shared/python/opensim_parity/*` gate bodies; `validation_pkg` other than `validation.py`
- `src/shared/python/engine_core/mock_engine.py`, `engine_manager.py`, `engine_availability.py` bodies (only a grep
  for `MockPhysicsEngine` consumers: one, explicitly labelled "software-contract fixture, not native evidence")
- `src/engines/physics_engines/tests/test_engine_checkpointable.py`
- Floating-base Jacobian column semantics across adapters (not run); contact-force magnitudes with real contact

**Executed checks** (scripts in `<audit-workdir>/UD-D/`; run with
`cd $W && source env.sh && timeout 120 $PY <script>`)

| Script                        | What it checks                                                                   | Result                                                                                             |
| ----------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `t01_damping_split.py`        | Drift / ZTCF / control split on a damped 2-DOF pendulum, both adapters, vs plant | Drake drift wrong (UD-D-01); Pinocchio ID not inverse of its FD (UD-D-03); Pinocchio split correct |
| `t02_drake_step_control.py`   | Drake `step(dt)` vs plant period; `set_control` space and ordering               | UD-D-02, UD-D-05                                                                                   |
| `t03_superposition_helper.py` | `assert_drift_control_superposition` on damped model                             | Passes Drake (wrong), fails Pinocchio (right) (UD-D-04)                                            |
| `t04_pin_stale.py`            | Pinocchio `compute_jacobian` after counterfactual queries at another state       | No staleness (hypothesis refuted)                                                                  |
| `t05_rk4_order.py`            | Convergence order of Pinocchio "rk4"                                             | 3.9–4.0 on revolute chain; 2.00 on free-flyer (UD-D-06)                                            |
| `t06_jac_id_parity.py`        | ID / M / bias / gravity / Jacobian across adapters and vs `pin.rnea`, FD         | Agree to ≤3.6e-15; Jacobian vs FD 2.2e-11                                                          |
| `t07_grf_fallback.py`         | Arithmetic of the GRF "gravity approximation" fallback                           | 0–23.9 "N" vs true 29.42 N (UD-D-15)                                                               |
| `t08_fix_validation.py`       | Proposed Drake drift fix vs `EvalTimeDerivatives`                                | Matches to 1.4e-14                                                                                 |
| `t09_scorecard_gate.py`       | `parity_scorecard_gate` on the committed files it protects                       | Rejects all three (UD-D-11)                                                                        |
| `t10_gui_analyzer_and_cop.py` | Pinocchio GUI analyzer vs adapter on damped model                                | ZTCF/total exclude damping; "zvcf" is g(q) (UD-D-07)                                               |
| `t11_fix_validation2.py`      | Proposed RKMK4 fix; Drake generalized-force input port                           | Order 4.00; port reproduces drift + M⁻¹τ                                                           |
| inline snippets               | adapter gravity vectors; tier-pair guard                                         | 9.81 vs canonical 9.80665 (UD-D-13); Tier-2 pairs accepted (UD-D-14)                               |

Fixture used by most scripts (`dp_damped.urdf`; `dp_undamped.urdf` is the same without the two `<dynamics>` lines;
`dp_noact.urdf` additionally drops the two `<transmission>` blocks):

```xml
<robot name="dp_damped">
  <link name="world"/>
  <link name="link1"><inertial><origin xyz="0 0 -0.5"/><mass value="2.0"/>
      <inertia ixx="0.2" iyy="0.2" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="link2"><inertial><origin xyz="0 0 -0.4"/><mass value="1.0"/>
      <inertia ixx="0.1" iyy="0.1" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="j1" type="revolute"><parent link="world"/><child link="link1"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-10" upper="10" effort="1000" velocity="1000"/><dynamics damping="0.8"/></joint>
  <joint name="j2" type="revolute"><parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 -1.0"/><axis xyz="0 1 0"/>
    <limit lower="-10" upper="10" effort="1000" velocity="1000"/><dynamics damping="0.5"/></joint>
  <transmission name="t1"><type>transmission_interface/SimpleTransmission</type>
    <joint name="j1"><hardwareInterface>EffortJointInterface</hardwareInterface></joint>
    <actuator name="a1"><mechanicalReduction>1</mechanicalReduction></actuator></transmission>
  <transmission name="t2"><type>transmission_interface/SimpleTransmission</type>
    <joint name="j2"><hardwareInterface>EffortJointInterface</hardwareInterface></joint>
    <actuator name="a2"><mechanicalReduction>1</mechanicalReduction></actuator></transmission>
</robot>
```

Test state throughout: `q = [0.7, -0.4]`, `v = [2.0, -3.0]`, `tau = [1.5, -0.7]`.

## Verified Correct

- **Pinocchio adapter drift / ZTCF / control split with damping.** `compute_drift_acceleration()` and
  `compute_ztcf(q, v)` both return `[-14.653202, 39.122608]`, identical to the Drake plant's own
  `EvalTimeDerivatives` with zero actuation; `drift + compute_control_acceleration(tau)` equals the damped plant
  acceleration `[-11.943454, 29.880791]` (t01). This matches SPEC §4 and ADR-0062 D1–D2.
- **Undamped parity between adapters** (t06): `compute_inverse_dynamics` Pinocchio adapter vs raw `pin.rnea` 0.0;
  Drake adapter vs `pin.rnea` 3.6e-15; mass matrix 0.0; bias 1.1e-16; gravity 0.0.
- **Jacobian conventions** (t06): `linear`, `angular` and `spatial` ([angular; linear], frame origin, world-aligned)
  agree exactly between the Pinocchio (`getFrameJacobian(..., LOCAL_WORLD_ALIGNED)`, rows reordered) and Drake
  (`CalcJacobianSpatialVelocity`) adapters; Pinocchio linear block matches central finite difference to 2.2e-11.
  Fixed-base only.
- **No stale Pinocchio kinematics after counterfactual queries** (t04, pinocchio 4.1.0): `compute_jacobian` returns
  the Jacobian of the engine state after `compute_ztcf(q', v')`, `compute_zvcf_v2`, `compute_gravity_only_acceleration`,
  `compute_control_acceleration_at_state`, `compute_zvbl` at a different state (max deviation 0.0).
- **Drake `compute_zvcf_v2` = M⁻¹Bτ** reproduces the plant: `drift_true + zvcf_v2 = plant v̇` (t02 case D), and it
  fails closed (`UNSUPPORTED`) on the default discrete plant.
- **Drake gravity sign.** `compute_gravity_forces` negates `CalcGravityGeneralizedForces`, matching the
  `M a + C v + g = τ` convention used by Pinocchio (gravity parity 0.0).
- **Pinocchio "rk4" is fourth order on vector-space (revolute) models**: observed 3.90 / 3.95 / 3.98 (t05).
- **`CrossEngineValidator.compare_states` fails on NaN deviations** (by reading) and treats a capability skip as
  `skipped=True` rather than a silent pass.
- **Canonical-v2 state I/O is fail-closed for Drake** (`NotImplementedError`) rather than guessing a quaternion order.
- **Honest labelling that should stay as is:** `docs/engines/parity_scorecard.md` reports 0 verified cells ("A claim is
  not parity evidence"); `tests/cross_engine/test_four_engine_parity.py` skips Simscape comparisons because the
  committed "Simscape" baseline was produced by MuJoCo (#12013), with no tolerance change;
  `tests/cross_engine/test_pinocchio_mujoco_rnea_jacobian_parity.py` includes discrimination tests (1 % mass, 1 cm
  tip shift) at `rtol=1e-10`; `tests/integration/cross_engine/test_drake_pinocchio_snapshot.py` compares at
  `RTOL = 1e-10`; the nightly cross-engine workflow has zero-executed guards (`require_junit_test_passed.py`).

## Prior-Review Status

| Prior item                                               | Subject                                                                                              | Status at this checkout                      | Basis                                                                                                 |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| F-UD-003 (High)                                          | MuJoCo→Pinocchio wrapper converts `q` but feeds raw MuJoCo `qvel`                                    | **Still open** (file is in the MuJoCo slice) | `mujoco_humanoid_golf/pinocchio_interface.py:147` still `v = self.data.qvel.copy()`; by reading       |
| F-UD-008 (Medium)                                        | ZVCF/ZTCF redundant-coordinate guard rejects valid floating-base states                              | **Still open**                               | `simulation_backends/ztcf_zvcf.py:335-337` still `not np.isclose(q[-1], 0.0)`; by reading             |
| F-UD-013 (Medium)                                        | Dead `tests/cross_engine/test_cross_engine_equivalence.py`                                           | **Fixed**                                    | File no longer exists; helper tests live in `test_cross_engine_equivalence_helpers.py`                |
| F-UD-034 (Low)                                           | `PinocchioWrapper` energy test asserts `KE >= 0` at zero velocity                                    | Not re-checked                               | —                                                                                                     |
| README "Cross-engine equivalence 5 mm gate — Skip-prone" | Skips could green the gate                                                                           | **Partly addressed**                         | Workflow now requires named JUnit cases to pass; heavy lanes still nightly / `ci:full` only (UD-D-09) |
| ADR-0062 adapter table, `drake` row                      | "presence [of force elements] in `_passive_acceleration` is unverified. A P2 oracle must settle it." | **Settled as a defect** by UD-D-01           | t01, t08                                                                                              |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                                           |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | --------------------------------------------------------------------------------------------------------------- |
| [`UD-D-01`](../issues/UD-D-01-drake-drift-and-ztcf-omit-joint-damping-and-spring-force-ele.md) | High     | scientific-accuracy | Confirmed-Reproduced | S    | Drake Drift and ZTCF Omit Joint Damping and Spring Force Elements                                               |
| [`UD-D-02`](../issues/UD-D-02-drake-step-dt-is-only-correct-when-dt-is-a-whole-multiple-of.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Drake `step(dt)` Is Only Correct When `dt` Is a Whole Multiple of the Plant Period                              |
| [`UD-D-03`](../issues/UD-D-03-inverse-dynamics-and-bias-mean-three-different-things-across.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Inverse Dynamics and Bias Mean Three Different Things Across Adapters When the Model Has Damping                |
| [`UD-D-04`](../issues/UD-D-04-shared-superposition-conformance-helper-passes-the-wrong-ada.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Shared Superposition Conformance Helper Passes the Wrong Adapter and Fails the Right One                        |
| [`UD-D-05`](../issues/UD-D-05-drake-set-control-is-actuator-space-and-actuator-ordered-the.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Drake `set_control` Is Actuator-Space and Actuator-Ordered; the Shipped Golfer URDF Has No Actuators            |
| [`UD-D-06`](../issues/UD-D-06-pinocchio-rk4-integrator-is-second-order-on-free-flyer-and-s.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Pinocchio "Rk4" Integrator Is Second Order on Free-Flyer and Spherical Joints                                   |
| [`UD-D-07`](../issues/UD-D-07-drake-and-pinocchio-gui-analyzers-label-gravity-holding-torq.md) | Medium   | docs-vs-code        | Confirmed-Reproduced | M    | Drake and Pinocchio GUI Analyzers Label Gravity Holding Torque as "ZVCF" and Exclude Damping From ZTCF          |
| [`UD-D-08`](../issues/UD-D-08-cc-7-conformance-harness-has-only-ever-run-against-a-mock-th.md) | Medium   | docs-vs-code        | Confirmed-By-Reading | L    | CC-7 Conformance Harness Has Only Ever Run Against a Mock That Echoes the Reference                             |
| [`UD-D-09`](../issues/UD-D-09-no-required-pull-request-check-executes-real-drake-or-pinocc.md) | Medium   | validation-gap      | Confirmed-By-Reading | M    | No Required Pull-Request Check Executes Real Drake or Pinocchio Adapter Code                                    |
| [`UD-D-10`](../issues/UD-D-10-conformance-fk-check-uses-a-5-mm-tolerance-on-an-untyped-fla.md) | Low      | validation-gap      | Confirmed-By-Reading | S    | Conformance FK Check Uses a 5 mm Tolerance on an Untyped Flattened Pose Vector; Torque RMS Check Is Asymmetric  |
| [`UD-D-11`](../issues/UD-D-11-parity-scorecard-gate-py-rejects-the-committed-files-it-decl.md) | Low      | validation-gap      | Confirmed-Reproduced | S    | `parity_scorecard_gate.py` Rejects the Committed Files It Declares Protected                                    |
| [`UD-D-12`](../issues/UD-D-12-evaluate-cross-engine-parity-passes-the-cop-metric-with-zero.md) | Low      | validation-gap      | Confirmed-By-Reading | S    | `evaluate_cross_engine_parity` Passes the COP Metric With Zero Loaded Samples and Hides What Was Checked        |
| [`UD-D-13`](../issues/UD-D-13-generic-adapters-use-native-gravity-9-81-m-s-while-the-canon.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Generic Adapters Use Native Gravity 9.81 m/S² While the Canonical Constant Is 9.80665 m/S²                      |
| [`UD-D-14`](../issues/UD-D-14-assert-valid-parity-pair-accepts-every-cross-tier-pair-excep.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | `assert_valid_parity_pair` Accepts Every Cross-Tier Pair Except Tier 1 vs Tier 3, Contrary to Its Postcondition |
| [`UD-D-15`](../issues/UD-D-15-zero-contact-force-fallback-feeds-a-dimensionally-wrong-grav.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Zero Contact-Force Fallback Feeds a Dimensionally Wrong "Gravity Approximation" of Ground Reaction              |
| [`UD-D-16`](../issues/UD-D-16-validate-inertia-matrix-accepts-physically-impossible-inerti.md) | Low      | validation-gap      | Confirmed-By-Reading | S    | `validate_inertia_matrix` Accepts Physically Impossible Inertia Tensors                                         |

## Open Questions

1. **Does a production pipeline feed these adapters' `compute_inverse_dynamics` into a forward simulation or replay**
   (kinetic match, torque replay)? Not traced. If yes, UD-D-03 is High for damped models.
2. **Which control space is the protocol's `set_control` meant to be?** The docstring says `(n_u,)`, Pinocchio
   implements `(n_v,)`. UD-D-05 proposes both an actuator and a generalized entry point; the owner should confirm.
3. **Why is Drake's actuation matrix a permutation for transmissions listed in joint order** on the 2-joint fixture
   (`B = [[0,1],[1,0]]`)? Reproduced, cause not investigated (velocity ordering vs actuator ordering in Drake 1.60).
4. **Must the Drake adapter default to a discrete plant?** A continuous plant removes UD-D-02 but changes contact and
   joint-limit handling (Drake warns that continuous plants ignore joint limits). Design decision.
5. **Canonical gravity: 9.80665 or 9.81?** UD-D-13 assumes the repository constant is authoritative.
6. **Intended tier matrix for parity pairs** (UD-D-14): is Tier 1 vs Tier 2 always allowed, and is Tier 2 vs Tier 3
   ever valid?
7. **Is tolerance widening in `parity_tolerances.yaml` blocked by anything today?** A grep of `.github/CODEOWNERS` and
   `CODEOWNERS` for the two protected paths printed nothing; I did not establish whether those files exist or
   whether another check covers it.
8. **Floating-base Jacobian column semantics** (Pinocchio LOCAL base twist vs Drake world-frame `[ω; v]` vs MuJoCo
   mixed) were not run; all Jacobian parity evidence here is fixed-base.
9. **Real-contact behaviour** of Drake `compute_contact_forces` (returns zeros on any `AttributeError` /
   `RuntimeError` / `TypeError`, `drake_physics_engine.py:545-549`, while advertising `contact_forces=FULL`) was read
   but not exercised with a contact model; not raised as a finding for lack of a reproduction.
10. **F-UD-034** was not re-checked. **F-UD-003** and **F-UD-008** are still open by reading but live outside this
    slice's files.
11. **Bytecode caches.** `__pycache__/*.cpython-313.pyc` files (git-ignored) exist under `<checkouts>/UpstreamDrift`
    with timestamps spanning this audit session. My first import ran before I set `PYTHONDONTWRITEBYTECODE=1`, so a
    few may be mine; others postdate that and come from other runs. I did not delete anything. No tracked file was
    edited, created, moved or deleted by this audit.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-D](../evidence/UD-D/).
