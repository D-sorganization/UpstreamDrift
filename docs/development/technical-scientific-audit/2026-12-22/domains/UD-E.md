# UD-E: OpenSim Engine Layer and Muscle Models

Findings in this domain: 17 (1 High, 10 Medium, 6 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The slice holds the OpenSim 4.6 engine adapter (`opensim_physics_engine.py`, `muscle_analysis.py`), several
offline pipelines built on it (lift IK/ID, spine and leg static optimisation, native muscle replay,
MyoFullBody redundancy), and a stand-alone Hill-type muscle kernel that exists twice: Python
(`src/shared/python/biomechanics/`) and its Rust port (`rust_core/upstream-muscle`). The newer, issue-driven
modules (`tour_matching/muscle_replay.py`, `static_opt_core.py`, `spine/static_optimization.py`,
`msk_lift_ik_id.py`, `osim46_units.py`) are careful, fail-closed and matched what I could check against
OpenSim 4.6. The older generic engine surface is not: on a real OpenSim model `step()` ignores the controls
set through `set_control`, the "drift" acceleration contains the applied controls and active muscle forces,
and the induced-acceleration decomposition double-counts muscle forces (its only test mocks every input).
The stand-alone Hill kernel is internally consistent between Python and Rust for the curves, but both
copies share three physics defects (passive curve 3–7x too soft, velocity normalised two different ways,
tendon stiffness constant 2 % off its cited source) and the parity tests pin those values. The design-manual
chapters I compared (13, 14, 61) are honestly labelled provisional and do not overclaim.

All reproductions were run against the real OpenSim 4.6 wheel (`4.6-2026-06-22-85aaf64`) installed privately
in my work directory; the shared venv was not modified and nothing under `<checkouts>/` was written.

## Coverage Ledger

- Read in full:
  - `rust_core/upstream-muscle/src/{hill.rs (246), activation.rs (163), muscle_equilibrium.rs (179), model.rs (322), lib.rs (142), batch.rs (297), multi.rs (96), multi_muscle.rs (220)}`, `tests/parity_hill.rs`, `tests/issue_15045_contract.rs`, `scripts/generate_parity_fixture.py`
  - `src/shared/python/biomechanics/{hill_muscle.py (295), activation_dynamics.py (220), muscle_equilibrium.py (386), multi_muscle.py (390), rust_muscle.py (364), mtu_joint_actuator.py (245)}` (the Python source the Rust crate ports)
  - `src/engines/physics_engines/opensim/python/{opensim_physics_engine.py (1104), muscle_analysis.py (961), static_opt_core.py (474), musculoskeletal_static_opt.py (130), muscle_mechanics.py, osim46_units.py (57)}`
  - `src/engines/physics_engines/opensim/python/spine/{static_optimization.py (666), muscle_model.py, read_kinematics.py, _osim_helpers.py, coordinate_locks.py}`
  - `src/engines/physics_engines/opensim/python/tour_matching/muscle_replay.py (447)`, `perturbation/analyzer.py (516)`
  - `src/shared/python/myofullbody/{ik.py (164), couplings.py (151), redundancy.py (326)}`
  - `manuals/upstreamdrift/chapters/{14-muscle-qualification-evidence.qmd, 61-opensim-native-muscle-capability.qmd}`
- Swept (search/structural read):
  - `msk_lift_ik_id.py` (lines 1–420 read, 786–972 read, rest by grep), `musculoskeletal_swing.py` (170–300), `musculoskeletal_pipeline.py` (50–200, 300–312), `spine/golf_input.py` (170–300), `spine/inverse_dynamics.py` (500–560), `tour_matching/document_ik.py` (120–200), `tour_matching/native_scalar_replay.py` (grep), `grip_bushing_sim.py` (93–120)
  - `manuals/upstreamdrift/chapters/13-native-muscle-replay.qmd` (claims grep)
  - Whole `src/engines/physics_engines/opensim` tree for `fallback|synthetic|placeholder|mock|dummy|fake|stub`, `inDegrees`, `endheader`, degree/radian conversions
  - Tests: `tests/unit/engines/test_engine_adapter_correctness_15009.py`, `tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py`, `tests/opensim/test_muscle_cmc.py` (relevant parts), `.github/workflows/ci-requires-opensim.yml` (test selection lines)
- Not examined (time): `motion_matching/**` (simulate, prescribed*controller, parity drivers, fit_swing), most of `tour_matching/**` (native Moco, wrapped path, path-work audit, scaling, registration, marker calibration), `spine/{inverse_dynamics.py (bulk), joint_reactions.py, passive_elements.py, fixture*_.py, drive.py}`, `musculoskeletal*grf.py`(NNLS ground-reaction estimator),`musculoskeletal_graft.py`, `msk_lift*_`other than the IK/ID core,`opensim_golf/\*\*`, `opensim_gui.py`, `myofullbody/{mapping.py, share_ik.py, swing_pipeline.py, anatomy.py, attribution.py, neck.py, assets.py, render.py}`, Rust `python_api.rs`, `tests/parity_full.rs`, manual chapters 28, 39, 50, 63.
- Executed checks (all in `<audit-workdir>/UD-E/scripts/`, run as `source scripts/env.sh && timeout 120 $PY scripts/<name>.py $W`):
  - `repro_step.py` — `OpenSimPhysicsEngine.set_control` then `step` on a torque-actuated pendulum
  - `repro_drift.py` — drift / ZTCF / control acceleration vs `realizeAcceleration`
  - `repro_iaa.py` — IAA closure, muscle joint torque, gravity term on a pennated Millard muscle pendulum
  - `repro_curves.py` — repo Hill curves vs OpenSim `Thelen2003Muscle`, `FiberForceLengthCurve`, `DeGrooteFregly2016Muscle`
  - `repro_equilibrium.py` — equilibrium solver velocity normalisation, fibre-velocity semantics, zero-activation case
  - `rust_probe/` — verbatim copies of `hill.rs`, `activation.rs`, `model.rs`, `muscle_equilibrium.rs` built offline with `cargo run --release` and printed against the Python values
  - `repro_units_filter.py` — `inDegrees` handling of `read_states_table`/`write_sto`, OpenSim header-less default, effective cut-off of zero-phase Butterworth filters
  - `repro_redundancy.py`, `repro_redundancy2.py` — 300 random problems each, `redundancy.solve_frame` vs SciPy BVLS
  - `repro_perturb.py`, `repro_perturb2.py` — `OpenSimPerturbationAnalyzer` on OpenSim 4.6
  - `repro_minact.py` — Millard minimum-activation clamp, moment-arm sign
  - `verify_fix_ideas.py` — confirms the mechanisms proposed in the fix specifications of UD-E-01 and UD-E-02 work on OpenSim 4.6

## Verified Correct

- **Rust ↔ Python curve parity.** The stand-alone Rust probe reproduces the Python values to all printed digits: `f_l(1.4) = 0.700784`, `f_v(-0.5) = 0.166667`, `f_v(+1) = 1.363636`, `f_t(1.04) = 1.014250`, `f_p(1.5) = 0.119203`, equilibrium fibre length for `l_MT = 0.385, a = 0.7` = 0.126797 in both.
- **Active force-length.** Gaussian with `gamma = 0.45` equals the Thelen (2003) curve exactly (`f_l(0.7) = f_l(1.3) = 0.8187`); OpenSim `Thelen2003Muscle` reports `KshapeActive = 0.45`.
- **Force-velocity.** Concentric Hill hyperbola with `A_f = 0.25` (OpenSim Thelen default `Af = 0.25`), zero at `v = -v_max`, eccentric asymptote 1.4 (`Flen = 1.4`); within 0.04 of OpenSim's Millard `ForceVelocityCurve` at the seven sampled velocities.
- **Activation dynamics.** First-order form with `tau_act (0.5 + 1.5a)` / `tau_deact / (0.5 + 1.5a)`, 10 ms / 40 ms; exponential sub-stepping is step-size robust (0.996932 after 100 x 1 ms vs 0.997173 after 10 x 10 ms).
- **`HillMuscleModel.compute_force`** normalises velocity by `v_max * l_opt` as documented (166.64 N for `a = 1, l = l_opt, v = -0.5 v_max l_opt`, i.e. `F_max * f_v(-0.5)`).
- **Moment-arm sign.** OpenSim `computeMomentArm` returned +0.05737788 where the numerical `dL/dq` is -0.05737788; the engine multiplies `r * F` with that sign, which is the correct generalised force (only a code comment states the sign wrongly, see UD-E-04).
- **`compute_ztcf` / `_zero_control_udot`.** Returned -8.283009 rad/s^2 for the torque-actuated pendulum with a 5 N m control applied; the closed form `-m g d sin(q) / (I + m d^2) = -1.449527 / 0.175` is -8.283009.
- **`InverseDynamicsSolver` handling in `msk_lift_ik_id.run_inverse_dynamics`.** Model forces are stripped first (`_bare_model`) and the external-load part is obtained by differencing, which is the correct use of a solver that otherwise includes model forces. Residual gates are 5 % of peak external force and 1 % of COM height x peak force, as in Hicks et al. (2015).
- **Header-less motion files.** `osim.Storage(header-less .mot).isInDegrees()` is `False` on 4.6, so the readers that use `table_in_degrees(table, default=False)` agree with OpenSim's own default.
- **Spine static optimisation** reads muscle capacity at activations 0.5 and 1.0 and extrapolates, which avoids the Millard minimum-activation clamp (0.01) that I confirmed with OpenSim.
- **`static_opt_core.py`.** Penalty BVLS and the lexicographic reserve formulation are consistent with their docstrings (read in full; no independent numerical run).
- **`tour_matching/muscle_replay.py`.** Rejects controllers, prescribed motion, constraints, non-muscle actuators, locked coordinates and ignored muscle dynamics; never equilibrates or clamps; integrates once with `Manager.IntegratorMethod_RungeKuttaMerson` and checks that the applied excitations equal the inputs to 1e-12. This matches chapters 13 and 61.
- **`myofullbody/couplings.py`.** `q_dep = q0_dep + poly(q_drv - q0_drv)` with dependent = `eq_obj1id`, driver = `eq_obj2id` is MuJoCo's joint-equality law; the chain-rule Jacobian is consistent with `expand`.
- **Fix mechanisms.** `PrescribedController` + `Constant.setValue` drives a `Manager` integration (v = 26.8 rad/s after 0.1 s at 50 N m); `Force.setAppliesForce(state, False)` yields the force-free bias 1.449527 N m = `m g d sin(q)` and the difference to the with-forces bias equals `r * F_tendon` (1.002737 N m).

## Prior-Review Status

| Prior ID | Title                                                                                                                                                                                                                                                                                 | Status now                                                                                                   | Evidence                                                                                                                                |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| —        | No finding in `docs/development/adversarial-review/2026-10-16/`, `docs/development/adversarial_review_remediation_9410.md` or `docs/assessments/adversarial_review_2026-04-22.md` concerns the OpenSim engine, the Hill kernel, `upstream-muscle`, `.mot/.sto` readers or MyoFullBody | not applicable                                                                                               | grep of the three sources for `opensim`, `muscle`, `hill`, `.mot`, `.sto`, `myofullbody`, `upstream-muscle`, `static opt`, `moment arm` |
| F-UD-012 | Rust/Python numeric parity (RK4, contact)                                                                                                                                                                                                                                             | outside this slice (concerns `tests/rust_bindings/test_rust_python_numeric_parity.py`, not the muscle crate) | not re-examined                                                                                                                         |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                                             |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ----------------------------------------------------------------------------------------------------------------- |
| [`UD-E-01`](../issues/UD-E-01-make-opensimphysicsengine-step-apply-the-controls-set-by-set.md) | High     | implementation-bug  | Confirmed-Reproduced | S    | Make `OpenSimPhysicsEngine.step` Apply the Controls Set by `set_control`                                          |
| [`UD-E-02`](../issues/UD-E-02-remove-the-double-counting-of-muscle-forces-in-compute-iaa-d.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Remove the Double Counting of Muscle Forces in `compute_iaa_decomposition`                                        |
| [`UD-E-03`](../issues/UD-E-03-make-compute-drift-acceleration-exclude-controls-and-agree-w.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Make `compute_drift_acceleration` Exclude Controls and Agree With `compute_ztcf`                                  |
| [`UD-E-04`](../issues/UD-E-04-compute-muscle-joint-torques-from-tendon-force-not-active-fi.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Compute Muscle Joint Torques From Tendon Force, Not Active Fibre Force                                            |
| [`UD-E-05`](../issues/UD-E-05-normalise-fibre-velocity-by-v-max-l-opt-in-the-equilibrium-r.md) | Medium   | units               | Confirmed-Reproduced | S    | Normalise Fibre Velocity by `v_max * l_opt` in the Equilibrium Residual (Python and Rust)                         |
| [`UD-E-06`](../issues/UD-E-06-give-the-passive-force-length-curve-a-passive-strain-paramet.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Give the Passive Force-Length Curve a Passive-Strain Parameter (Python and Rust)                                  |
| [`UD-E-07`](../issues/UD-E-07-replace-the-finite-difference-fibre-velocity-with-the-force.md)  | Medium   | numerical-method    | Confirmed-Reproduced | M    | Replace the Finite-Difference "Fibre Velocity" With the Force-Balance Velocity and Stop Returning Zero on Failure |
| [`UD-E-08`](../issues/UD-E-08-honour-the-indegrees-header-in-read-states-table-and-the-mus.md) | Medium   | units               | Confirmed-Reproduced | S    | Honour the `inDegrees` Header in `read_states_table` and the Muscle Pipeline                                      |
| [`UD-E-09`](../issues/UD-E-09-do-not-report-success-true-when-redundancy-solve-frame-stall.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Do Not Report `success=True` When `redundancy.solve_frame` Stalls                                                 |
| [`UD-E-10`](../issues/UD-E-10-repair-or-retire-the-opensim-perturbation-analyzer-and-remov.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Repair or Retire the OpenSim Perturbation Analyzer and Remove Its Non-Physical Fallbacks                          |
| [`UD-E-11`](../issues/UD-E-11-stop-run-cmc-smoke-from-returning-zero-excitations-and-activ.md) | Medium   | implementation-bug  | Confirmed-By-Reading | S    | Stop `run_cmc_smoke` From Returning Zero Excitations and Activations as CMC Results                               |
| [`UD-E-12`](../issues/UD-E-12-use-the-thelen-2003-tendon-stiffness-constant-1-712-eps0-and.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Use the Thelen (2003) Tendon Stiffness Constant `1.712 / eps0` and Unpin the Wrong Value From the Tests           |
| [`UD-E-13`](../issues/UD-E-13-correct-the-cut-off-of-the-zero-phase-butterworth-filters-or.md) | Low      | numerical-method    | Confirmed-Reproduced | S    | Correct the Cut-Off of the Zero-Phase Butterworth Filters or Report the Effective Value                           |
| [`UD-E-14`](../issues/UD-E-14-make-the-python-and-rust-equilibrium-solvers-agree-on-tolera.md) | Low      | numerical-method    | Confirmed-Reproduced | S    | Make the Python and Rust Equilibrium Solvers Agree on Tolerance, Failure and the Zero-Activation Case             |
| [`UD-E-15`](../issues/UD-E-15-read-leg-muscle-capacity-away-from-the-millard-minimum-activ.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Read Leg Muscle Capacity Away From the Millard Minimum-Activation Clamp                                           |
| [`UD-E-16`](../issues/UD-E-16-remove-the-name-keyword-grip-force-metric-and-its-physiologi.md) | Low      | scientific-accuracy | Confirmed-By-Reading | S    | Remove the Name-Keyword "Grip Force" Metric and Its Physiological-Range Flag                                      |
| [`UD-E-17`](../issues/UD-E-17-give-force-length-width-one-meaning-across-docstrings-and-co.md) | Low      | docs-vs-code        | Confirmed-By-Reading | S    | Give `force_length_width` One Meaning Across Docstrings and Code                                                  |

## Open Questions

- **Which production callers consume the OpenSim engine's `compute_drift_acceleration` and `compute_iaa_decomposition`?** I confirmed the defects on the engine itself but did not trace every consumer in the shared drift/control and reporting layers (outside this slice). A grep for both names across `src/shared/python` and `src/api` would size the blast radius of UD-E-02 and UD-E-03.
- **Tools pin.** `vendor/ud-tools` is an uninitialised submodule in this checkout, so repo imports were resolved against `<checkouts>/Tools/src` (read-only). If that tree differs from the pinned commit, logging or contract helpers could behave differently; none of the reproduced numbers depend on those helpers.
- **Thelen passive shape factor.** OpenSim 4.6 `Thelen2003Muscle` reports `KshapePassive = 5.0` and `FmaxMuscleStrain = 0.6`, and its equilibrated passive force matches the closed form with those values. I could not open the paper from this environment to confirm that 5.0 (rather than 4.0) is the printed value; UD-E-06 therefore specifies the OpenSim defaults and keeps both parameters configurable.
- **`mtu_joint_actuator.py` ownership.** UD-E-07 step 4 and part of its impact concern a module outside this slice's path list; the slice owner for `src/shared/python/biomechanics` should confirm the intended rigid-tendon state definition.
- **Unread kernels.** `motion_matching/**`, the native Moco and wrapped-path modules under `tour_matching/`, `spine/inverse_dynamics.py` (bulk), `spine/joint_reactions.py`, `musculoskeletal_grf.py` and `myofullbody/{mapping,share_ik,swing_pipeline}.py` were not audited. `tour_matching/polynomial_profile.py:343` is another text `.sto` reader that should be checked for `inDegrees` handling when UD-E-08 is fixed.
- **`couplings.JointCoupling.from_model`** collects every `mjEQ_JOINT` equality without consulting `model.eq_active0`, although its docstring says "active joint equalities". I did not have the MyoFullBody model to see whether any equality is inactive by default; if one is, the exact substitution would enforce a constraint MuJoCo does not.
- **CMC fixture.** Whether the mocap kinematics fixture required by `test_cmc_smoke_returns_finite_consistent_arrays` exists in any CI lane determines whether `run_cmc_smoke` has ever executed; I found no evidence that it has.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-E](../evidence/UD-E/).
