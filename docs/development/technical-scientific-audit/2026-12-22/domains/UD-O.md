# UD-O: Robotics, Control, Learning, Neural Motion and Research Modules

Findings in this domain: 23 (21 Medium, 2 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

This slice holds two very different bodies of code. The first is the recent, receipt-bound feedback-control
work described by manual chapters 17 and 21–27 (sparse collocation, control-loop tuning, bounded NMPC, BoxFDDP,
manifold derivatives): the equations I checked there are correct, the claims are narrow and honestly labelled
"provisional/synthetic", and almost every number in the chapters matches a committed receipt. The second is an
older layer of general robotics/learning/research modules (`src/robotics`, `src/research`, `src/learning`,
`physics_informed`, parts of `neural_motion`) whose textbook formulas are often right in isolation (ZMP, friction
cone, neo-Hookean stress, MLP back-propagation) but whose _solvers and glue_ contain defects that return wrong
answers with a success flag. The largest risks are: (1) the research iLQR/MPC ignores the tracking reference in
its backward pass and never enforces constraints, so `WholeBodyMPC`/`CentroidalMPC` report `success=True` for a
zero-control or falling solution; (2) the whole-body controller returns torques that violate its own torque
limits, puts wrenches on unactuated base rows, and mis-indexes floating-base posture targets; (3) the
`WHOLE_BODY` control strategy and the default "PINN shadow" report both emit placeholder numbers (zeros /
an untrained random network) with no warning; (4) research MPC, the differentiable engine and system
identification only reset state on `MockPhysicsEngine` — on every real engine the supplied state is silently
ignored; (5) validation numbers reported by the imitation learners and the neural-motion split tooling can be
contaminated by leakage. None of these areas appears in the earlier adversarial reviews.

## Coverage Ledger

- Read in full:
  - `src/robotics/locomotion/zmp_computer.py` (586), `src/robotics/contact/friction_cone.py` (332),
    `src/robotics/contact/grasp_analysis.py` (392), `src/robotics/control/whole_body/qp_solver.py` (696),
    `wbc_controller.py` (938), `task.py` (451), `src/robotics/sensing/noise_models.py` (494),
    `imu_sensor.py` (485)
  - `src/research/mpc/controller.py` (617), `specialized.py` (460), `src/research/differentiable/engine.py` (924),
    `src/research/deformable/objects.py` (830), `src/research/multi_robot/coordination.py` (lines 280–547)
  - `src/learning/imitation/_mlp.py` (274), `_gail.py` (429), `_base.py` (249), `_bc.py` (60–309),
    `_dagger.py` (30–213), `dataset.py` (`to_transitions`); `src/learning/rl/base_env.py` (60–409),
    `configs.py` (253), `humanoid_envs.py` (30–405), `manipulation_envs.py` (60–330);
    `src/learning/sim2real/system_identification.py` (276–460)
  - `src/reinforcement_learning/trajectory_funnel_benchmark.py` (444)
  - `src/shared/python/physics_informed/` — `loss.py` (213), `rigid_core.py` (215), `hybrid_model.py` (222),
    `mlp_residual.py` (173), `shadow_model.py` (294); its consumer
    `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py:494-540`
  - `src/shared/python/neural_motion/episodes/splits.py` (230), `normalize.py` (133),
    `baselines/dataset.py` (200), `train.py` (311), `classical.py` (141), `neural.py` (102), `evaluate.py` (84),
    `benchmark/gates.py` (176)
  - Code behind manual chapters 17/23/24/26: `src/shared/python/motion_matching/sparse_collocation_spike.py`
    (1–430 of 798), `bounded_nmpc.py` (150–381), `distributed_feedback.py` (405–600);
    `src/engines/physics_engines/mujoco/python/box_fddp_tracking.py` (376), `native_box_fddp_hinge.py` (131),
    `native_manifold_calculus.py` (80)
  - Manual chapters `21-control-loop-tuning.qmd`, `25-native-manifold-derivative.qmd` (full),
    `24-native-box-fddp-candidate.qmd` (1–60), `26-native-manifold-box-fddp.qmd` (30–109); receipts
    `docs/development/feedback_controls/F04_NATIVE_COUPLING_RECEIPT_MJ38.json`, `F05C_…`, `F05D_…`, `F02_…`
  - `tests/research/test_mpc_controller.py` (228)
- Swept (search/structural read): `src/robotics/locomotion/footstep_planner.py`; `src/research/neural_policy/*`
  (module headers — all labelled exploratory/diagnostic); `src/shared/python/training/**` (job/metric
  infrastructure, no scientific kernel; CVAE adapter grepped for split handling);
  `src/shared/python/humanoid_robotics/option_a/*` (headers); remaining `neural_motion` file list;
  `src/shared/python/control_interface.py:573-594`; `src/engines/protocols.py`; all engine `set_state`
  definitions; `SPEC.md` (grep for slice modules, F14 status row, Known Limitations).
- Not examined: `src/unreal_integration/**` (8.4 kLOC visualisation/streaming — no time);
  `src/learning/retargeting/retargeter.py` (1096); `src/learning/sim2real/domain_randomization.py`,
  `_simscape_compat.py`; `src/learning/policy_experiments/*`; `src/robotics/planning/**` (collision/GJK, RRT),
  `contact_manager.py`, `gait_state_machine.py`, `force_torque_sensor.py`; `src/research/multi_robot/system.py`
  and `coordination.py:1-280`; `neural_motion/{teachers,surrogates,proposals,inference,matrix,turnover}/**`,
  `experiment.py`, `audit.py`, `benchmark_comparison_ledger.py`, `benchmark/{efficiency,economics,runner}.py`;
  `src/shared/python/osl_scoping/*`; `control_loop_tuning.py` (735, body not read — only the chapter and its
  receipt were compared); `native_manifold_box_fddp.py` (578), `native_tangent_derivative.py`,
  `native_nmpc_tracking.py`, `native_activation_manifold.py`, `native_marker_fit.py`; chapters 23, 27, 28 text.
  These need a follow-up pass; nothing in this report should be read as clearing them.
- Executed checks (all scripts in `<audit-workdir>/UD-O/`, run
  with `PYTHONPATH=<checkouts>/UpstreamDrift:<checkouts>/Tools/src` and the shared venv):
  - `mpc_repro.py` — repo iLQR vs an independent dense finite-horizon LQR on a double integrator (5 cases)
  - `setter_repro.py` — MPC dynamics on an engine exposing the real `set_state(q, v)` API
  - `wbc_repro.py` — WBC torque limits, task types, floating-base posture task with a stub engine
  - `qp_repro.py` — 300 random box-constrained QPs: `NullspaceQPSolver` vs SciPy L-BFGS-B
  - `cable_repro.py` — cable bending direction, Newton III, `get_tension`
  - `grasp_repro.py` (+ `grasp_dbg.py`) — force-closure tests and `required_contact_forces`
  - `bc_repro.py` — behaviour-cloning save/load round trip and validation-split leakage
  - `imu_repro.py` — seeded accelerometer/gyro noise correlation; cascade low-pass −3 dB point
  - `split_repro.py` — duplicate episodes across neural-motion splits; `TrainOnlyNormalizer` and `q_next`

## Verified Correct

- **ZMP and capture point** (`zmp_computer.py:197-206`): `x = c_x − z·a_x/(a_z+g) − L̇_y/(m(a_z+g))`,
  `y = c_y − z·a_y/(a_z+g) + L̇_x/(m(a_z+g))` re-derived from the moment balance about the ZMP; capture point
  `ξ = c + ċ/ω`, `ω = sqrt(g/z)` matches the linear inverted pendulum model.
- **Friction cone** (`friction_cone.py`): inscribed N-gon uses `μ·cos(π/N)`; second-order-cone projection
  handles the three cases (inside, polar cone → 0, boundary) correctly. WBC 4-face pyramid
  `|f_x|+|f_y| ≤ μ f_z` is a valid inner approximation.
- **`grasp_analysis.check_force_closure`**: rank-6 plus origin-strictly-inside-hull (Ferrari–Canny ε). It
  correctly returns `(False, 0.0)` for three same-face contacts (`grasp_repro.py`).
- **iLQR value recursion formulas** (`controller.py` `Qx, Qu, Qxx, Quu, Qux`, `V_x`, `V_xx` updates) are the
  standard Gauss–Newton ones; the defect is in the cost derivatives fed to them (UD-O-01).
- **Centroidal dynamics** (`specialized.py`): `m c̈ = Σf + m g`, `L̇ = Σ (p_i − c) × f_i`.
- **Neo-Hookean soft body** (`objects.py`): `P = μ(F − F⁻ᵀ) + λ ln J · F⁻ᵀ`, nodal forces `H = −V₀ P Dm⁻ᵀ`.
- **Imitation MLP** (`_mlp.py`): forward pass, back-propagation, inverted dropout and Adam bias correction;
  GAIL discriminator binary-cross-entropy gradients.
- **IMU orientation integration**: quaternion right-multiplied by the exponential map of `ω·dt`, renormalised.
- **Sparse collocation defects** (`sparse_collocation_spike.py:221-247`): implicit-midpoint/trapezoid rows
  `(q⁺−q)/h − ½(v⁺+v) = 0` and `m(v⁺−v)/h + ½c(v⁺+v) + ½k(q⁺+q) − τ = 0` are exact for the declared linear
  plant; the Jacobian signs and the `sqrt(w·h)` effort weighting are right; replay uses an independent RK45.
- **Native hinge linearisation** (`native_box_fddp_hinge.py:38-49`): degree-4 Taylor polynomial of the augmented
  generator equals one RK4 step of a linear system under a held input; it is additionally checked against
  `mj_step` to 1e-11 at load time.
- **BoxFDDP LQR action** (`box_fddp_tracking.py:92-130`): expanding
  `(Ax+Bu−t)ᵀW(Ax+Bu−t) + uᵀRu` against Crocoddyl's `½xᵀQx + ½uᵀRu + xᵀNu + qᵀx + rᵀu` gives exactly the
  `Q=2AᵀWA`, `R=2(BᵀWB+R_u)`, `N=2AᵀWB`, `q=−2AᵀWt`, `r=−2BᵀWt` in the code.
- **Manifold Gauss–Newton cost derivatives** (`native_manifold_calculus.py:61-80`): chain rule through the
  native step (`Lx = Fxᵀ g`, `Lu = Fuᵀ g + 2Ru`, `Lxx = FxᵀCFx`, …) with `g = 2JᵀWe` is correct; the docstring
  states which second-order terms are dropped.
- **Manual chapters 21/25/26 versus receipts**: objective 0.011786→0.007921, held-out RMSE 0.11917→0.09647 rad,
  192/4 evaluations, 174 distinct inputs, response matrix entries, derivative p50/p95/worst 1.56/3.23/3.61 ms,
  BoxFDDP vs SciPy realised costs 31.93/254.35 and 61.80/201.83 and "three of eight commands admitted" all
  match the committed JSON. One timing figure does not (UD-O-22).
- **Neural-motion promotion gate** (`benchmark/gates.py`): fails closed on missing/zero/non-comparable evidence;
  the absence of sample-size thresholds is declared in the docstring as pending a statistical review.
- **`trajectory_funnel_benchmark.py`**: the former placeholder (#7983) is gone; it now runs a real ARS
  optimisation on a declared toy plant and reports mode-neutral metrics.

## Prior-Review Status

| Prior ID                  | Title                                             | Status now                                                                                                                              | Evidence                                                                    |
| ------------------------- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| F-UD-001…043 (2026-10-16) | Adversarial review findings                       | None of them concerns this slice (searched the index and findings for robotics / learning / research / neural_motion / mpc / zmp / wbc) | `docs/development/adversarial-review/2026-10-16/`                           |
| Remediation ledger 9410   | Adversarial review remediation                    | No entry in this slice                                                                                                                  | `docs/development/adversarial_review_remediation_9410.md`                   |
| 2026-04-22 assessment     | Adversarial review                                | No entry in this slice                                                                                                                  | `docs/assessments/adversarial_review_2026-04-22.md`                         |
| code ref #8017            | ZMP angular-momentum term                         | Fixed                                                                                                                                   | `src/robotics/locomotion/zmp_computer.py:197-206`                           |
| code ref #8022            | `NullspaceQPSolver` silently dropped inequalities | Fixed (rejects them); a different defect remains (UD-O-19)                                                                              | `src/robotics/control/whole_body/qp_solver.py:464-468`                      |
| code ref #7983            | Trajectory-funnel benchmark had no agent          | Fixed                                                                                                                                   | `src/reinforcement_learning/trajectory_funnel_benchmark.py` (`train_agent`) |
| code ref #7570            | iLQR gain solve                                   | Fixed for the gain solve only; reference handling still wrong (UD-O-01)                                                                 | `src/research/mpc/controller.py:430-447`, `SPEC.md:1175`                    |
| code ref #7973/#15012     | "GAIL" naming                                     | Fixed (labelled offline state-perturbed adversarial imitation)                                                                          | `src/learning/imitation/_gail.py`                                           |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                                    |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | -------------------------------------------------------------------------------------------------------- |
| [`UD-O-01`](../issues/UD-O-01-make-the-ilqr-backward-pass-differentiate-the-cost-it-actual.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Make the iLQR Backward Pass Differentiate the Cost It Actually Evaluates                                 |
| [`UD-O-02`](../issues/UD-O-02-research-mpc-differentiable-engine-and-system-identification.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Research MPC, Differentiable Engine and System Identification Must Set Engine State Through the Real API |
| [`UD-O-03`](../issues/UD-O-03-put-torque-limits-inside-the-wbc-problem-and-return-dynamica.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Put Torque Limits Inside the WBC Problem and Return Dynamically Consistent Torques                       |
| [`UD-O-04`](../issues/UD-O-04-compute-posture-and-joint-limit-errors-on-the-configuration.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Compute Posture and Joint-Limit Errors on the Configuration Manifold for Floating-Base Models            |
| [`UD-O-05`](../issues/UD-O-05-stop-the-whole-body-control-strategy-from-returning-zero-tor.md) | Medium   | implementation-bug  | Confirmed-By-Reading | S    | Stop the `WHOLE_BODY` Control Strategy From Returning Zero Torques                                       |
| [`UD-O-06`](../issues/UD-O-06-do-not-emit-pinn-residuals-from-an-untrained-random-network.md)  | Medium   | validation-gap      | Confirmed-By-Reading | M    | Do Not Emit "PINN Residuals" From an Untrained Random Network in the Motion-Matching Report              |
| [`UD-O-07`](../issues/UD-O-07-enforce-mpc-constraints-or-report-them-as-violated-fix-the-m.md) | Medium   | implementation-bug  | Confirmed-Reproduced | L    | Enforce MPC Constraints or Report Them as Violated; Fix the Multi-Row Crash                              |
| [`UD-O-08`](../issues/UD-O-08-correct-the-cable-bending-force-sign-and-newton-s-third-law.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Correct the Cable Bending Force (Sign and Newton's Third Law)                                            |
| [`UD-O-09`](../issues/UD-O-09-replace-the-rank-only-force-closure-test-and-unconstrained-l.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Replace the Rank-Only Force-Closure Test and Unconstrained Load Sharing in Cooperative Manipulation      |
| [`UD-O-10`](../issues/UD-O-10-honour-tasktype-equality-tasks-must-be-constraints-and-conta.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Honour `TaskType` — Equality Tasks Must Be Constraints, and Contacts Need a No-Slip Row                  |
| [`UD-O-11`](../issues/UD-O-11-make-required-contact-forces-solve-the-friction-cone-problem.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make `required_contact_forces` Solve the Friction-Cone Problem Its Docstring States                      |
| [`UD-O-12`](../issues/UD-O-12-report-real-cable-tension-and-give-the-mass-spring-models-co.md) | Medium   | units               | Confirmed-Reproduced | M    | Report Real Cable Tension and Give the Mass–Spring Models Consistent Units                               |
| [`UD-O-13`](../issues/UD-O-13-split-imitation-data-by-demonstration-and-stop-reporting-tra.md) | Medium   | validation-gap      | Confirmed-Reproduced | M    | Split Imitation Data by Demonstration and Stop Reporting Training Loss as Validation Loss                |
| [`UD-O-14`](../issues/UD-O-14-restore-the-saved-network-configuration-when-loading-an-imit.md) | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Restore the Saved Network Configuration When Loading an Imitation Policy                                 |
| [`UD-O-15`](../issues/UD-O-15-make-neural-motion-splits-leak-proof-against-duplicated-epis.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Make Neural-Motion Splits Leak-Proof Against Duplicated Episodes                                         |
| [`UD-O-16`](../issues/UD-O-16-normalise-q-next-with-q-and-apply-or-stop-recording-the-norm.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Normalise `q_next` With `q`, and Apply (Or Stop Recording) the Normaliser in the Baseline Trainer        |
| [`UD-O-17`](../issues/UD-O-17-repair-the-rl-environment-contract-episode-length-observatio.md) | Medium   | implementation-bug  | Confirmed-By-Reading | L    | Repair the RL Environment Contract (Episode Length, Observation Shape, Reset Behaviour, Silent Zeros)    |
| [`UD-O-18`](../issues/UD-O-18-give-imu-noise-channels-independent-random-streams-and-a-fil.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Give IMU Noise Channels Independent Random Streams and a Filter Whose Cut-Off Is the Declared One        |
| [`UD-O-19`](../issues/UD-O-19-complete-the-active-set-logic-of-nullspaceqpsolver-or-stop-i.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Complete the Active-Set Logic of `NullspaceQPSolver` or Stop It Reporting Success                        |
| [`UD-O-20`](../issues/UD-O-20-make-the-differentiable-engine-optimiser-do-what-its-interfa.md) | Medium   | numerical-method    | Confirmed-By-Reading | M    | Make the Differentiable-Engine Optimiser Do What Its Interface Says and Report Honest Convergence        |
| [`UD-O-21`](../issues/UD-O-21-add-the-missing-kinematic-bias-terms-and-contact-frame-handl.md) | Medium   | scientific-accuracy | Confirmed-By-Reading | M    | Add the Missing Kinematic Bias Terms and Contact-Frame Handling to the Whole-Body Controller             |
| [`UD-O-22`](../issues/UD-O-22-reconcile-the-control-loop-tuning-wall-time-figure-with-its.md)  | Low      | docs-vs-code        | Confirmed-By-Reading | S    | Reconcile the Control-Loop-Tuning Wall-Time Figure With Its Committed Receipt                            |
| [`UD-O-23`](../issues/UD-O-23-do-not-evaluate-zmp-stability-against-a-foot-placed-at-the-w.md) | Low      | validation-gap      | Confirmed-By-Reading | S    | Do Not Evaluate ZMP Stability Against a Foot Placed at the World Origin by Default                       |

## Open Questions

1. **Tools tree used for imports.** `vendor/ud-tools` is empty in this checkout, so repository code was imported
   with the sibling checkout `<checkouts>/Tools/src` on `PYTHONPATH`, which is not necessarily the pinned
   commit. None of the reproduced defects lives in Tools code, but the coordinator should note the seam.
2. **Paths not executed.** JAX/Equinox, Gymnasium, PyTorch, Crocoddyl, OSQP and CVXPY are not in the shared
   environment. UD-O-06 (shadow report) and UD-O-17 (RL environments) are therefore read-only findings, and
   the BoxFDDP/NMPC code behind chapters 24–26 was verified by algebra and by receipt comparison, not by
   re-running the solvers.
3. **Ownership of UD-O-05.** `src/shared/python/control_interface.py` is outside this slice's path list; the
   finding is recorded here because it is the only production consumer of the slice's whole-body controller.
   Deduplicate against the slice that owns `src/shared/python/control_interface.py`.
4. **Quaternion convention in the humanoid reward.** `humanoid_envs.py:207` computes
   `up_z = 1 - 2 * (quat[1]**2 + quat[2]**2)`, which is correct only for `[w, x, y, z]`. I did not establish
   what each engine's `get_base_orientation()` returns (MuJoCo uses w-first; Pinocchio/Drake free-flyer
   configurations store x, y, z, w). If any engine returns x-first, the uprightness reward and fall detection
   are wrong; this needs a decision on a single documented convention.
5. **IMU input semantics.** `IMUSensor.read` takes "true linear acceleration" and adds noise; a physical
   accelerometer measures specific force `a − g` in the sensor frame. The class has
   `get_gravity_in_sensor_frame()` but `read` does not use it. Is the caller expected to pass specific force?
   If not, simulated accelerometer data lacks gravity.
6. **Promotion-gate sample sizes.** `neural_motion/benchmark/gates.py` deliberately has no minimum sample size
   or confidence-interval rule, citing a pending statistical review (Repository_Management#1840, as written in
   the module docstring; not verified). Until that lands a candidate can be promoted on one trial per cell.
7. **Unexamined areas** (see Coverage Ledger): `src/unreal_integration/**`, `learning/retargeting`,
   `sim2real/domain_randomization.py`, `robotics/planning/**`, most of `neural_motion/{teachers,surrogates,
proposals,inference}`, `osl_scoping`, `control_loop_tuning.py` internals and
   `native_manifold_box_fddp.py`/`native_nmpc_tracking.py`. A second pass should cover at least retargeting
   (kinematic scaling claims), domain randomisation (parameter ranges and units) and the planning collision
   code.
8. **Which of the older research modules are user-reachable?** `src/research/{mpc,differentiable,deformable,
multi_robot}` appear to be library code without a launcher tile; if they are exposed through the API or UI
   the severities of UD-O-01, UD-O-07, UD-O-08 and UD-O-09 stand, and if they are intended only as scaffolding the owner may prefer
   to mark them experimental (with a runtime warning) rather than repair all of them.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-O](../evidence/UD-O/).
