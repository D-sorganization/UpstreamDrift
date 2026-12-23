# UD-J: Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation

Findings in this domain: 13 (1 High, 10 Medium, 2 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The slice is about 94k lines of Python (estimation 27k, `loop_nullspace` 42k, perturbation 7k, optimisation
10k, force overlay 8k) from visibly different generations. The closed-loop null-space kernel and the newer
estimation kernels (white-jerk smoother, MAP and multi-trial estimators, MOSAIC inner solve) are careful and
well documented, and every piece I checked numerically is correct to round-off: KKT projector, grasp map and
split functional, covariance recursion against its adjoint form, UCM decomposition, split R-hat and ESS, the
Van Loan white-jerk discretisation. The serious problems are in the older layers. The legacy `SwingOptimizer`
(an active launcher tile) optimises joint angles and joint velocities as unrelated variables, so its torque
limits, energy and injury terms do not constrain the motion and its "optimal" clubhead speed is proportional
to the node count. The legacy Monte-Carlo perturbation analyzers report a "robustness score" that stays at
0.796 while the disturbance changes by eight orders of magnitude, and a profile comparison in which a
profile whose every trial fails is declared the winner with 94 % "confidence". In MOSAIC, qualification
Gate 1 cannot fail as wired, the planar conformance oracle passes literal constants to three of its seven
gates, and the whiteness gate averages signed per-channel statistics. Two fail-closed guards in the
estimators are weaker than documented: the default regularisation defeats the rank-deficiency NaN, and the
identifiability gate misses null directions spread over five or more parameters. The MuJoCo regressor
provider is wrong for light bodies and misplaces markers, but has no production caller. Only roughly 15 % of
the slice was read line by line; see the Coverage Ledger.

## Coverage Ledger

- Read in full:
  - `src/shared/python/loop_nullspace/`: `constrained_dynamics.py` (245), `decomposition.py` (789),
    `contracts.py`, `closure_convention.py`, `grip_split.py` (266), `grip_projection.py` (397), `qp_core.py`,
    `capacity.py`, `variance_propagation.py` (lines 1–330 of 517), `variability_ucm.py` (113),
    `variability_tnc.py` (158), `variability_split.py` (149), `mixing_diagnostics.py` (105),
    `paired_statistics.py` (about 60 % of 588).
  - `src/shared/python/perturbation/`: `statistics.py`, `robustness_score.py`, `noise.py`,
    `outcome_dispersion.py`, `config.py`, `analyzer_base.py` (453), `perturbation_base.py` (778),
    `local_jacobian.py`, `disturbance.py`, `cross_engine_runner.py` (lines 1–330 and `rank_engines`).
  - `src/shared/python/estimation/`: `kinematic_smoother.py` (396), `fit_uncertainty.py` (232),
    `identifiability.py` (342), `map_estimator.py` (990), `multi_trial.py` (608), `residuals.py` (484).
  - `src/shared/python/estimation/mosaic/`: `inertial.py` (300), `mujoco_regressor.py` (662),
    `planar_chain.py` (315), `pinocchio_provider.py` (326), `outer_solve.py` (663), `inner_solve.py` (324),
    `jerk_whiteness.py` (343), `planar_oracle.py` (lines 60–145), `qualification_gates.py` (lines 40–135),
    `leave_one_trial_out.py` (lines 286–400).
  - `src/shared/python/optimization/`: `_swing_kinematics.py` (160), `_swing_objectives.py` (140),
    `_swing_constraints.py` (97), `swing_optimizer.py` (header, model set-up, SciPy path, example).
  - `src/shared/python/force_overlay/`: `ellipsoid_display.py` (216), `ellipsoid_validation.py` (53),
    `conversions.py` (about 330 of 395).
  - `manuals/upstreamdrift/chapters/65-loop-null-space.qmd` (147), `69-interface-capability-ellipsoids.qmd`
    (111); `docs/research/loop_nullspace/loop_nullspace.tex` (convention, grasp-map and closing-hand sections).
- Swept (search/structural read): `loop_nullspace/global_sensitivity.py`, `arrival_factor.py`,
  `drift_prediction.py`, `optimization/casadi_backend.py` (docstring and structure only),
  `pendulum_simulator/perturbation_analysis.py` (the two functions imported by `analyzer_base.py`),
  tests under `tests/unit/estimation/`, `tests/unit/perturbation/`, `tests/unit/optimization/` (names and the
  assertions relevant to each finding), `src/config/feature_parity.json` and `capability_migration.json`
  (reachability of the swing optimiser).
- Not examined (time): about 115 of the 131 `loop_nullspace` modules, including `solvers.py`, `allocation.py`,
  `inverse_allocation.py`, `tangent_linearization.py`, `hit_and_run.py`, `feasible_set.py`, `envelopes.py`,
  all `muscle_*`, `noise_aware_*`, `strategy_*`, `replay*`, `simscape_*`, `ground_contact.py`,
  `impact_outcome_map.py`; all 16 `estimation/dime_*` modules (about 10k LOC), `moving_horizon.py`,
  `hermite_bounds.py`, `synthetic_*`; MOSAIC `analytic_derivatives.py`, `contact_wrenches.py`,
  `manifold_spline.py`, `observation_factors.py`, `activation_dynamics.py`, `humanoid_transfer.py`,
  `subject_fit.py`, `swing_registration.py`; `optimization/ocp/**`, `crocoddyl_backend.py`,
  `batch_swing_optimizer.py`, `swing_bridge.py`, `model_provider.py`, the audit/admission modules;
  `force_overlay/glyphs.py`, `projection.py`, `series.py`, `playback.py`, `bundle_provider.py`, `cog_*`,
  `cop_*`; manual chapter `11-grip-wrench.qmd`. The capability-ellipsoid mathematics of chapter 69 lives in
  `src/shared/python/spatial_algebra/interface_ellipsoids.py`, outside this slice, and was not compared.
- Executed checks (wrapper `work/UD-J/run.sh` = `timeout`, headless variables,
  `PYTHONPATH=<checkouts>/UpstreamDrift:<checkouts>/Tools/src`, private venv layered on the shared venv with
  `pydantic` added; the repository does not import without the Tools tree and `pydantic`):

  - `run.sh work/UD-J/r01_mujoco_regressor.py` — marker mapping, passive terms, light-body regressor.
  - `run.sh work/UD-J/r02_perturbation.py` — robustness score, `compare_profiles`, divergent noise paths.
  - `run.sh work/UD-J/r03_estimation_gates.py` — multi-trial covariance status, identifiability gate.
  - `run.sh work/UD-J/r04_smoother.py` — noise-parameter recovery over a 4×3 grid of (q_c, r).
  - `run.sh work/UD-J/r05_swing_optimizer.py`, `r06_swing_mesh.py` — swing optimiser consistency and mesh
    dependence.
  - `run.sh work/UD-J/r07_whiteness.py`, `r08_gates.py` — whiteness gate and qualification gates.
  - `run.sh work/UD-J/r09_verified.py` — numeric confirmation of kernels judged correct.
  - `run.sh work/UD-J/r10_zvcf.py` — ZVCF naming on the planar chain.
  - `run.sh work/UD-J/r11_lm_gain.py` — Levenberg–Marquardt gain ratio on an exactly linear residual.
  - `run.sh work/UD-J/r12_coeff_noise.py` — correlation and time growth of coefficient noise.

  All scripts are in `<audit-workdir>/UD-J/`; captured
  outputs of `r01`–`r09` are in its `out/` sub-directory. Every script was run with a timeout and exited 0.

## Verified Correct

- **KKT projector** (`constrained_dynamics.py:153-217`): for a random SPD `M` (7×7) and a rank-deficient but
  consistent `J` (4×7), `|J a + J̇v|`, `|M a + h − τ − Jᵀλ|`, `|J P_c|`, `|P_c − P_cᵀ|`, `|P_c M P_c − P_c|` are
  all ≤ 1.6e-15, and the block solve agrees with the projector to 1.6e-15 (`r09`).
- **Grasp map and split** (`grip_split.py`): `G K = 0`, `Φ K = I`, `G G# = I`, `Φ G# = 0` exactly (0.0e+00)
  for a rotated frame with offset grip points (`r09`). The closing-hand map matches the specification
  (`loop_nullspace.tex` lines 98, 565–572).
- **Closure convention conversion** (`closure_convention.py`): `C = blkdiag(R_gᵀ, R_gᵀ)·shift·undo` with shift
  `[[I, −skew(p_g − p_n)], [0, I]]` hand-derived; drift caveat is documented.
- **White-jerk discretisation** (`kinematic_smoother.py:64-94`): `F` equals `expm(A dt)` exactly and `Q_unit`
  equals the Van Loan integral to 2e-16 relative at 240 Hz (`r09`). Filter and RTS gain algebra read correct.
- **Noise-parameter ML estimate** (`kinematic_smoother.py:221-265`): the finite-difference seed
  `qc_seed = var3 * rate_hz` is dimensionally wrong (third-difference variance is `(11/20) q_c dt⁵ + 20 r`,
  so the seed is off by factors from 1.6e-10 to 5.7e5 on a 4×3 grid of `q_c` ∈ {1e-2, 1e1, 1e4, 1e8} and
  `r` ∈ {1e-8, 1e-4, 1} at 240 Hz, N = 720), but the optimiser still recovers `q_c` to a ratio of 0.45–1.01
  in 10 of 12 cells and `r` to 1.09–1.13 in 11 of 12. The misses are `q_c` ratios 0.25 and 88.6 (both with
  `q_c = 1e-2`, process noise far below measurement noise) and an `r` ratio 0.054 (`q_c = 1e8`, `r = 1e-8`),
  i.e. cells where one parameter is barely observable (`r04`). Not reported as a finding.
- **Covariance propagation** (`variance_propagation.py`): forward recursion and adjoint sum agree to 3e-16
  relative on a random time-varying chain (`r09`).
- **UCM** (`variability_ucm.py`): `v_ucm + v_ort` equals the covariance trace to 9e-16; an isotropic cloud
  gives ΔV = −0.005 (expected 0, N = 20 000); variance confined to `ker C` gives ΔV = n/d_ucm = 1.6667 (`r09`).
  The ΔV bounds and the Fisher-type transform match Latash et al./Verrel as cited.
- **TNC** (`variability_tnc.py`): the stated identity is algebraically exact; the permutation p-value uses the
  standard `(1 + #)/(1 + n)` form.
- **Mixing diagnostics** (`mixing_diagnostics.py`): AR(1) with ρ = 0.8, 4×20 000 draws gives ESS = 8937 against
  the closed form 8889, split R-hat 1.0007 (`r09`).
- **Paired statistics** (`paired_statistics.py`): joint index resampling for paired differences, Wilson
  failure interval, no CV reported, cross-check status gated on the nonlinearity report — read correct.
- **Disturbance spectra** (`perturbation/disturbance.py`): white `S0/dt`, exact AR(1) Ornstein–Uhlenbeck with
  variance `S0/(2τ)`, pink per-bin variance `2 df/f_k` — hand-verified.
- **Unequal-step central difference** (`perturbation/local_jacobian.py`): `(b² d₊ − a² d₋)/(ab(a+b))`
  hand-verified second-order.
- **Inertial parameterisation** (`mosaic/inertial.py`): pseudo-inertia `Σ = ½tr(I)·1 − I`, its inverse, the
  planar cone `m I_o ≥ |h|²` and its rotated-SOC projection read correct.
- **Planar chain regressor** (`mosaic/planar_chain.py`) and the MuJoCo regressor agree on a well-scaled
  3-link chain: `max|τ − Yπ| = 3.4e-9` (`r01`, first row of part b).
- **MOSAIC inner solve** (`inner_solve.py`): normal equations, Kaufman reduced Hessian `JᵀJ − (AᵀJ)ᵀ(AᵀA)⁻¹(AᵀJ)`
  read correct.
- **Hermite basis** (`map_estimator.py`) and **Brown–Conrady distortion** (`residuals.py`) match the standard forms.

## Prior-Review Status

| Prior ID              | Title                                                              | Status now                                                                                                   | Evidence                                                              |
| --------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| F-UD-042 (2026-10-16) | MOSAIC regressor uses central differences with fixed absolute step | Still present; this audit shows it is a correctness defect for light bodies, not only a cost issue (UD-J-08) | `src/shared/python/estimation/mosaic/mujoco_regressor.py:504`, `:552` |

No other finding of `docs/development/adversarial-review/2026-10-16/` falls in this slice (F-UD-008, -016, -017
are `motion_matching`). `tests/unit/motion_matching/test_zvcf_single_definition.py:3-6` acknowledges the naming
residue reported as UD-J-12.

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                   |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | --------------------------------------------------------------------------------------- |
| [`UD-J-01`](../issues/UD-J-01-tie-joint-velocities-to-joint-angles-in-the-legacy-swing-opt.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Tie Joint Velocities to Joint Angles in the Legacy Swing Optimizer                      |
| [`UD-J-02`](../issues/UD-J-02-replace-the-cv-based-robustness-score-with-a-measure-that-re.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Replace the CV-Based Robustness Score With a Measure That Responds to Disturbance Size  |
| [`UD-J-03`](../issues/UD-J-03-make-profile-comparison-fail-closed-and-statistically-valid.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make Profile Comparison Fail Closed and Statistically Valid                             |
| [`UD-J-04`](../issues/UD-J-04-make-mosaic-qualification-gate-1-falsifiable-and-remove-hard.md) | High     | validation-gap      | Confirmed-Reproduced | M    | Make MOSAIC Qualification Gate 1 Falsifiable and Remove Hard-Coded Gate Inputs          |
| [`UD-J-05`](../issues/UD-J-05-gate-whiteness-per-channel-with-sample-size-aware-thresholds.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Gate Whiteness per Channel With Sample-Size-Aware Thresholds                            |
| [`UD-J-06`](../issues/UD-J-06-stop-the-default-regularisation-from-masking-rank-deficient.md)  | Medium   | numerical-method    | Confirmed-Reproduced | S    | Stop the Default Regularisation From Masking Rank-Deficient Multi-Trial Covariances     |
| [`UD-J-07`](../issues/UD-J-07-flag-every-rank-deficient-direction-in-the-identifiability-g.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Flag Every Rank-Deficient Direction in the Identifiability Gate and Scale the Probe     |
| [`UD-J-08`](../issues/UD-J-08-compute-the-mujoco-regressor-without-leaving-the-physical-co.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Compute the MuJoCo Regressor Without Leaving the Physical-Consistency Cone              |
| [`UD-J-09`](../issues/UD-J-09-fix-marker-to-body-mapping-in-the-mujoco-regressor-provider.md)  | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Fix Marker-to-Body Mapping in the MuJoCo Regressor Provider                             |
| [`UD-J-10`](../issues/UD-J-10-unify-the-two-perturbation-analyzer-bases-and-their-noise-ge.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Unify the Two Perturbation Analyzer Bases and Their Noise Generators                    |
| [`UD-J-11`](../issues/UD-J-11-define-torque-profile-noise-in-physical-units-and-correct-th.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Define Torque-Profile Noise in Physical Units and Correct the Colour and Mode Semantics |
| [`UD-J-12`](../issues/UD-J-12-rename-the-planar-chain-zvcf-field-to-match-the-normative-zv.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | Rename the Planar-Chain "Zvcf" Field to Match the Normative ZVCF Contract               |
| [`UD-J-13`](../issues/UD-J-13-correct-the-levenberg-marquardt-predicted-decrease-in-the-mo.md) | Low      | numerical-method    | Confirmed-Reproduced | S    | Correct the Levenberg–Marquardt Predicted Decrease in the MOSAIC Outer Solve            |

## Open Questions

- **Semantics of `marker_jacobians` across regressor providers.** `PlanarChain.marker_jacobians` returns
  derivatives with respect to link lengths; `MujocoRegressorModel.marker_jacobians` returns `R_body` per
  marker (`mujoco_regressor.py:655`, derivative with respect to the marker offset); `outer_solve`
  writes the provider's array into the geometry columns. Whether the MuJoCo and Pinocchio providers can be
  used with `outer_solve` at all needs a run of the outer solve with a non-planar provider (none exists in
  the tests).
- **`grip_projection.project_trajectory_60fps`** (`grip_projection.py:352-397`) resamples every `qpos` column
  with `np.interp`. If a model with free or ball joints is passed, quaternion components are interpolated
  without renormalisation or sign continuity. Only test callers were found; resolving needs the list of
  models that reach this function.
- **`optimization/casadi_backend.py`** reports `success=bool(stats.get("success", True))`; whether IPOPT can
  return stats without the key (which would default to success) was not checked. The OCP package
  (`optimization/ocp/**`), the Crocoddyl backend and the batch optimiser were not examined.
- **Smoother seed.** `kinematic_smoother.py:241` seeds `q_c` with a dimensionally inconsistent value. The ML
  optimiser recovers in `r04`, but a bounded or prior-penalised variant (if one is added) would inherit the
  bias; a seed of `max((var3 − 20 r) · rate⁵ · 20/11, floor)` is the consistent one.
- **TNC identity residual** (`variability_tnc.py`): `identity_residual` is zero by construction, so it does not
  check anything; whether it is cited as verification evidence elsewhere was not traced.
- **Capability ellipsoids** (manual chapter 69): the mathematics is in
  `src/shared/python/spatial_algebra/interface_ellipsoids.py`, outside this slice; only the display and
  validation wrappers in `force_overlay` were read.
- **Unexamined bulk of `loop_nullspace` and all of `estimation/dime_*`** (see Coverage Ledger): the modules
  read were of high quality, which lowers but does not remove the risk in the remainder; the solver,
  hit-and-run sampler and muscle-redundancy modules are the first candidates for a follow-up pass.
- **Reachability of the legacy perturbation path.** No importer of `cross_engine_runner` was found under
  `src/api`, `src/launchers` or `src/tools` by grep; the engine analyzers and the pendulum GUI panel do use the
  affected bases. Whether the legacy `run_batch`/`compare_profiles` API is scheduled for retirement in favour
  of `run_canonical_batch` would change the preferred fix for UD-J-02, -03, -10 and -11 (retire instead of
  repair).

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-J](../evidence/UD-J/).
