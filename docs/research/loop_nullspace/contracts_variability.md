# Per-Child Contract Appendix: Variability and Sensitivity Contracts

This file continues `contracts.md` with the variability, sensitivity and
inertial-ensemble contracts from NSX-80 through NSX-98 and NSX-62.

## NSX-80 Variability Sensitivity (#12709)

Specification only; no production module. Section numbers in
`loop_nullspace.tex` (Variability Sensitivity, `sec:variability`) are the
citable contract for every variability child (epic section 5A, V1 to V8):

| Section | Content | Golden keys |
|---|---|---|
| `sec:var-lin` | KKT linearization on the tangent bundle, reactions re-solved, `K_geom(λ) = Σ_r λ_r ∇²Φ_r`; `G_t N = 0` | `linearization`, `golfer_preload` |
| `sec:var-salt` | Event projection `Π` and saltation matrix `S`, `S f⁻ = f⁺` | `saltation` |
| `sec:var-cov` | Covariance recursion and adjoint form | `min_variance.model` |
| `sec:var-mechanisms` | M1 signal-dependent noise, M2 geometric preload, M3 muscle impedance (MyoSuite/OpenSim only); `OBJECTIVE_FLAT_INVARIANT` when none is declared | `min_variance`, `additive_noise_flat` |
| `sec:var-face` | Wrapped face-angle error, bias, SD, IQR, exceedance, miss probability; coefficient of variation banned for zero-centred outcomes | none |

Registry additions (`src/config/loop_nullspace_registry.json`): hypotheses
`H-NOISE-ADDITIVE`, `H-NOISE-SIGNAL-DEPENDENT`, `H-GEOMETRIC-PRELOAD`,
`H-DECLARED-JOINT-IMPEDANCE`, `H-SENSORIMOTOR-DELAY`, `H-TIMING-JITTER`,
`H-MUSCLE-SHORT-RANGE-STIFFNESS`; eight citations, all `VERIFIED` against
retrieved abstracts (Harris and Wolpert 1998, Jones et al. 2002, Todorov and
Jordan 2002, Scholz and Schoener 1999, Mueller and Sternad 2004, Burdet et al.
2001, Cusumano and Dingwell 2013, Cui et al. 2008). Partial-support caveats are
kept in each `claim_checked`: Scholz and Schoener (variance partition not in the
abstract), Burdet (impedance geometry, not co-contraction) and Cui (feline,
force-dependent rather than activation). Hypothesis statements claim only what
the abstract supports; impedance values and noise amplitudes are declared by the
user, not measured.

Preconditions for consumers: use the golden values as oracles, never as
inputs. Postconditions: the `z`-dependence of `F_t` appears only through
`λ(z)`; an additive-noise objective with no M2 has gradient exactly zero.
Non-claims: noise amplitudes are declared hypotheses, not measurements; no claim
that any golfer uses a minimum-variance allocation.

## NSX-87 MuJoCo and MyoSuite Derivatives (#12716)

`MujocoForceAdapter.constrained_acceleration_derivatives(q, v, tau)` (and the
MyoSuite subclass) drive the single NSX-84 `FiniteDifferenceDerivatives`
routine with the adapter's canonical `M`, `h`, `J_c`, `Jdot_v` through
`loop_nullspace/adapter_derivatives.py`. The derivatives are those of the rigid
hard-KKT solve with the reaction re-solved; capability is `PARTIAL` with
`derivative_method=finite_difference` (central differences along retractions,
step `1e-5`).

* MyoSuite refuses (`DerivativeCapabilityUnavailable`) and reports `NONE`
  unless `kkt_regularization == 0`.
* Muscle activation states are unsupported (`UNSUPPORTED_STATE_COMPONENTS`).
  NSX-94 adds quasi-static muscle stiffness on top of the coordinate
  derivatives (`apply_muscle_stiffness`); activation and fibre-length dynamics
  remain undifferentiated.
* Non-claim: `mjd_transitionFD` differentiates MuJoCo's soft stepping
  (solref/solimp compliance). It is a separately characterised registry entry
  and its sensitivities are not conformance evidence here.
* Pinocchio agreement (same specification, state and load; basis-independent
  operators `D P^T`): the bound is the registered NSX-56 Track N tolerance
  propagated through the differencing step, `max(1e-11, 1e-11, 1e-12, 1e-8) /
  1e-5 = 1e-3` (scaled). Measured: acceleration `7e-12`, reaction `1e-10`,
  `d a/d tau` `4e-12`, `d a/d xi` `9e-7`, `d a/d eta` `6e-5`, `d lambda/d xi`
  `1e-5`, `d lambda/d eta` `7e-5`. Agreement between engines is not physical
  validation.

## NSX-90 Variance Propagation (#12719)

Modules (all under `src/shared/python/loop_nullspace/`):

- `variance_propagation.py`: `propagate_covariance(dyn, p0, sigma)` (forward
  `P_{t+1} = A P Aᵀ + B Σ Bᵀ`), `adjoint_kernels(dyn, C)` ->
  `AdjointKernels` with `s_y_x0` (`S_{y,x0}`) and `s_y_tau(t)`
  (`S_{y,τ}(t)`), `adjoint_covariance`, `variance_budget` (by input class and
  step), `augment_persistent` (per-trial parameter states),
  `euler_dynamics` (`A = I + dt F`, `B = dt G`, any tangent dimension),
  `step_covariances` (from `DisturbanceSpec`, timestep consistent) and
  `event_outcome_rows` (`C Π`, NSX-83; it refuses a near-grazing impact,
  transversality below `GRAZING_TRANSVERSALITY`, with `ValueError`, the gate
  the outcome map flags `UNRELIABLE_LINEAR_ESTIMATE`). `LinearizedDynamics`
  is reused from `estimation/mosaic/local_policy.py`.
- `nonlinearity_gate.py`: `assess_nonlinearity(rollout, directions, *,
  amplitude, gate_threshold)`. **`gate_threshold` has no default**: NSX-80
  specifies a gate but no number, so the caller supplies it.
  `LinearValidity` is `LINEAR_VALID`, `NOT_LINEAR_VALID` or `NOT_ASSESSED`.
- `variance_records.py`: `assess_variance(problem, declaration, *,
  outcome_units, gate=None)` returning typed `QuantityRecord`s. Kernels are
  `INVARIANT` unless M2 or M3 is declared; variance is `INVARIANT` with the
  noise hypothesis in `conditioning` when no mechanism is declared and
  `FAMILY_DEPENDENT` otherwise.

Preconditions: symmetric covariances, conformal shapes, finite inputs
(`ValueError`). Postconditions: adjoint and forward variance agree to 1e-12
(tests) and 1e-9 (runtime `ensure`); the budget parts sum to the total.
Non-claims: linear predictions do not cover saturation, slip or missed impacts.

## NSX-91 Paired Nonlinear Monte Carlo (#12720)

Modules (all under `src/shared/python/loop_nullspace/`):

- `paired_mc_spec.py`: `CampaignSpec` (disturbances, grid, trial counts, paired
  and hold-out seeds, `OutcomeChannel`s, optional `GeneratorSpec`),
  `TrialDraw` (each draw is a pure function of seed set, trial index and
  disturbance), `IntegratorSignature`, `require_independent_integrator`
  (R13: a replay sharing the generator's integrator name or step is an inverse
  crime and raises) and `compare_noise` (identical generator noise is circular
  and raises; different noise is flagged `noise_mismatched_to_generator`).
- `paired_monte_carlo.py`: `run_campaign(spec, strategies, *, batch_size=1)`
  and `run_seed_set`. Every `Strategy` sees the same draws (common random
  numbers); results are identical for any `batch_size`. Rollouts are never
  dropped: `TrialStatus` is `OK`, `FAILED`, `MISSED` (`TrialMiss`) or
  `NON_ADMISSIBLE` (`TrialNonAdmissible`); `tally` counts them and gives a
  Wilson interval on the failure rate. Programming errors propagate.
- `paired_statistics.py`: `summarise` (wrapped `OutcomeDispersion` for angle
  outcomes, `ScalarDispersion` otherwise, seeded bootstrap intervals),
  `compare_strategies` (paired differences resampled jointly; open-loop versus
  feedback needs `allow_cross_mode=True` and is recorded), `holdout_consistent`,
  `cross_check_linear` (MC SD versus the NSX-90 prediction; the gap is always
  reported, `AGREES` only if the gate ran and passed) and `sd_records`
  (`QuantityRecord`s, `UNVALIDATED`, mode label as a convention).
- `replay_campaign.py`: `replay_strategy(spec, name, ReplayCase, TorqueNoise,
  outcome_fn)` runs NSX-31 `replay()` under held torque noise; the strategy
  mode is the replay mode (R10), the integrator is RK4 at `dt / substeps`, and
  a terminated replay is a retained failure.

Preconditions raise `ValueError`/`TypeError`. Postconditions: every trial of
every strategy appears in its tally; draws are independent of the strategy,
order and batching; hold-out seeds differ from the paired seed.
Declared choices (the specification fixes none): percentile bootstrap
intervals, population SD, Wilson interval for failure rates, right-continuous
zero-order-hold noise inside RK4 stages. Non-claims: the MC is a statement about
the model under the declared noise; a failure rate is not a physical
probability; replay is not physical acceptance. NSX-95 comparisons must use this
runner.


## NSX-93 Declared Impedance and Delayed Feedback Layer (#12722)

Modules (all under `src/shared/python/loop_nullspace/`):

- `impedance_spec.py`: `JointImpedance` of `ImpedanceWindow`s,
  `H-DECLARED-JOINT-IMPEDANCE`. Each window is a symmetric PSD stiffness `K`
  [N m/rad] and damping `D` [N m s/rad] over `[t_start, t_end]` with a
  raised-cosine ramp; off-diagonal entries are biarticular coupling;
  overlapping windows add. `noise_scale = 1 + kappa_i K_ii(t)` is the declared
  noise-inflation penalty (`kappa` is an input with no source, a declared
  hypothesis). The impedance is declared, never inferred from net torque (V5).
- `feedback_runtime.py` and `feedback_layer.py`: `FeedbackLayer` is a
  run-scoped feedback law that `replay()` starts per run through
  `begin_run`. The impedance acts on the current error `K e + D de`; the
  `GainSchedule` feedback acts on the delayed error (`DelayedFeedback`,
  whole-step delay, Hermite history, initial state held before the start;
  `0 < delay < max_step` is rejected). The replay reports the layer's torque on
  the feedback line, separate from the allocated torque (R10).
- `minimum_intervention.py`: `minimum_intervention_design` is TVLQR with
  `Q = 0` and terminal weight `C_imp^T W_y C_imp` (`face_only_weights` for the
  face-only case). The gain annihilates `ker(W^(1/2) C Phi)`, so it corrects
  only outcome-relevant deviations; `task_irrelevant_gain_norm` reports the
  residual (1e-15 observed, tested to 1e-10). `joint_space_gains` maps the
  tangent gain to joint coordinates with `Kq = (K_xi - K_eta P^T O) P^T`,
  `Kv = K_eta P^T`; `tangent_velocity_offset` (NSX-84) supplies `(P, O)`.
- `layer_linear.py`: `LayerLinearization` folds the impedance into the
  continuous closed-loop `F - G_u K_imp` before the (zero-order-hold) matrix
  exponential and appends `m` delayed copies of the state for the feedback;
  `layer_variance` reuses NSX-90 `assess_variance` unchanged and puts the
  layer hypotheses on the `conditioning` axis (NSX-81). `frozen_delay_margin`
  and `LayerLinearization.delay_margins` give the first destabilising delay.
  `variance_ratio_record` is `UNAVAILABLE` (reason: co-contraction is not
  identifiable from net torque) unless the impedance is declared.
- `layer_accounting.py`: `account_layer` splits a replay into the allocated,
  impedance, feedback and total lines. Each carries its `FeedbackBudget`
  (peak, energy and absolute-work ratios), an `EffortCost` (`int tau^2 dt`,
  positive and negative joint work) and, for the impedance, the dissipated and
  peak elastic energy. Effort is bookkeeping of the declared model, not a
  physiological cost.
- `replay_campaign.py`: `TorqueNoise.scale` `(n_steps, n_channels)` multiplies
  the draw interval by interval (the noise-inflation penalty); `None` and ones
  are the same trial exactly.

Equations and frames. Tangent state `x = (xi, eta)`, `dq = P xi`,
`dv = P eta + O xi`. Actuated errors `e = S P xi`, `de = S P eta + S O xi`.
Impedance `K_imp = K S P + D S O` (position block), `D S P` (velocity block);
`u = -K_imp dx`. Delayed feedback `u_t = -K_fb,t dx_(t-m)` with
`z_t = (x_t, ..., x_(t-m))`, `P0_aug = T P0 T^T`, `T = [I; ...; I]`. Units: N m,
rad, s; outcomes in the units of their rows.

Tolerances (derived, none tuned). The oscillator oracle `var = S/(2 d k)`
differs from held noise by a sinc factor of order `(omega_n dt)^2 / 12`, so the
test tolerance is `(10 dt)^2 / 6`. The PD delay margin on a double integrator is
`tau_c = atan(kd w_c / kp) / w_c` with `w_c^2 = (a + sqrt(a^2 + 4 b)) / 2`,
`a = (kd/m)^2`, `b = (kp/m)^2`; the discrete margin is tested to +-1.5 dt and
the replay is stable at 0.7 and unstable at 1.3 times it. The Monte Carlo
cross-check uses the SD sampling half-width `Z99 / sqrt(2 (N - 1))` of NSX-91.
The zero-layer negative control is exact (`assert_array_equal`) in replay and
`rtol 1e-13` in the linear chain.

Failed or revised experiments. A threshold of 0.01 times the open-loop variance
for a stiff joint failed (ratio 0.15) and was replaced by the analytic base
variance; the first stationary-variance tolerance was loosened to the observed
`-(omega_n dt)^2/12` bias and then tightened to the derived bound; a Monte
Carlo of the delay margin over 100 steps was too slow (eigenvalues of a
`202`-square companion per step), so the default search is 20 steps.

Reproduce:
`python3 -m pytest tests/unit/loop_nullspace/test_impedance_spec.py
test_feedback_layer.py test_minimum_intervention.py test_layer_linear.py
test_layer_nonlinear.py test_layer_seam.py test_layer_accounting.py -n 0
-o addopts=""`.

Non-claims. Impedance, noise inflation and delay are declared hypotheses; no
stiffness is inferred from net torque and no co-contraction effect is claimed
without the declaration (`UNAVAILABLE`). Burdet 2001 supports selective control
of impedance geometry, not co-contraction. The feedback is uncompensated delayed
state feedback (no predictor). The frozen delay margin is a first-loss
diagnostic, not a time-varying stability proof. The tangent chain is `k = 1`
(NSX-84) in the unit oracles. `H-TIMING-JITTER` is not implemented here.

Engine seam coverage. `tests/integration/cross_engine/test_loop_nullspace_layer_conformance.py`
evaluates the layer from each torque engine's closed-loop sensitivities
(`constrained_acceleration_derivatives`) at the NSX-56 projected states
(frames 0 and 400; tangent dimension 35 of 41 coordinates). MuJoCo
(finite difference) and Drake (autodiff) are compared with the Pinocchio
ANALYTIC reference in the shared reference frame `P_ref`, with declared
diagonal gains `K = 40 N m/rad` and `D = 4 N m s/rad` on the actuated
coordinates built once from `(P_ref, O_ref)`. The acceleration row of the
impedance closed loop `[P^T Dxi P, P^T Deta P] - P^T A S^T K_imp` differs by at
most `sqrt(d_xi^2 + d_eta^2) + d_tau |K_imp|_2`, and the feedback column
`P^T A S^T K_fb` by `d_tau |K_fb|_2`, where the `d_*` are the NSX-98 Track N
bounds of the engine pair (derived, not registered separately). Measured: Drake
`6.4e-6` and `1.9e-6` against bounds `0.026` and `0.32`; MuJoCo `0.014` and `0.025`
against `1.0` and `15`. The gain term itself is about `2.2e5`, so the check is
not vacuous, and a sign-flipped impedance or a stiffness/damping block swap
fails. A frozen chain from each engine's operators runs through
`LayerLinearization` (impedance folded, delayed feedback augmented, frozen delay
margin); the moving-frame connection is shared kinematics and is left out of that
chain, so it shows evaluability, not a variance prediction. Every torque engine
(muscle capability `NONE`) is either compared or declares derivative capability
`NONE` with its reason: Simscape (DV-12718), where the layer is `UNAVAILABLE`.
MyoSuite and OpenSim are muscle-driven (NSX-94). Reproduce, in an environment
with Pinocchio, Drake and MuJoCo:
`python3 -m pytest tests/integration/cross_engine/test_loop_nullspace_layer_conformance.py -q`.


## NSX-95 Consistency Strategy Catalogue and Comparison Campaigns (#12724)

The owner's question is which strategies make a golfer more consistent, under
which disturbances and at what cost. The primary outcome is the face-angle
variance. The catalogue is data; the evaluators *compose* NSX-91/92/93/94/25 and
add no new dynamics. Modules (all under `src/shared/python/loop_nullspace/`):

- `strategy_spec.py`: frozen registry `CATALOGUE` of S1-S12. Each entry declares
  its mechanism, the mechanism ids that must be in force for any effect, a
  representation per model class (`rigid_joint_torque`, `muscle_driven`), its cost
  basis and its evaluator (dotted paths, resolved by `resolve_evaluators`).
  Availability is `IMPLEMENTED`, `NOT_IMPLEMENTED` or `UNAVAILABLE`; the
  constructor refuses an implemented entry without an evaluator, an unimplemented
  entry with one or without a reason, and an entry whose availability disagrees
  with its representations.
- `strategy_arms.py`: `ArmSpec` (a strategy at a declared setting),
  `ComparisonContext` (one swing in up to three representations) and `ArmResult`.
- `strategy_evaluators.py`, `strategy_layer_eval.py`: the adapters.
- `strategy_campaign.py`: `run_comparison` (matched-CHS, matched-effort,
  unconstrained fronts), ranking, failure rate and `variance_budget_table`.
- `strategy_campaign_catalogue.py` and `src/config/nsx_comparison_campaigns.json`:
  named campaigns; ``variability_toy_matched_chs`` is the first (fixture-backed)
  suite; remaining rows are ``deferred`` with explicit reasons. Implemented and
  not-evaluated arms are derived from `CATALOGUE` (`IMPLEMENTED_STRATEGY_IDS`,
  `not_evaluated_strategies()`), never restated; each exported row carries the
  structured `not_evaluated` list. An ``available`` campaign that claims a
  not-evaluated strategy is refused at construction.
- `strategy_catalogue_data.py` and `src/config/nsx_strategy_catalogue.json`: JSON
  mirror of the S1–S12 registry (authoritative source remains `strategy_spec.py`).
- `strategy_stability.py`: `rank_under_priors` (reversals between priors) and
  `heldout_stability` (linear ranking against the NSX-91 paired and hold-out
  Monte Carlo).

Catalogue status.

| Id  | Strategy                    | Status          | Evaluator composed                                   |
| --- | --------------------------- | --------------- | ---------------------------------------------------- |
| S1  | Null-space redistribution   | implemented     | NSX-92 `minimise_face_variance`, M1 channel only     |
| S2  | Co-contraction / impedance  | implemented     | NSX-93 `layer_variance`; NSX-94 co-contraction curve |
| S3  | Distal stabilization        | implemented     | NSX-93 impedance window ending at impact             |
| S4  | Proximal-distal effort      | not implemented | no per-joint effort-share parameterisation           |
| S5  | Grip / hand-split preload   | implemented     | NSX-92, M2 (geometric preload) channel only          |
| S6  | Kinematic redundancy (UCM)  | not implemented | no S6 arm on the NSX-97 `ucm_decompose` split        |
| S7  | Delayed feedback            | implemented     | NSX-93 delayed feedback and frozen delay margin      |
| S8  | Speed-accuracy              | implemented     | NSX-92 `chs_variance_front`                          |
| S9  | Biarticular coupling        | not implemented | no biarticular comparison on the NSX-94 frame        |
| S10 | Shaft-flex phase matching   | unavailable     | rigid club has no shaft flexibility                  |
| S11 | Timing / sequencing         | not implemented | no timing-disturbance variance evaluator            |
| S12 | Address-state consistency   | not implemented | no address-consistency cost model                    |

A not-implemented or unavailable arm returns its reason and no numbers; the
campaign lists it under `not_attempted` and excludes it from the failure rate.
When a campaign omits an implemented strategy, the ranked report says that
the campaign supplied no arm for it. For a strategy without an evaluator,
the campaign export and the omitted row use the first representation whose
status matches the catalogue status. For example, S9 lacks the NSX-94
muscle comparison. A rigid torque model cannot represent S9, but that does
not explain the missing comparison on a muscle model. An arm supplied to
the campaign keeps its own evaluation or exclusion reason.

S10 stays unavailable although a chain shaft model now exists
(`motion_matching/club_shaft_chain.py`, #12686): both catalogue representations
carry a rigid club, and no flexural phase, matching rule or cost is defined for
the chain club.

Declared choices (ambiguities resolved conservatively).

- One mechanism at a time. S1 keeps the signal-dependent noise (M1) and freezes
  the geometric preload at the nominal motion; S5 keeps the preload (M2) with
  additive noise. Effects are attributable and not additive when both channels
  act (that combined arm is the NSX-92 problem itself).
- Ranking basis. Arms are ordered by the face-angle variance ratio to the
  strategy-off baseline of their own representation; S8 cases use the reference
  case's baseline. Absolute variances are reported but not compared across
  representations. An arm whose ratio is not below one cannot win.
- Matched CHS. Clubhead speed is an input of each case. An arm outside
  `chs_rel_tol` of the reference (slower *or* faster, or of unknown speed) is
  excluded with `SPEED_MISMATCH`; the speed-for-consistency trade belongs to the
  unconstrained fronts. Matched effort adds a common cap *within one effort
  basis* (allocated torque, expected layer torque, muscle activation are separate
  lines, R10); an arm over the cap is excluded, never relaxed.
- Negative controls. A flat NSX-92 objective, a zero impedance, a zero feedback
  gain, a missing preload for S5 or a curve with no declared mechanism returns
  `NO_MECHANISM` with ratio exactly one and effect zero.
- Co-contraction baseline is the lowest level of the NSX-94 sweep (the least
  co-contraction that still produces the net torque), not zero co-contraction.
- Delay verdict. A feedback arm is `UNSTABLE` (a failure) when the frozen delay
  margin of any step is at or below the declared delay.
- Expected layer effort is `sum_t dt tr(G_t P_t G_t^T)` of the declared torque
  `u = -G z`; it is an accounting of the declared model, not a physiological cost.
- Priors are whole contexts. A reversal is a pair strictly ordered one way in one
  prior and the other way in another. Hold-out status is `CONFIRMED` only when the
  hold-out SD difference reproduces the order with an interval excluding zero,
  `REVERSED` when it contradicts it the same way, else `INCONCLUSIVE`.
- Stability fails closed on coverage. An arm ranked under some priors only is
  listed in `membership_changes`, and a prior set is `stable` only when every
  prior ranks the same two or more arms without a reversal; a ranking that
  carries no prior at all is not `stable` either, because "every prior" over
  nothing is vacuous. A ranked arm with no
  Monte Carlo strategy is listed in `unchecked`; the served hold-out status is
  then `incomplete` (or `unstable` when a checked pair is not confirmed), never
  `stable`. The same holds when no pair was checked.
  The served section also checks the hold-out against the ranking it is served
  with: a pair no prior ranks in that order, a ranked pair left out, or a ranked
  arm the check never mentions is named in `reason` and is never `stable`.
- Prior-independent arms. The S8 `speed_cases` carry their own noise model, so an
  S8 arm never sees an alternative prior. It is listed in `prior_independent`
  with the reason, a pair that contains it is never a reversal (`PriorRanking`
  refuses one), and a ranking that includes it is not `stable`, because that arm
  was not tested. No per-prior speed cases are invented.
- Uncertainty in the served body. Each hold-out pair carries `paired_sd_diff_ci`
  and `holdout_sd_diff_ci` (percentile bootstrap) and each arm its Wilson
  interval in `failure_rate_cis`, all at `ci_level`. An interval that was not
  supplied is `null`. A non-finite or reversed interval, one that misses its
  estimate, or one that contradicts the pair's verdict raises `ValueError`.
- Variance budget. `variance_budget_by_prior` gives, per prior, the shares of the
  face-angle variance of every arm by input class (they sum to one within 1e-9).
  An arm without a budget (not evaluated, or S8, whose front reports the total
  variance only) has `fractions: null` and a `reason`.

Fixtures used in the tests (invented demonstrations, none a golfer measurement):
the NSX-92 pendulum for S1/S5/S8, the NSX-93 double integrator for S2/S3/S7 and
the NSX-94 antagonist pair for co-contraction. Observed results of those
fixtures are not claims about golfers; a late impedance window helped less than
full-horizon stiffness and needed *more* expected effort, because early
regulation keeps the feedback torque small.

Non-claims. Rankings are conditional on the declared priors, mechanisms and the
linear tangent model at the nominal motion; they compare mechanisms inside a
model, not golfers, and are not coaching advice until externally validated. The
ledger records software correctness only; scientific qualification stays in the
design-manual governance pathway.

## NSX-98 Sensitivity and Variance Conformance (#12727)

`tests/integration/cross_engine/test_loop_nullspace_derivative_conformance.py`
extends the NSX-56 harness from the snapshot arrays to the derivatives of the
rigid closed-loop solve. The registry check is
`closed_loop_derivative_conformance` in
`tests/integration/cross_engine/divergence_registry.yaml` (40 rows: four engine
pairs against the Pinocchio ANALYTIC reference, ten metrics each).

* **Track N** compares `d a/d tau`, `d a/d xi`, `d a/d eta` and the three
  `d lambda` blocks as basis-independent operators (`D P^T` for state blocks) in
  the Pinocchio coordinate order, at the NSX-56 projected states (frames 0 and
  400), one seeded actuated load and one closure tangent space. Issue #12727 names
  the same blocks `A(t)` and `B(t)`: the state map is `[d a/d xi | d a/d eta]`
  (with the kinematic `d xi/dt = eta` row in
  `loop_nullspace_derivative_support.full_state_matrix`) and the load map is
  `d a/d tau`. The impact Jacobian `C_imp` (NSX-83) is engine-free and is
  **not** a cross-engine divergence row here.
* **Track S** (scientific comparison, not a measured noise level) compares the
  first-order covariance maps the sensitivities induce under a *declared* unit
  isotropic noise: `acc_load_variance = A S A^T`, `acc_state_variance = D_xi
  D_xi^T + D_eta D_eta^T` and the two reaction analogues. Face-angle kernels and
  minimum-variance allocations (NSX-89 to NSX-92) are not in this stack, so they
  are **not** compared here.
* **Tolerances are derived, then registered.** Load blocks: `kkt_bound` with a
  zero right-hand side times `sqrt(nv)`. State blocks of a finite-difference
  engine (MuJoCo, MyoSuite, OpenSim): the Track N differences propagated with
  `kkt_bound`, divided by the step, times `sqrt(k)` (NSX-88). State blocks of an
  exact engine (Drake): the spread of the engine-free NSX-84 finite-difference
  reference under step x0.5 and x2 (NSX-86). Covariances: `d (2|B| + d)`. The
  registry value is the larger bound over the two frames rounded up to two
  significant digits; a test requires every registered value to cover the
  per-run derived bound, and another that the measured difference stays inside it.
* **Capability matrix.** Pinocchio ANALYTIC and Drake AUTODIFF are `FULL`;
  MuJoCo, MyoSuite and OpenSim are `PARTIAL` (finite difference). Simscape has no
  native adapter and is declared `NONE` in `default_registry()` with its reason.
* **Planted errors fail.** A sign flip, a swap of the force and torque halves of
  the grip wrench, a two-name coordinate swap and a 0.1 percent load-block error
  are each caught. Derivatives whose scheme marks soft stepping
  (`mjd_transition`, `solref`, `solimp`) are refused: soft and hard dynamics are
  never mixed.
* **Measured versus bound** (scaled, worst of the two frames; the registered
  value is the bound). All measurements are inside their bounds; no divergence
  is registered. Load blocks: measured 2e-11 or better against bounds near 1e-9
  (`d a`) and 6e-7 (`d lambda`). State blocks, finite-difference engines:
  measured up to 7e-3 (`d a/d eta`, OpenSim, frame 0) against bounds up to 0.7
  (`d lambda/d eta` up to 1.8): the propagated bound is sound but loose by two
  to four orders for the state blocks. Drake: measured 7.5e-11 or better against
  resolution-limited bounds from below 1e-9 up to 3.4e-4.
* **Non-claims.** The MyoSuite rows inherit the MuJoCo derivation (the adapter
  drives the same routine) and were not measured on the authoring host, where
  the installed `myosuite` exposes no supported runtime layout (#12635); the
  `requires_myosuite` test enforces the per-run bound wherever it loads. The
  variance rows use declared, not measured, noise. Numerical conformance is not
  physical validation.
Anthro ensemble report (NSX-61 acceptance;
`tests/integration/test_loop_nullspace_anthro_ensemble.py`, `slow`). Members are
rebuilt with the NSX-60 foot-contact rows (`foot_contact_tol_m = 0`), decomposed,
given the unchanged `H-TORQUE-CAPACITY` prior and Coulomb cones, and enveloped
(35 joint torques and the six closure-wrench components, 41 quantities) with
`static_envelopes`; the nominal trajectory is member 0. Sampling is the declared
`H-KINEMATIC-ENSEMBLE-PRIOR` with seed 12586; the host is a shared 4-core, so
the sample is modest: three windows of three consecutive record frames (0 to 2,
150 to 152, 300 to 302), 12 samples each, at `sigma_q = 0.001` (1 mm, 1 mrad).

- Admission: all 36 samples are admitted (none rejected) at both sigmas.
- The hypothesis perturbs the root too, so a sample can lift a foot or leave
  fewer than three contacts. The root rows cannot then be balanced (the
  acceleration is held at its nominal value) and `decompose` refuses the sample,
  which is counted, not repaired. At `sigma_q = 0.001` the refused counts are 7,
  8 and 4 of 12 (19 of 36), leaving 5, 4 and 8 enveloped members. At the
  kinematic default `sigma_q = 0.02` only 3 of 12 samples in window 0 can be
  balanced, which is why the envelope report uses the smaller sigma.
- Union (interval hull, nominal included): the median width over the nominal
  width is 1.0008, 1.0005 and 1.0008 per window (maximum 1.016, 1.486 and
  1.026): a kinematic perturbation this small widens the envelope by well under
  1 percent for the typical quantity and by up to 49 percent for the worst cell.
  The union contains every member interval in every cell (asserted).
- Intersection: empty in 15 of 123 (frame, quantity) cells in windows 0 and 150
  (members with disjoint intervals; elsewhere the median width over nominal is
  0.9994 and 0.9992, minimum 0.14 and 0.81). In window 300 three member frames
  are INFEASIBLE under the capacity prior (the perturbation pushes the recorded
  effort outside it), so the intersection is empty in all 123 cells there; the
  union skips those members.
- Sign classes: members disagree on the sign class in 4 of 123 cells (3 frames)
  in window 0, none in window 150 and 9 cells (3 frames) in window 300; no decided
  nominal sign becomes INDETERMINATE in the union in any window (0 cells, 0
  frames). In total 13 cells in 6 of the 9 frames change class across members.
  An infeasible member frame has no class and is reported separately.
- Non-claims: the sampling distribution is a declared hypothesis, not measured
  uncertainty; the hull is not a confidence set; three short windows do not
  characterise the swing; the capacity prior is ASSUMED and unchanged.

## NSX-62 Inertial Parameter Ensemble (#12587)

`parameter_ensemble.py` propagates the inertial parameters that the data do not
identify, using the MOSAIC pseudo-inertia algebra (`estimation.mosaic.inertial`)
rather than a learner. Model: `Y(q, v, a) pi = tau`, `pi` the ten parameters per
body (Pinocchio layout `m, h, Ixx, Ixy, Iyy, Ixz, Iyz, Izz` about the joint
origin; the MOSAIC LMI layout swaps `Iyy` and `Ixz`, converted by
`swap_inertia_layout`).

- Identification. The unactuated root rows of `Y`, stacked over the window
  (`stacked_unactuated_regressor`; checked against `M a + h` of every snapshot),
  contain no unknown input once the ground reaction and the club wrench are
  observed, so their row space is what the window identifies. Columns are scaled
  by `(m, m r, m r^2)` (`r` the nominal radius of gyration about the joint
  origin). The rank is `min(SVD rank, column-pivoted QR rank)` at relative
  tolerance `1e-8`; the QR pivots are the surviving base columns. An
  identification claim holds only for combinations in this row space.
- Sampled parameters. Bodies with positive mass other than the club carrier
  (which holds the hand solids and the club, known from the specification) are
  sampled; massless bodies and the carrier stay fixed but remain in `Y pi`.
- Sampling (`H-INERTIAL-PARAMETER-ENSEMBLE-PRIOR`). Per body
  `J' = J^(1/2) (I + Delta) J^(1/2)`, `Delta` Gaussian with entries of standard
  deviation `sigma_rel`, orthogonally projected in the `Delta` metric onto the
  parameter changes `D N z` (`N` the null basis of the scaled stacked
  regressor), so the identified combinations are fixed by construction and the
  whitening keeps thin bodies inside the cone for small `sigma_rel`. A draw whose
  sampled bodies are not all positive semidefinite is rejected and counted
  (`pseudo_inertia_not_psd`, with the offending bodies); it is never projected
  onto the cone, because that would move the identified combinations.
- Envelopes. Each accepted sample is written to the model, its snapshots,
  decomposition, feasible sets (NSX-60 foot contacts, unchanged
  `H-TORQUE-CAPACITY`, Coulomb cones) and `static_envelopes` are rebuilt at the
  same `(q, v, a)`, and the union uses `envelope_union_intersection` of NSX-61.
  Sensitivity per quantity: union width over nominal width, largest bound shift
  (absolute and relative to the nominal width), sign-class disagreement and
  decided signs lost in the union. A sample whose root rows cannot be balanced is
  counted as refused, never repaired.

Anthro report (`tests/integration/test_loop_nullspace_anthro_parameter_ensemble.py`,
`slow`; seed 12587, `sigma_rel = 0.05`, 10 samples per window, three windows of
three consecutive record frames 0 to 2, 150 to 152 and 300 to 302, 41
quantities: 35 joint torques and the six closure-wrench components). Set
`LOOP_NULLSPACE_PARAMETER_ENSEMBLE_JSON` to write the record.

- Identification: 18 stacked root rows give rank 18 (SVD and QR agree) on 220
  sampled parameters (22 bodies), so 202 directions are unidentified. The rank
  is limited by the three-frame window; a longer window identifies more.
- Samples: 10 of 10 requested lie inside the LMI in every window, none refused as
  unbalanced, no nominal or member frame infeasible under the capacity prior. At
  `sigma_rel = 0.5` (no envelopes) 0 of 100 draws per window are inside the LMI,
  all counted as `pseudo_inertia_not_psd`.
- Identified combinations: the largest change of any scaled identified
  combination is `9.1e-17`, and the largest change of any unactuated row of
  `M a + h` is `4.5e-13 N m`, over all samples.
- Sensitivity: the actuated rows of `M a + h` change by up to 0.78, 0.67 and
  0.76 N m. The median over quantities of the union width over the nominal width
  is 1.0008, 1.0018 and 1.0014; over the 36 quantities with a nonzero nominal
  width the maximum is 1.010, 1.034 and 1.019, the largest relative bound shift
  1.4 to 2.0 percent of the nominal width and the largest absolute bound shift
  0.78, 0.97 and 2.27 (N m, or N for the closure force). No sign class differs
  between members and no decided nominal sign is lost in the union.

Non-claims: no subject-specific inertia; the sampling law is a declared
hypothesis, not a population or measurement distribution; identification is
conditional on the observed ground reaction and club wrench (the fixture's
reaction is a simulation, not a force plate); the hull is not a confidence set;
three short windows do not characterise the swing; the capacity prior is ASSUMED
and unchanged. Bi-level inertia learning is out of scope.


## NSX-99 Sensitivity Stage and Report Schema Version 2 (#12728)

`facade.analyze` gains a `sensitivity` stage (progress 99.5, after the envelope
and allocation stages). It runs only when `AnalysisOptions.disturbance_spec`
is declared; without it the report is the unchanged version 1 report. One
computation path serves both UIs: the PyQt tabs and the React panel draw the
plot model built from the report and compute nothing themselves.

Options (all additive; `mechanisms`, `strategy_set` and `outcome_priority`
without a `disturbance_spec` are refused):

| Field              | Meaning                                                          | Default            |
| ------------------ | ---------------------------------------------------------------- | ------------------ |
| `disturbance_spec` | One or more NSX-82 `DisturbanceSpec` (spectral-density covariance) | none (stage off)   |
| `mechanisms`       | Declared mechanism ids (M1 signal-dependent noise, M2, M3)       | empty              |
| `strategy_set`     | NSX-95 catalogue ids to compare                                  | all twelve         |
| `outcome_priority` | Ordered outcome names; the first is the primary outcome          | `face_angle` first |

M1 must be declared exactly when a disturbance carries a signal law; a
disagreement is a `ValueError`, because silently adding or dropping M1 would
change the evidence typing of every variance. The priority is an order, not a
set of weights: nothing is blended across outcomes.

Engine seam. The linearised variance model (dynamics, outcome rows, input
classes, optional strategy contexts and Monte Carlo evidence) cannot be built
from the snapshots alone, so `EngineContext.sensitivity_provider` maps a
`SensitivityRequest` to `SensitivityInputs`. An engine without a provider that
is asked for the stage refuses with a `ValueError`; no number is invented.

Report schema 2.0.0 (`schemas/loop-nullspace-report-v2.json`, version 1 stays
valid and unchanged) adds three nullable sections.

- `sensitivity`: status, options, `cache_identity`, the primary outcome, the
  kernel `inputs[t]` as a quantity, the face-dispersion standard deviation
  (linear, per strategy arm, and paired Monte Carlo checks), the linear-validity
  verdict, the nonlinearity gate numbers and the non-claims.
- `variance_budget`: parts, shares and per-step parts of the primary outcome
  variance by input class. Parts, shares and per-step parts inherit the
  evidence axes of the variance they decompose; shares are `UNAVAILABLE` with a
  reason when the total is not positive.
- `strategies`: the NSX-95 ranked comparison. A strategy with no implemented
  evaluator is listed in `not_attempted` with its catalogue reason and carries
  no numbers.

Every quantity has the six evidence axes of `QuantityRecord` and, when present,
the orthogonal `conditioning` axis (noise-model hypotheses). `quantity_dict`
writes `conditioning` only when non-empty, so version 1 reports are byte
identical.

Display gating. `report_decisions` asks `display_decision` (ADR-0054 D7
Option A) for every sensitivity quantity: kernel, budget parts, each admitted
arm ratio, the linear and per-arm standard deviations and each Monte Carlo
standard deviation. `plot_model_sensitivity` has no gate of its own: a number
is drawn only when its decision admits it. A `FAMILY_DEPENDENT` quantity with
an unverified or unknown hypothesis is `WITHHOLD`. A `FAMILY_DEPENDENT`
quantity is drawn only with a family band; the report carries none for these
quantities (one allocation is not a band), so the panel states that reason.

Plot model version 2.0.0 adds `sensitivity` with four panels: `kernel_heatmap`
(joint by time, band-first), `variance_budget`, `strategy_pareto` (fronts and
the winner are restricted to shown points) and `face_dispersion`. The shared
golden for both UIs is
`tests/fixtures/loop_nullspace/goldens/report_v2_variability.json` (keys
`fixture`, `report`, `plot_model`); regenerate with
`python3 -m tests.unit.loop_nullspace.variability_golden --write`.

Cache identity. `cache_identity` is the SHA-256 of a canonical encoding of the
options (every covariance entry, gain, bound, mechanism, strategy and priority),
the variance problem and declaration, the gate, comparison and arm settings,
context labels and the provider's `provenance`. The service cache key adds the
full `sensitivity` options, so a changed assumption is a miss. Limit, stated:
a context's bulky payload (feasible sets, muscle models) is identified by the
provider's `provenance`, not hashed, and a callable by its qualified name.

Non-claims: the fixture provider is a pendulum test plant with invented
amplitudes, not a golfer measurement; linear variance is conditioned on the
declared noise hypotheses, which stay unvalidated; a ranking is a ranking
under the declared assumptions, not a prediction of any golfer's best
strategy.

## NSX-100 Variability & Consistency Views (#12729)

Both UIs render the `sensitivity` panels of plot model 2.0.0 and build the
sensitivity request from one backend catalogue.

Catalogue. `sensitivity_options.option_catalogue()` (served by
`GET /analysis/loop-nullspace/sensitivity-options`) lists the injection
stages and spectra of `DisturbanceSpec`, the mechanism ids with their notes, the
strategy catalogue entries with availability and reason, the outcomes this stage
ranks (`face_angle`, default priority first), and the engines of the derivative
capability registry with `available` and the registry reason. The UIs offer
exactly these values and `variability_request` / `variabilityRequest.ts` refuse
any other id. Channel names are free text because they are model joint names.

Request. The controls produce the `SensitivityOptions` JSON of the NSX-40
service: one disturbance with a diagonal covariance (the typed variances, no
derived value), `mechanisms`, `strategy_set` (`null` when every strategy is
chosen) and `outcome_priority` (an order, not weights). The signal-dependent
mechanism must agree with a signal law, which the controls cannot declare, so the
service refuses that combination and the refusal is shown.

Display. Zero math: decision labels, `UNVALIDATED` badges and hypothesis chips
are the payload's text; a withheld point or standard deviation keeps its reason
and no number; a stage that did not run reads `UNAVAILABLE:` plus its reason in
the status and every panel. A 1.0.0 model has no `sensitivity` and reads "not
requested". `asPlotModel` accepts 1.0.0, and 2.0.0 only with its panels.

Parity evidence. `tests/fixtures/loop_nullspace/goldens/variability_view_text.json`
lists every string both UIs must show for the shared golden and for a
capability-limited (Simscape) model; the PyQt test and the Vitest test each
assert every string is on screen. Regenerate with
`python3 -m tests.unit.loop_nullspace.variability_view_text --write`.

Non-claims: the views add no validation; amplitudes remain declared hypotheses.

