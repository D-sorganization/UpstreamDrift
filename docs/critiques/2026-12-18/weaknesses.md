# Fleet Critic Weakness Catalog — 2026-12-18

Scope: slices merged between 2026-11-20 and 2026-12-18 that make or gate a
physical claim — the feedback-tracked kinetic match and its closure-residual
check (#15685, #16909), the PD-feedback-opposition audit (#15493, #16836),
the per-rollout shaft-flex player metrics (#15824, #16841), the OpenSim
ground-reaction estimate and its design-manual section (#15776, #16804) and
the trunk and shoulder-girdle mass audit (#15279, #16806). All locations are
at `main` commit `f7fe6018a5`.

## Weakness: A Kinetic Match Is "Plausible" at Any Closure Drift

### Summary of Concern

AGENTS.md makes `feedback_tracked_dynamics` the source of forces for a best
match. Its receipt records `closure_residual_m`, and #16909 now fails closed
when that value is missing, boolean, non-finite or negative. No magnitude
bound exists. A finite drift of any size, such as 5 cm between the hands and
the grip, still gives `verdict: "plausible"`. The value is also not a closure
residual in the usual sense. It is the pose error that the integrator removed
by projecting onto the closure manifold at the end of each step.

### Location

- **File/Document:** `src/shared/python/motion_matching/kinetic_match.py`
- **Section:** `_closure_residual_reason` (lines 570–581) and
  `feedback_tracked_kinetic_match` (lines 647–666)
- **Claim or Equation:** `closure = tracked.provenance.get("max_pose_drift_m")`;
  the verdict reads `"implausible" if reasons else "plausible"`. The only
  closure reasons are type, finiteness and sign.
- **Source of the value:** `same_input/integrator.py:124–125` ("the closure
  pose residual each step left before its projection; it measures what the
  projection removed") and `:203` ("The closure is projected once at the end
  of each step").

### Nature of the Issue

- [x] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [x] Empirical insufficiency
- [x] Terminological ambiguity
- [ ] Literature conflict

### Why This Is a Problem

The projection is kinematic. It moves `q` (and, through the closure
Jacobian, `v`) back onto the constraint without applying a force or an
impulse. Every metre it removes is motion that the recorded efforts did not
produce. When the drift is large, the shown trajectory is a blend of dynamics
and per-step kinematic correction. The efforts, which are the kinetic match's
whole product, then do not reproduce the motion they are reported with. That
is the replay-versus-dynamics distinction AGENTS.md calls protected. A
reviewer will ask what drift the "plausible" label tolerates. The code
answers: any drift.

The field name makes this worse. `closure_residual_m` reads as "how open the
loop is in the shown motion", which is near the projection tolerance by
construction. What the field actually holds is "how much the projection had
to correct". The model-card settings use the same key as "Fit error"
(`native_viewer_export/model_card_settings.json:11,21`), a third meaning.

### Evidence / References

- Inline read of `kinetic_match.py:570–581,645–666`.
- `same_input/integrator.py:120–136,182–239`.
- Projection or stabilisation methods for differential-algebraic equations
  (DAEs) trade constraint drift for an energy or momentum error that is not
  modelled: Ascher, Chin & Reich, "Stabilization of DAEs and invariant
  manifolds", *Numer. Math.* 67 (1994) 131–149. Baumgarte, "Stabilization of
  constraints and integrals of motion in dynamical systems", *Comput. Methods
  Appl. Mech. Eng.* 1 (1972) 1–16.

### Severity

- [ ] Low (clarification needed)
- [ ] Medium (argument tightening required)
- [x] High (core claim at risk)

### Suggested Remedies

- Add a failing test first: a tracked bundle with `max_pose_drift_m = 0.05`
  must give `implausible`.
- Add a `KineticMatchSettings.max_closure_drift_m` limit and state its basis.
  The basis could be the grip pad compliance or the closure tolerance the
  kinematic fit already uses (`closure_tolerance_m`).
- Report the energy or momentum that the projection changed per step, not
  only the position it removed. A force that is not modelled shows up there
  first.
- Rename the receipt field to `projection_drift_max_m`, or document
  `closure_residual_m` as "pre-projection drift" in the receipt schema and the
  model card.

## Weakness: Kinetic-Match Tracking Checks Skip Pelvis Orientation

### Summary of Concern

Both tracking checks split the error into "joint" (columns `6:`) and
"pelvis" (columns `:3`, translation only). Columns `3:6` are the root
rotations `HipInputX/Y/Z` (`same_input/integrator.py:44–51`), and they are
not scored anywhere. A tracked run can rotate the pelvis well away from the
target and still pass the bands. All remaining coordinates also share a
single 0.20 rad band (`tracking_joint_limit_rad`) and a single torque limit.

### Location

- **File/Document:** `src/shared/python/motion_matching/kinetic_match.py`
- **Section:** `_fit_window` (lines 496–497) and `_tracking_receipt`
  (lines 530–535). Defaults are at lines 138–139.
- **Claim or Equation:** `joint = ... error[:, 6:]`;
  `pelvis = np.linalg.norm(error[:, :3], axis=1)`

### Nature of the Issue

- [x] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [x] Empirical insufficiency
- [ ] Terminological ambiguity
- [ ] Literature conflict

### Why This Is a Problem

In the golf swing, pelvis rotation is the proximal segment of the kinematic
sequence. An error there propagates to every distal segment's global
orientation, and so to the clubhead, even when every relative joint angle
tracks well. The receipt's "within bands" therefore does not show that the
global motion matches. A uniform 0.20 rad (11.5°) band is also loose for the
lead wrist at impact, where a few degrees change face angle by an amount a
launch monitor resolves. The same band covers any passive shaft coordinates
in the spec, whose deflection is not a tracking target. The tests in
`tests/unit/motion_matching/*kinetic_match*` never reference
`HipInput*` or the `3:6` slice.

### Evidence / References

- Inline read of `kinetic_match.py:475–567`.
- Kinematic sequence and proximal-to-distal sequencing: Putnam, "Sequential
  motions of body segments in striking and throwing skills", *J. Biomech.*
  26 Suppl. 1 (1993) 125–135.

### Severity

- [ ] Low (clarification needed)
- [x] Medium (argument tightening required)
- [ ] High (core claim at risk)

### Suggested Remedies

- Add a failing test first: a tracked run with a 0.3 rad `HipInputZ` error
  and perfect joint tracking must fail the bands.
- Score root orientation as a geodesic angle with its own band.
- Give per-joint (or per-group) bands, with the wrist and forearm tighter
  near impact. Exclude passive coordinates from the joint band and report
  them separately.

## Weakness: The Feedback-Opposition Ratio Is Large by Construction in Closed Loop

### Summary of Concern

`audit_feedback_opposition` infers `delta_tau_ff` as
`tau_cmd - tau_ff_ref - tau_fb`. It reports the cancellation ratio
`c = -∫ tau_fb · delta_tau_ff / ∫ delta_tau_ff²` and indicates a reference
shift when **any** active joint reaches `c ≥ 0.5`. In a stable closed loop,
the PD term reacts to the tracking error that `delta_tau_ff` itself creates.
So `c > 0` is the normal case, and its size depends mainly on loop gain,
not on whether the feedforward is wrong.

### Location

- **File/Document:** `src/shared/python/optimization/feedback_opposition_audit.py`
- **Section:** module docstring (lines 14–24), defaults (lines 49–52),
  `reference_shift_indicated` (lines 113–116), decomposition (lines 162–171)

### Nature of the Issue

- [x] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [x] Empirical insufficiency
- [ ] Terminological ambiguity
- [ ] Literature conflict

### Why This Is a Problem

Take one joint with plant stiffness `k` and PD stiffness `Kp`, under a slow
feedforward perturbation `d`. The steady error is `d / (k + Kp)`, the
feedback is `-Kp·d / (k + Kp)`, and `c = Kp / (k + Kp)`. Any `Kp ≥ k` gives
`c ≥ 0.5` whatever `d` is. A control theorist will say that the indicator
measures the gain ratio, not "feedback fighting a bad feedforward". The audit
then admits `delta_q_ref` for almost any stiff tracker.

Three further problems make it easier to trip:

- The rule ORs over every joint. A 52-DOF bundle has many chances to cross.
- The activity floor is an absolute `1e-9` N m. It is not scaled to the
  torque magnitude or to the bundle's storage precision. If the bundle stores
  float32 values, rounding residual alone makes a joint active with a random
  `c`.
- The opposing-sample fraction is an unweighted sample mean, while `c` is
  time-weighted. On a non-uniform grid the two disagree.

The residual also absorbs any mismatch between the recorded and the applied
`q_rollout`, such as a one-sample lag or a saturated step. That mismatch is
anti-correlated with the computed feedback by construction.

### Evidence / References

- Inline read of `feedback_opposition_audit.py:144–184`.
- Disturbance rejection and the sensitivity function `S = 1/(1+L)`: Åström &
  Murray, *Feedback Systems*, 2nd ed. (2021), chs. 11–12. The fraction of a
  low-frequency disturbance cancelled by feedback is `1 - |S|`, which depends
  on the loop gain `L`.

### Severity

- [ ] Low (clarification needed)
- [x] Medium (argument tightening required)
- [ ] High (core claim at risk)

### Suggested Remedies

- Add a null test first: a correct feedforward with zero-mean noise injected
  as `delta_tau_ff`, under the shipped gains, must not indicate a shift. If it
  does, the threshold is a gain artefact.
- Compare `c` with the closed-loop baseline `Kp/(k_eff + Kp)` for each joint,
  or use the open-loop vs closed-loop sensitivity that Slice 3 names, rather
  than a fixed 0.5.
- Make the floor relative to `rms(tau_cmd)` and the bundle dtype. Require
  more than one joint, or correct for the number of joints tested.
- Record whether `q_rollout` is the pre-step or post-step state the
  controller saw.

## Weakness: Shaft-Flex Player Metrics Search Past Impact and Leave the Work Point Undeclared

### Summary of Concern

`compute_player_metrics` takes the peak elastic power and the "first"
loading-to-unloading crossing over the **whole** rollout. Neither search is
restricted to the downswing before `impact_time_s`. The net hand work
`∫(F·v + M·ω) dt` is documented as frame-invariant "when both share that
frame". Power is invariant only when `M` is taken about the point whose
velocity is `v`. The sign of the wrench (hand on club, or club on hand) is
not declared either.

### Location

- **File/Document:** `src/shared/python/analysis/shaft_flex_player_metrics.py`
- **Section:** module docstring (lines 10–22), `_peak_release`
  (lines 167–174), `_unloading_crossing` (lines 177–189), `_net_work`
  (lines 192–194)

### Nature of the Issue

- [x] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [ ] Empirical insufficiency
- [x] Terminological ambiguity
- [ ] Literature conflict

### Why This Is a Problem

A rollout that runs past impact has a free shaft oscillation after the ball
leaves. Its unloading peaks can exceed those of the downswing, so
`t_peak_elastic_power_s` can land after impact. The shaft also loads and
unloads more than once before impact: in transition, mid-downswing, and the
late "kick" that the metric is named for. The *first* crossing is usually the
early one. A biomechanist reading "unloading sign change" will assume the
release kick and draw the wrong conclusion about timing.

The counterfactual comparisons in WP-3 (ZTCF, torque removal, rigid shaft)
are differences in these metrics. Each rollout can pick a different
oscillation cycle, so the differences can be artefacts of which peak was
found. For the work term, a wrench reduced at the grip butt combined with the
twist of the hand centre is not a power. The error is `M` × (lever × ω) and
is not small at 40 rad/s. It also leaves the sign of `net_hand_work_j`
undefined.

### Evidence / References

- Inline read of `shaft_flex_player_metrics.py:167–194`.
- Shaft flex contributes a small fraction of clubhead speed, and its timing,
  not its peak, carries the effect: MacKenzie & Sprigings, "Understanding the
  role of shaft stiffness in the golf swing", *Proc. IMechE Part P* 223
  (2009) 13–19.
- Screw theory: the reciprocal product of a wrench and a twist is a power
  only when both are referred to the same point. Featherstone, *Rigid Body
  Dynamics Algorithms* (2008), §2.

### Severity

- [ ] Low (clarification needed)
- [x] Medium (argument tightening required)
- [ ] High (core claim at risk)

### Suggested Remedies

- Add a failing test first: a power series with a larger post-impact peak
  must still return the pre-impact peak and crossing.
- Restrict both searches to `[t0, impact_time_s]` and choose the *last*
  loading-to-unloading crossing before impact, or report every crossing.
- Declare the reference point of `hand_wrench_6d` and `hand_twist_6d` and
  the wrench sign in the bundle schema, and reject a bundle without them.

## Weakness: Ground-Reaction Chapter Cites the Wrong Frame and Mixes Units in Its Guard

### Summary of Concern

Chapter 10's new "Kinematic Estimate" section says: "At the largest accepted
temporal weight the two-point frame above still returns 649.99 / 150.01 N."
The frame above is the ±0.2 m lever of
`test_default_wrench_equality_scale_achieves_near_zero_residual`, whose
exact split the table gives as 525 / 275 N. The 650 / 150 N figure comes
from `_lever_frame`, a different ±0.1 m frame. The preservation guard also
compares `‖Aλ − w‖` with `1e-4 · ‖w‖`, where `w` stacks N m and N entries.

### Location

- **File/Document:** `manuals/upstreamdrift/chapters/10-ground-reaction.qmd`
  lines 95–121
- **Code:** `src/engines/physics_engines/opensim/python/musculoskeletal_grf.py`
  lines 54 and 274–281
- **Tests:** `tests/unit/engines/opensim/test_musculoskeletal_swing.py`
  lines 220–247 and 353–371

### Nature of the Issue

- [ ] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [x] Empirical insufficiency
- [x] Terminological ambiguity
- [ ] Literature conflict

### Why This Is a Problem

The first point is a reproducibility error in the governed design manual. A
reader who runs the cited frame gets a different number from the one
printed.

The second point is substantive. Because one norm mixes units, the guard's
tolerance on the moment depends on the length unit and on how large the
force entries are. At 800 N it allows about 0.08 in mixed units, about 0.1 mm
of centre-of-pressure shift. That is fine, but it is not stated.

More important, every test frame is statically determinate: two points with
one force and one moment equation. "Exact net-wrench preservation" and "the
distribution matches the exact split" are shown only where a unique split
exists. On the real model, with heel and ball points on both feet and
friction-pyramid tangents, the problem is indeterminate. There, `ridge` and
`temporal_weight` choose the lead/trail split and so the leg-muscle forces.
The chapter's Limitations paragraph says so, but no test or table measures
how much the split moves across the accepted range of either weight.

### Evidence / References

- Inline read of the cited test frames (`jac[0, 1, 3] = 0.2` against `0.1`).
- Indeterminacy of foot-ground force sharing under kinematics alone:
  Karatsidis et al., "Estimation of ground reaction forces and moments during
  gait using only inertial motion capture", *Sensors* 17 (2017) 75. Ren,
  Jones & Howard, "Whole body inverse dynamics over a complete gait cycle
  based only on measured kinematics", *J. Biomech.* 41 (2008) 2750–2759.

### Severity

- [x] Low (clarification needed)
- [ ] Medium (argument tightening required)
- [ ] High (core claim at risk)

### Suggested Remedies

- Correct line 121 so it names the ±0.1 m frame, or rerun it on the ±0.2 m
  frame and print that result.
- Weight the wrench rows by a characteristic length, for example foot length,
  so the guard compares like with like, and state the weight.
- Add a four-point, two-foot frame and tabulate the lead/trail vertical split
  across the accepted ridge and temporal range. Report it as the
  indeterminacy band that downstream muscle forces inherit.

## Weakness: The Trunk-Girdle Mass Audit Checks the Table Against Itself

### Summary of Concern

The audit compares a composed spec's trunk and clavicle solids with the de
Leva lower + middle + upper trunk masses for the same stature and mass, with
a `1e-6` kg tolerance. The builder derives those solids from the same de Leva
table, so a pass shows internal bookkeeping consistency. It does not show
anatomical correctness. The premise that de Leva's upper trunk "already
contains the shoulder girdle" is asserted in the module docstring without a
citation to the segment-boundary definitions.

### Location

- **File/Document:** `src/shared/python/motion_matching/trunk_mass_audit.py`
- **Section:** module docstring (lines 1–13), `ANATOMICAL_SOLIDS`
  (lines 29–31), `audit_trunk_girdle_mass` (lines 176–190)

### Nature of the Issue

- [ ] Logical gap
- [x] Unstated assumption
- [ ] Overgeneralization
- [x] Empirical insufficiency
- [ ] Terminological ambiguity
- [x] Literature conflict

### Why This Is a Problem

de Leva (1996) adjusted Zatsiorsky–Seluyanov's gamma-scanner data to joint
centre endpoints. Whether the scapulae and clavicles fall wholly inside the
upper trunk (CERV–XYPH) or partly inside the upper arm depends on where the
shoulder joint centre plane cuts. The audit treats this as settled.

The `pelvis` solid is matched to the `lower_trunk` row (OMPH–MIDH) without
saying that the boundaries agree. The carrier `/joint` mass is reported but
left out, so total body mass can exceed `subject.mass_kg` while the audit
reads PASS. The table also comes from young adult athletes. A golfer cohort
with a different trunk share is outside its stated population.

### Evidence / References

- de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia
  parameters", *J. Biomech.* 29 (1996) 1223–1230, Tables 1 and 4 (endpoint
  definitions).
- Dumas, Chèze & Verriest, "Adjustments to McConville et al. and Young et al.
  body segment inertial parameters", *J. Biomech.* 40 (2007) 543–553. It
  defines a separate shoulder-girdle segment, so it is an independent check
  on the girdle share.

### Severity

- [x] Low (clarification needed)
- [ ] Medium (argument tightening required)
- [ ] High (core claim at risk)

### Suggested Remedies

- Cite the de Leva endpoint definitions in the docstring for the girdle
  premise.
- Add a whole-body check that the segment masses plus the carriers sum to
  `subject.mass_kg`, and report the carrier excess as a percentage.
- Cross-check the trunk share against Dumas et al. (2007) and report the
  difference as model-form uncertainty, not as a tolerance.
