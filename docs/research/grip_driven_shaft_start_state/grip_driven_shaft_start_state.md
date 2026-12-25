# Grip-Driven Shaft Start State — Calculation Reference (#17197 Slice)

This record is the calculation-level reference for the #17197 slice in
`src/shared/python/club_fitting/grip_driven_shaft.py`, `grip_motion.py` and
`flex_sweep.py`: a grip-driven run now starts at the quasi-static bend's own
rate instead of at rest, `repair_outliers` gains a residual floor, and the
sweep publishes the remaining lead-in allowance as a gate-required disclosure.

Its acceptance scope is **narrow**: it proves the start state and the outlier
floor. It does not reproduce the stiffness-sweep table in #17197, which is
measured on the reference arc in
`src/shared/python/prediction_validation/outcome_chain.py` — that module is not
on `main`, so the sweep-level acceptance stays open on the issue (`Refs`).

## Frames and Units

- World frames: `z_up_rh` — world z up, right-handed. Positions in metres,
  angles in radians, rates in rad/s.
- `_ChainSim` coordinates are the MJCF hinge coordinates after the 6 free root
  coordinates of the club body: `qpos[7:]` (`nc` values) and `qvel[6:]`. The
  root pose and its velocity come from the prescribed grip motion at each
  instant; only the chain follows dynamics.
- A chain "deflection" is a joint-coordinate departure from
  `quasi_static(t)`, in radians; the tip deflection in metres is the forward
  kinematics of the same coordinates, reported elsewhere.
- The outlier residual floor is expressed in the block's own units: metres for
  the position block (first 3 columns), unit-quaternion norm for the rotation
  block.

## Static Bend

`quasi_static(t)` solves the fixed point

    qc <- qc + (M_cc @ accel(t, qc, 0)) / k

with `M_cc` the chain block of `mj_fullM`, `k` the joint stiffnesses, and
`accel` the chain acceleration with the root pose prescribed at `t`. Iteration
stops at `max|step| < 1e-12 rad` or after 200 iterations
(`_QUASI_STATIC_ITERATIONS`, `_QUASI_STATIC_TOL`). The residual joint
acceleration at the fixed point is therefore of order 1e-12 rad/s², which is why
the *bend* was never the source of the transient — only its rate was.

## Start State

    vc(t0) = (quasi_static(t0 + h) - quasi_static(t0 - h)) / (2 h),  h = 1 ms

This is a second-order central difference of the bend, so its truncation error
scales as `h²` times the third time derivative of the bend. Measured on the
moving-bend fixture below (rate 1.0572 rad/s):

| `h` (s) | max rate (rad/s) | relative difference vs `h` = 1 ms |
| --- | --- | --- |
| 2.5e-4 | 1.0572143 | 1.6e-5 |
| 5.0e-4 | 1.0572109 | 1.3e-5 |
| **1.0e-3** | **1.0571973** | — |
| 2.0e-3 | 1.0571426 | 5.2e-5 |
| 5.0e-3 | 1.0567348 | 4.4e-4 |

So 1 ms is converged against a four-times finer step to about 2e-5 relative
while the bend's own drift over one step stays far inside the fit tolerance of
the pose spline. The step is a chosen numerical parameter, not a measured
quantity; the table above is its justification.

`run` then integrates RK4 from `(quasi_static(t0), vc(t0))`. The rate alone does
not cancel the start transient: the static bend also *accelerates*, so the first
tens of milliseconds still carry a residual of the order of that acceleration,
and a club-speed difference across a lead-in sweep keeps a small dependence on
`lead_in_s`. That residual is disclosed, not claimed away.

## Isolated Grip Errors on an Accelerating Arc

For each sample, `repair_outliers` fits a quadratic in time to the neighbouring
samples, excluding the candidate. Position and sign-continuous quaternion
components share the fit times but use separate Euclidean residual norms.
For either block, let `r` be the candidate residual and `e` the RMS of the
neighbour residual norms about that same fit. A frame is replaced by the fit
only if one block meets all three conditions:

    r > max(k * median(r), 1e-6, k * e)

The median spans the track in that block. The floor is in metres or unit
quaternion distance. The default half-window is four frames and `k = 6`.
The first and last two frames remain protected. Neighbours with rapid smooth
motion can have appreciable quadratic approximation error. An isolated spike
at the excluded frame cannot raise its own local error estimate.

The synthetic #17197 arc has a 0.70 m grip radius in a plane inclined 0.90 rad
above horizontal. The shaft points down the plane at impact and turns towards
world +x. Its angle is `28 t + 30 t²` rad, sampled every 2 ms from −0.75 to
0.05 s. Each window ends at −0.002 s and begins 0.25 s before the lead-in.
The previous median and floor test alone flagged 14, 27, 44, 60, 66 and 59
clean frames for lead-ins of 0.20 through 0.45 s in 0.05 s steps. The local
check reduced each count to zero. A 10 mm translation or a 0.02 rad rotation
inserted separately at the third, middle or third-last sample produced exactly
one repair at that sample.

Reproduce with `python3 -m pytest tests/unit/club_fitting/test_grip_motion.py -q`.
The check targets single-frame errors. Adjacent bad frames can raise the local
error and mask one another. These synthetic cases do not establish sensitivity
on measured swings or bound the club-speed spread.

## Fixture and Provenance

The transient test uses a *moving-bend* stand-in for the reference arc:
`tests/unit/club_fitting/test_grip_driven_shaft.py::moving_bend_sim`,
`GripMotion` over `arc_track(accel=200 m/s²)` (grip translating along +x at
200 m/s², club rotated about world z at 12 rad/s, so the static bend is itself
moving), driver `DRIVER`, 4 chain links, `integration_dt_s = 2e-4`,
`t0 = -0.20 s`. It is synthetic and it is **not** the reference arc; it exists
to make the start state observable at all (see the failed experiment below).

## Acceptance (This Slice Only)

- `test_the_fixture_static_bend_is_moving` — precondition: the fixture's start
  rate exceeds 1e-2 rad/s (measured 1.057 rad/s).
- `test_run_starts_at_the_static_bends_own_rate` — the first recorded chain
  velocity equals `static_bend_rate(t0)`.
- `test_the_start_state_leaves_no_lead_in_transient` — the worst chain
  departure from `quasi_static` over 30 ms stays below 6e-3 (measured 2.144e-3
  with the rate start, 2.317e-2 with the shipped zero start, whose test fails).
- `test_outlier_repair_reports_nothing_on_a_smooth_arc` — 4 repaired samples
  before the floor, 0 after, and the signal is returned unchanged.
- `flex_sweep.DISCLOSURES["start_state_lead_in_sensitivity"]` exists, is
  non-blank, mentions the lead-in allowance, and the F5 gate requires its flag
  `start_rate_from_static_bend` through `FLAG_DISCLOSURE_KEYS`.

Reproduce with:

```bash
python3 -m pytest tests/unit/club_fitting -q
python3 -O -m pytest tests/unit/club_fitting/test_grip_driven_shaft.py \
  tests/unit/club_fitting/test_grip_motion.py \
  tests/unit/club_fitting/test_shaft_flex_comparison_gate_15684.py \
  tests/unit/club_fitting/test_provenance_disclosures_15684.py \
  tests/unit/club_fitting/test_flex_sweep_gate_integration_15684.py -q
python3 -m ruff check src/shared/python/club_fitting tests/unit/club_fitting
python3 -m ruff format --check src/shared/python/club_fitting tests/unit/club_fitting
```

The start state itself is reproduced on the fixture with:

```bash
python3 -c "from tests.unit.club_fitting.test_grip_driven_shaft import \
moving_bend_sim, drift_from_static; print(drift_from_static(moving_bend_sim(), 0.03))"
```

## Failed Experiments

- **A lead-in sweep on the `track()` arc does not discriminate.** Running
  stiffness 1.0 against 0.8 at `lead_in_s = 0.20` on
  `tests/unit/club_fitting/test_flex_sweep.py::track` gives a club-speed
  difference of about 2e-4 m/s — two orders below the 0.03 m/s allowance and
  inside the arc's own numerical scatter. That arc's static bend barely moves
  (the grip does not translate), so a sweep regression built on it would assert
  on noise rather than on the defect.
- **`integration_dt_s = 1e-3` diverges on this chain.** The same run raised
  `FloatingPointError: chain diverged at t=-0.1780 s`; 2e-4 is the working step,
  and it is the value the reference table in #17197 was produced with (its
  0.1 ms and 0.2 ms runs agree to four decimals).
- **The reference-arc table is not reproducible here.** The reproducer in
  #17197 imports `reference_grip_track` and `reference_head_geometry` from
  `src/shared/python/prediction_validation/outcome_chain.py`, which lives on an
  unmerged branch. Its numbers (spread 0.030 m/s and one sign with the rate
  start, 0.152 m/s and a sign change as shipped) are therefore quoted from the
  issue, not re-measured in this change.

## Limitations

- The remaining lead-in dependence is stated (about 0.03 m/s, one sign, over
  0.20-0.45 s) but is **not** bounded by a test here; the number is the
  issue's, on an arc this branch does not carry. #17197 stays open (`Refs`)
  until a regression on the reference arc pins the spread and the sign.
- Elastic damping, aerodynamic loads, and grip adaptation are unchanged by this
  slice; the sweep remains open-loop with one prescribed hand motion.
- The 30 ms bound is a test tolerance chosen about 2.8 times the measured
  departure, not a physically derived limit.
