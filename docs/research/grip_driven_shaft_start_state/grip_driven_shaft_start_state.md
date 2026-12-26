# Grip-Driven Shaft Start State — Calculation Reference (#17197)

This record is the calculation-level reference for the #17197 slice in
`src/shared/python/club_fitting/grip_driven_shaft.py`, `grip_motion.py` and
`flex_sweep.py`: a grip-driven run now starts at the quasi-static bend's own
rate instead of at rest, `repair_outliers` gains a residual floor, and the
sweep publishes the remaining lead-in allowance as a gate-required disclosure.

It covers the start state, the outlier floor, and the lead-in sensitivity of a
stiffness comparison on the synthetic reference arc of #17197 (see
[Lead-In Sensitivity](#lead-in-sensitivity-on-the-reference-arc-17197)); the
reference-arc lead-in sweep is also tested via
`src/shared/python/prediction_validation/outcome_chain.py` in
`tests/unit/prediction_validation/test_shaft_start_state.py`.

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
`accel` the chain acceleration with the root pose prescribed at `t`. The correction
has units of radians. Its magnitude alone does not bound acceleration without
the stiffnesses and mass matrix.

### Checking Equilibrium at All Three Samples (#17343)

After a step below 1e-12 rad, the solver recomputes the correction at the
updated pose. If that check fails or 200 iterations elapse, SciPy’s Powell
hybrid solver restarts from the straight shaft and solves for zero correction.
Both paths require a finite pose, a maximum absolute correction below
1e-12 rad and every joint bent by less than a right angle. The solver’s
termination flag alone cannot establish equilibrium. A nonfinite trial or
load, or a failed final check at any of the three samples,
raises `FloatingPointError` before RK4 starts.

To reproduce the oscillation, use the moving-bend fixture described below
with two Stiff links and stiffness scale 0.4. At −201, −200 and −199 ms the
old iteration returned bends requiring corrections of 0.543, 0.509 and
0.473 rad. Differencing those bends gave a peak absolute joint rate of
17.34 rad/s. With the fallback, the largest correction across the three
samples was 3.44e-15 rad or less and the rate was 3.85 rad/s (MuJoCo 3.8.0,
NumPy 2.2.6, SciPy 1.13.1). The four-link fixture retained its 1.0572 rad/s
rate. These checks establish local torque balance.

`ShaftRun.static_bend_residual_rad` reports the largest correction at the three
returned bends, whichever solver found them.

### Folded-Over Equilibria

The joint springs are linear in the angle, so a soft joint also balances folded
over. A grid of 2448 starts on the reference arc (driver and 7-iron; Ladies, Stiff
and X-Stiff; 1 to 4 links; stiffness scales 0.3 to 1.0; lead-ins 0.06 to 0.45 s),
three bends each, was compared with bends followed from the unloaded shaft by
raising the load in 20 steps and, separately, by moving along the swing in 5 ms
steps:

- The iteration alone stopped above 1e-6 rad at one or more bends of 1332 starts.
  Powell's solver found the followed bend in all of them.
- Nine bends of six starts, all with 1 link and scale 0.3 or 0.4, came out at 4.6 to
  4.9 rad. The iteration found these, not Powell's solver, and their correction was
  below 1e-12 rad. The bound of a right angle rejects them, and Powell's solver then
  returns the followed bend.
- The other 7335 bends equal the followed bend to 5e-13 rad. The largest joint angle
  is 0.70 rad.

Dynamic stability and agreement with a measured shaft remain untested.

Run `python3 -m pytest tests/unit/club_fitting/test_grip_driven_shaft.py -m unit`.
The soft-shaft cases reconstruct the net torque from the prescribed root
acceleration, passive forces and bias. A constant unbalanced load at each
sample and a nonfinite load exercise the failure paths.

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

## Lead-In Sensitivity on the Reference Arc (#17197)

The arc is rebuilt in `tests/unit/club_fitting/test_lead_in_sensitivity_17197.py`:
arm and club turn as one lever about a hub 0.70 m from the grip, in a plane
0.90 rad above the ground, at 28 rad/s and a constant 60 rad/s² at impact. It is
synthetic, not a measured swing. Club-speed change at impact for stiffness scale
1.0 to 0.8, driver, Stiff, 4 links, m/s (MuJoCo 3.8.0):

| Lead-In (s) | Rest Start | Static-Bend Rate Start |
| --- | --- | --- |
| 0.20 | -0.1272 | -0.0324 |
| 0.25 | +0.0081 | -0.0502 |
| 0.30 | +0.0244 | -0.0223 |
| 0.35 | -0.0629 | -0.0197 |
| 0.40 | -0.0710 | -0.0413 |
| 0.45 | -0.0352 | -0.0425 |
| Spread | 0.152 | 0.030 |

Rate-start changes at 0.2 ms and 0.5 ms steps agree to four decimals; the test
uses 0.5 ms.

Lead-ins 50 ms apart miss both extremes of the rate-start column. On a 12.5 ms
grid from 0.20 s to 0.45 s, refined to 2.5 ms around the extremes, the change runs
from -0.0529 m/s at 0.235 s to -0.0161 m/s at 0.325 s, a spread of 0.0368 m/s. A
second trough at 0.425 s reaches -0.0476 m/s. The rest-start column was not
measured on that grid.

The stated tolerance is `flex_sweep.LEAD_IN_ALLOWANCE_MPS` = 0.040 m/s, chosen
just above the measured 0.0368 m/s, not derived. It was 0.035 m/s while only the
table's spread of 0.0304 m/s was known. Each lead-in time must fall in the band
-0.035 ± 0.020 m/s, which is one allowance wide and excludes zero, so the band
bounds the spread and fixes the sign. The test runs the six lead-ins of the table
and the two extremes. The 0.20 s case runs in the default selection; the others
are marked `slow`:

```bash
python3 -m pytest tests/unit/club_fitting/test_lead_in_sensitivity_17197.py \
  -m unit -n 6 --timeout=60
```

## Outlier Criterion and Residual Floor (#17197, #17353)

`repair_outliers` previously fitted a local quadratic on a truncated window
`[max(0, i - half), min(n, i + half + 1)] \ {i}` against `max(k * median(res), 1e-6)`.
That passed a quadratic translation with constant orientation, but falsely
repaired smooth rotating and accelerating arcs: asymmetric end windows incurred
`O(dt³)` cubic error, and sustained downswing curvature exceeded `k` times a
global median dominated by the slower early swing.

### Decision Rule

Keeping `outlier_half_window = 4`, `outlier_threshold_k = 6.0`,
`_OUTLIER_RESIDUAL_FLOOR = 1e-6`, the low-pass filter, and shaft dynamics
unchanged, for each sample `i`:

1. Take the nearest contiguous `w = 2 * half + 1` window clamped to `[0, n - 1]`,
   excluding `i` (`m = w - 1` when `n >= w`), and fit degree `deg = 3`
   (`deg = 2` if `m == 4`) on scaled offsets `xs = (t[idx] - t[i]) / max|x|` via
   reduced QR `X = Q R`. Interior predictions match the quadratic fit;
   asymmetric end windows cancel cubic error exactly.
2. Compute the studentized in-window scale (`r_in = y - Q (Qᵀ y)`,
   `dof = m - deg - 1`, `v_0 = ||R⁻ᵀ e_0||_2²`, `pf = sqrt(1 + v_0)`):

       local_scale[i] = (sqrt(||r_in[:, :3]||_F² / dof),
                         sqrt(||r_in[:, 3:]||_F² / dof)) * pf

   Excluding `i` prevents self-contamination on isolated spikes while tracking
   sustained curvature and absorbing neighbour spillover without false repairs.
3. Combine with `global_scale = median(res, axis=0)` when `n > 2 * w` (0 on
   shorter tracks so one spike cannot contaminate the median):

       threshold[i] = max(k * max(global_scale, local_scale[i]), 1e-6)

### Numerical Evidence (#17353)

On `tests/unit/club_fitting/test_grip_motion.py::_accelerating_grip_track`
(`angle(t) = 5.5 exp(5 t)`, 27.5 rad/s at `t = 0`, 500 Hz, standard settings,
before the low-pass filter and through `GripMotion`):

| Lead-In (s) | Samples | False Repairs Before | False Repairs After |
| --- | --- | --- | --- |
| 0.20 / 0.25 / 0.30 | 225 / 250 / 275 | 82 / 83 / 84 | 0 / 0 / 0 |
| 0.35 / 0.40 / 0.45 | 300 / 325 / 350 | 86 / 86 / 86 | 0 / 0 / 0 |

On `lead_in_s = 0.35` (`n = 300`) at `i in {0, 1, 2, 3, 120, -4, -3, -2, -1}`:
5 mm position spikes repair exactly 1 frame (`<= 0.054 mm` error); 3 deg
orientation spikes repair exactly 1 frame (`<= 0.001 deg` error); `n = 12`
repairs a 0.5 m spike at `i = 6` to `< 1e-9 m`. For `half = 4, deg = 3`,
quartic ratio `<= 1.397` on `1 .. n - 2` (`3.000` at `0, n - 1`) and impulse
spillover `<= 1.079` on `2 .. n - 3` (`4.619` between `0` and `1`), all `< 6.0`.

## Fixture and Provenance

The transient test uses a *moving-bend* stand-in for the reference arc:
`tests/unit/club_fitting/test_grip_driven_shaft.py::moving_bend_sim`,
`GripMotion` over `arc_track(accel=200 m/s²)` (grip translating along +x at
200 m/s², club rotated about world z at 12 rad/s, so the static bend is itself
moving), driver `DRIVER`, 4 chain links, `integration_dt_s = 2e-4`,
`t0 = -0.20 s`. It is synthetic and it is **not** the reference arc; it exists
to make the start state observable at all (see the failed experiment below).

## Acceptance

- `test_stiffness_change_stays_in_one_allowance_band` — the reference-arc sweep
  above stays within `LEAD_IN_ALLOWANCE_MPS` with one sign.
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
- **A naive local median over `±half` masks single outliers (#17353).** An
  isolated spike of size `E` at `i` pulls the least-squares predictions of all
  `2 * half` neighbours by weights `0.081 .. 0.314`, giving a neighbour median
  of `0.175 E`; with `k = 6.0`, `6 * 0.175 E = 1.05 E > E`, masking the spike.
  Computing `local_scale[i]` from the in-window residuals of `idx` (with `i`
  excluded) avoids self-contamination.
- **Degree-4 local fits cause endpoint impulse spillover (#17353).** For
  `half = 4` (`m = 8`) and `deg = 4`, the worst-case impulse spillover ratio at
  `i = 0, 1` is `6.934 > k = 6.0`, so a large spike at `i = 1` falsely repairs
  `i = 0` (and vice versa). Degree 3 keeps the spillover ratio at `4.619 < 6.0`.
- **`integration_dt_s = 1e-3` also diverges on the reference arc** at all six
  lead-in times, for the four-link chain; 5e-4 does not.

## Limitations

- The lead-in allowance (0.035 m/s, one sign, over 0.20-0.45 s) is measured on
  one synthetic arc, one club and one stiffness change. Other swings, clubs and
  scales may differ, and it is not a bound on them.
- **Single-sample outlier scope (#17353):** `repair_outliers` targets isolated
  bad frames. Two corrupted samples inside the same `2 * half + 1` window
  inflate each other's in-window `local_scale` and can mask each other.
- **Outermost extrapolated endpoints (#17353):** indices `0` and `n - 1` are
  one-sided extrapolations (`sqrt(1 + v_0) = 2.659`, vs `<= 1.261` for all
  interpolated indices `1 .. n - 2`). Smooth golf arcs up to 45 rad/s and
  stationary sinusoids up to 30 Hz stay below `0.67` of threshold, whereas a
  rapidly modulated near-cutoff (~20 Hz) oscillation with an inflection inside
  the final window can exceed threshold at the extrapolated boundary sample.
- Elastic damping, aerodynamic loads, and grip adaptation are unchanged by this
  slice; the sweep remains open-loop with one prescribed hand motion.
- The 30 ms bound is a test tolerance chosen about 2.8 times the measured
  departure, not a physically derived limit.
