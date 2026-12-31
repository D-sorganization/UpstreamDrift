# UD-A-10: Make the Two Default Ball-Flight Simulators Agree (Viscosity, Landing, Spin Decay)

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-10`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | numerical-method                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | M                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | `UD-A-01`                                                                                         |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-A-01`, `UD-A-03`, `UD-A-15`, `UD-C-18`, `UD-J-01`, `UD-R-09`, `UD-R-13`, `UD-R-24`            |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | overlaps F-UD-025, F-UD-018, F-UD-038 (all still present)                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `.github/workflows/ci-standard.yml` (lines 1491)
- `.github/workflows/heavy-tests-opt-in.yml` (lines 113)
- `rust_core/upstream-physics/src/aerodynamics.rs` (lines 516, 98-103)
- `rust_core/upstream-physics/src/ball_flight.rs` (lines 193-253, 194-215, 359-360, 366)
- `src/config/capability_migration.json`
- `src/engines/common/physics.py` (lines 102, 62)
- `src/shared/python/core/physics_constants.py`
- `src/shared/python/estimation/mosaic/planar_chain.py` (lines 36)
- `src/shared/python/physics/aerodynamics/_models.py` (lines 158)
- `src/shared/python/physics/aerodynamics/_rust_facade.py` (lines 100)
- `src/shared/python/physics/atmosphere.py`
- `src/shared/python/physics/ball_enhanced_simulator.py` (lines 198, 350-352, 354-360)
- `src/shared/python/physics/ball_simulator.py` (lines 186-193, 188-189, 188-190, 190)
- `src/shared/python/physics/ball_trajectory_analysis.py` (lines 27-28)
- `src/shared/python/physics/rust_kernel.py` (lines 206)
- `tests/parity/test_ball_flight_parity.py` (lines 226-238)
- `tests/parity_fixtures/ball_flight/default_trajectory.json`
- `tests/unit/core/test_gravity_literal_guard.py`
- `tests/unit/estimation/mosaic/test_mujoco_regressor.py` (lines 39)
- `tests/unit/physics/test_trackman_benchmarks.py` (lines 143-146)

## Problem

`BallFlightSimulator` (Rust kernel) and `EnhancedBallFlightSimulator` are both presented as the default
drag-crisis + spin-lift model, but they differ in three ways: (a) dynamic viscosity 1.81e-5 vs 1.789e-5 Pa·s,
hard-coded independently of the environment temperature; (b) the Rust kernel interpolates the landing point to
z = 0 while the Enhanced loop stops on the first below-ground sample and `calculate_carry_distance` uses that
sample; (c) the Rust kernel integrates spin decay inside the RK4 state while Enhanced applies it as a separate
first-order update after each step. For identical inputs the carry differs by 0.6 m.

## Evidence

`ball_simulator.py:188-190`:

```python
            # Matches upstream_physics::AirProperties::default() (~20 C air) and
            # the sha256-pinned default_trajectory.json fixture; DragModel uses 1.789e-5 (15 C ISA).
            viscosity=1.81e-5,
```

`ball_enhanced_simulator.py:198`: `air_viscosity=float(AIR_VISCOSITY_KG_M_S),` and `:350-360`:

```python
            # Check termination (ball hit ground)
            if position[2] < 0 and t > 0:
                break
            ...
            # Update spin (decay)
            spin = self._aero_engine.compute_spin_decay(spin, dt)
```

Measured (70 m/s, 12°, 2,700 rpm, ρ = 1.225, dt = 0.01 s; `rustprobe` and `../evidence/UD-A/t02_enh_consistency.py.txt`):

```
Rust kernel, mu = 1.81e-5   carry 228.937676 m   apex 27.113310 m   t = 6.440879 s
Rust kernel, mu = 1.789e-5  carry 229.344237 m
Enhanced (Python), default  carry 229.553 m
```

So 0.407 m comes from viscosity and 0.209 m from termination plus split spin decay.

## Why It Is Wrong

The drag law has a steep crisis in Reynolds number, so a 1.2 % viscosity difference is not negligible late in
flight; and viscosity should follow temperature (Sutherland: 1.789e-5 at 15 °C, 1.813e-5 at 20 °C, 1.837e-5 at
25 °C) rather than be a constant that differs between two simulators and from the temperature the user set. The
Rust default is documented as "Sea level, 15°C" while carrying the 20 °C viscosity. Carry should be defined once
(landing at z = 0); a below-ground sample overstates carry by up to one step of horizontal travel (≤ 0.4 m at
dt = 0.01 s).

## Impact

`SwingBallFlightPipeline` uses the Rust simulator; `ud-sim-mcp` runs and the golf-simulator adapter use Enhanced.
The same shot reports carries 0.6 m (0.27 %) apart depending on entry point, larger for coarser steps, and
neither responds to air temperature through viscosity.

## Fix Specification

1. Add `dynamic_viscosity(temperature_k: float) -> float` to `src/shared/python/physics/atmosphere.py` using
   Sutherland's law `μ = μ_ref (T/T_ref)^{3/2} (T_ref + S)/(T + S)` with `μ_ref = 1.716e-5 Pa·s`, `T_ref = 273.15 K`,
   `S = 110.4 K` (US Standard Atmosphere 1976 constants); validate 150 K ≤ T ≤ 350 K. Mirror it in
   `rust_core/upstream-physics/src/aerodynamics.rs` (or pass the value in from Python).
2. Use it in `ball_simulator.py:190`, `ball_enhanced_simulator.py:198` and `aerodynamics/_models.py:158`, all from
   the environment temperature; make the Rust `AirProperties::default()` self-consistent (15 °C → 1.789e-5) and
   fix its doc comment.
3. The comment at `ball_simulator.py:188-189` says a sha256-pinned `default_trajectory.json` fixture depends on
   1.81e-5: regenerate that fixture with its generator and update the pin in the same PR, stating the carry change
   (+0.41 m for the reference driver case) in the PR body. Do not edit the fixture by hand and do not keep a
   special-case constant to preserve the old hash.
4. In `EnhancedBallFlightSimulator.simulate_trajectory`, when the step ends below ground, replace the final sample
   by the linear interpolation to z = 0 between the last two states (same rule as
   `rust_core/upstream-physics/src/ball_flight.rs:193-253`), including time and velocity, and evaluate forces at
   the interpolated state.
5. Integrate spin decay inside the RK4 state in Enhanced (7 states: position, velocity, |ω| with fixed axis, or
   the 3-vector with `dω/dt = −k ω`) and remove the post-step `compute_spin_decay` call.
6. `calculate_carry_distance` then needs no change; add an assertion that the last point has |z| ≤ 1e-9.
7. Do not widen any parity tolerance; the goal is agreement to < 1e-3 m.

## Tests to Add

`tests/unit/physics/test_simulator_cross_agreement.py` (skip cleanly if the Rust wheel is absent):

- `test_enhanced_matches_rust_carry`: driver, 7-iron (54 m/s, 17°, 7,000 rpm), wedge (40 m/s, 30°, 9,500 rpm) at
  dt = 0.01 s → |carry difference| < 1e-3 m, |apex difference| < 1e-3 m, |flight time difference| < 1e-5 s.
- `test_enhanced_last_point_is_on_ground`: |z_last| ≤ 1e-9.
- `tests/unit/physics/test_dynamic_viscosity.py::test_sutherland_reference_points`: 288.15 K → 1.789e-5 ± 0.5 %,
  293.15 K → 1.813e-5 ± 0.5 %, 273.15 K → 1.716e-5 exactly.
- `test_viscosity_follows_environment_temperature`: carry at 0 °C and 35 °C differ through viscosity as well as density.

## Acceptance Criteria

- [ ] One viscosity function, driven by temperature, feeds both simulators and the Rust kernel.
- [ ] Enhanced and Rust carries agree within 1 mm for the three reference shots.
- [ ] Fixture regenerated through its generator with the change recorded.

## Size and Dependencies

M (split into two PRs if needed: viscosity + fixture; then termination + spin-decay). After UD-A-01.

## Merged Report UD-R-20: End the Enhanced Simulator's Trajectory at the Ground, Not at the First Sample Below It

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-20)

`EnhancedBallFlightSimulator` stops on the first sample with `z < 0` and keeps that sample. Carry distance,
flight time and landing angle are all read from it, so each is evaluated up to one time step after the ball
passed through the ground.

### Evidence (UD-R-20)

`ball_enhanced_simulator.py:350-352` and `ball_trajectory_analysis.py:27-28`:

```python
            # Check termination (ball hit ground)
            if position[2] < 0 and t > 0:
                break
```

```python
        last_pos = trajectory[-1].position
        return float(np.sqrt(last_pos[0] ** 2 + last_pos[1] ** 2))
```

Reproduction (`../evidence/UD-R/repro_f018.py.txt`, 70 m/s, 12°, 3000 rpm):

```text
dt= 0.010  last z=-0.0213 m  carry_distance=231.2652 m  interpolated(z=0)=231.2412 m  overshoot=+0.0240 m
dt= 0.005  last z=-0.0279 m  carry_distance=231.2713 m  interpolated(z=0)=231.2398 m  overshoot=+0.0315 m
dt= 0.001  last z=-0.0164 m  carry_distance=231.2572 m  interpolated(z=0)=231.2387 m  overshoot=+0.0184 m
```

The Rust kernel on the same launch ends at `z=+0.000000` and its carry equals `simulate_landing` exactly
(`../evidence/UD-R/repro_f038.py.txt`); `cargo test --lib ball_flight` on a scratch copy passes
`test_landing_interpolated_to_z_zero`.

### Fix Specification (UD-R-20)

UD-A-10 specifies this change together with UD-R-21 and UD-R-31. Implement the three as one piece of work; the
part that closes F-UD-018 is:

1. In `simulate_trajectory`, keep the state `(t, position, velocity)` of the previous sample. When the new
   position has `z <= 0`, the previous one had `z > 0`, and the new vertical velocity is negative, compute
   `f = z_prev / (z_prev - z_new)` and replace the new state by `prev + f * (new - prev)` for time, position
   and velocity; set `position[2] = 0.0` exactly. This is the rule in
   `rust_core/upstream-physics/src/ball_flight.rs:194-215`.
2. Evaluate `_evaluate_step_forces` at the interpolated state, append that point, and stop.
3. Change the termination test to "crossed the ground while descending", as in `ball_flight.rs:366`, so a
   launch from `z = 0` still works without the `t > 0` guard.
4. Leave `calculate_carry_distance` unchanged: once the last sample is on the ground it is correct.
5. If `max_time` ends the loop with the ball still in the air, leave the last sample as it is; do not
   extrapolate.

### Tests to Add (UD-R-20)

`tests/unit/physics/test_enhanced_simulator_landing.py`:

- `test_last_sample_is_on_the_ground` — `trajectory[-1].position[2] == 0.0` for `dt` in `(0.01, 0.005, 0.001)`.
- `test_vacuum_carry_matches_closed_form` — aerodynamics disabled, 30 m/s at 45°: carry equals `v² sin(2θ)/g`
  with `abs = g·dt²/8 · |vx/vz|` plus 1e-9.
- `test_carry_converges_with_step` — carry at `dt = 0.01` and `dt = 0.001` differ by less than 1e-2 m. The rest (2.5 mm to
  5.4 mm on the launches tried) comes from the spin split; tighten to 1e-4 m once UD-R-31 is done.
- `test_airborne_at_max_time_is_not_extrapolated` — `max_time = 1.0` ends with `z > 0`.

### Acceptance Criteria (UD-R-20)

- [ ] `repro_f018.py` prints `overshoot=+0.0000 m` for all three steps.
- [ ] All four tests pass; the first two fail on the current code.

## Merged Report UD-R-21: Use One Air Viscosity in Both Ball Simulators, and Repair the Test the Gravity Fix Left Red

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-21)

Two values of the dynamic viscosity of air are in use. The canonical constant is `1.789e-5` (15 °C). The Rust
path, its Python wrapper and `src/engines/common/physics.py` use `1.81e-5`, and two of those places label it as
the 15 °C value. Because the drag law depends on Reynolds number near the drag crisis, the two ball simulators
report different carries for the same shot.

Separately, the gravity half of this finding was fixed in `src` but one test model was left on `9.81`. That
test fails today and no pull-request lane runs it.

### Evidence (UD-R-21)

`ball_simulator.py:188-190`:

```python
            # Matches upstream_physics::AirProperties::default() (~20 C air) and
            # the sha256-pinned default_trajectory.json fixture; DragModel uses 1.789e-5 (15 C ISA).
            viscosity=1.81e-5,
```

`rust_core/upstream-physics/src/aerodynamics.rs:98-103`:

```rust
    /// Sea level, 15°C standard conditions.
    fn default() -> Self {
        Self {
            density: 1.225,
            viscosity: 1.81e-5,
```

Measured with the built kernel (`../evidence/UD-R/repro_f038.py.txt`, 70 m/s, 12°, 3000 rpm, `dt = 0.01`):

```text
kernel carry mu=1.81e-5: 230.6171 m; mu=1.789e-5: 231.2384 m; diff +0.6213 m
residual Enhanced(interp) - kernel(1.789e-5) = +0.0028 m
```

So viscosity explains 0.62 m of the difference between the simulators on this shot; what is left after also
interpolating the landing point is 3 mm.

The stale test, `tests/unit/estimation/mosaic/test_mujoco_regressor.py:39`:

```python
  <option gravity="0 -9.81 0"/>
```

The planar oracle it is compared with uses `GRAVITY_M_S2` (`src/shared/python/estimation/mosaic/planar_chain.py:36`):

```text
FAILED ::test_planar_oracle_conformance - assert False
  allclose(array([7.93804876, 0.28748669]), array([7.94041435, 0.28806175]), atol=1e-12)
1 failed, 7 passed
```

With only that literal changed to `9.80665` in a scratch copy, 8 of 8 pass. The module is marked
`requires_mujoco`, which the unit gate excludes (`.github/workflows/ci-standard.yml:1491`); the only lane that
selects it is the weekly/manual `heavy-tests-opt-in.yml:113`.

### Fix Specification (UD-R-21)

1. Add `dynamic_viscosity(temperature_k: float) -> float` to `src/shared/python/physics/atmosphere.py`:
   `mu = 1.716e-5 * (T/273.15)**1.5 * (273.15 + 110.4)/(T + 110.4)`; raise `ValueError` outside 150–350 K.
2. Call it with the environment temperature at `ball_simulator.py:190`, `ball_enhanced_simulator.py:198` and
   `aerodynamics/_models.py:158`. Replace the literals in `_rust_facade.py:100`, `rust_kernel.py:206` and
   `engines/common/physics.py:62` by `float(AIR_VISCOSITY_KG_M_S)`; replace the power law at
   `engines/common/physics.py:102` by the new function (its comment already claims Sutherland).
3. Set the Rust `AirProperties::default()` and the PyO3 default at `aerodynamics.rs:516` to `1.789e-5`, which
   matches their documented 15 °C.
4. `tests/parity_fixtures/ball_flight/default_trajectory.json` is pinned by SHA-256. Regenerate it with its
   generator (`tests/parity/test_ball_flight_parity.py:226-238`), update the pin in
   `src/config/capability_migration.json`, and state the carry change in the pull request. Do not keep the old
   constant to preserve the hash.
5. In `test_mujoco_regressor.py`, build the MJCF gravity from `float(GRAVITY_M_S2)`. This is a one-line change
   and can be merged on its own first.
6. Extend `tests/unit/core/test_gravity_literal_guard.py` with a second pattern for the viscosity literals
   `1.81e-5` and `1.789e-5` in `src`, allowing only `core/physics_constants.py`.

### Tests to Add (UD-R-21)

- `tests/unit/physics/test_dynamic_viscosity.py`: 288.15 K → 1.789e-5 and 293.15 K → 1.813e-5, both `rel=5e-3`; 100 K raises.
- `tests/unit/physics/test_simulator_viscosity_agreement.py` (skip without the wheel): both simulators receive the
  same viscosity for the same environment.

### Acceptance Criteria (UD-R-21)

- [ ] `grep -rnE "1\.81e-0?5" --include="*.py" --include="*.rs" src rust_core` returns nothing.
- [ ] `tests/unit/estimation/mosaic/test_mujoco_regressor.py` passes 8 of 8.
- [ ] The fixture change and the carry difference are recorded in the pull request.

## Merged Report UD-R-31: Integrate Spin Decay the Same Way in Both Ball Simulators and Tighten the Agreement Test

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-31)

The Rust kernel integrates the spin rate as part of the Runge–Kutta state. The Enhanced simulator holds spin
constant through the four stages and applies the decay afterwards. The termination rules also differ
(UD-R-20). One test compares the two, with a tolerance of 5 % on carry and 10 % on apex, which cannot see any of
these differences.

### Evidence (UD-R-31)

`ball_enhanced_simulator.py:354-360` and `ball_flight.rs:359-360`:

```python
            position, velocity, spin = self._rk4_step(
                position, velocity, spin, gravity_acc, t, dt
            )

            # Update spin (decay)
            spin = self._aero_engine.compute_spin_decay(spin, dt)
```

```rust
        // d(omega)/dt = -spin_decay_rate * omega (continuous exponential decay)
        let domega = -ball_integrate.spin_decay_rate * omega;
```

`test_trackman_benchmarks.py:143-146`:

```python
        assert rust["carry_distance"] == pytest.approx(
            enhanced["carry_distance"], rel=0.05
        )
        assert rust["max_height"] == pytest.approx(enhanced["max_height"], rel=0.10)
```

Order of the split, measured as the position error at `t = 4 s` against a `dt = 0.001` reference
(`../evidence/UD-R/probe_spin_split.py.txt`; the second row is a subclass that decays spin inside the stages):

```text
shipped  {0.02: '1.67e-02 m', 0.01: '8.38e-03 m', 0.005: '4.19e-03 m'}
in-stage {0.02: '7.88e-09 m', 0.01: '4.91e-10 m', 0.005: '3.17e-11 m'}
```

The shipped error halves with the step (first order); the in-stage error falls sixteenfold (fourth order). In the
final carry the split leaves 0.0028 m of 231 m, and up to 0.006 m on an iron launch (53.6 m/s, 16.3°, 7097 rpm). As shipped the two simulators differ by 0.648 m, which is 0.28 % and
passes the test (`../evidence/UD-R/repro_f038.py.txt`).

### Fix Specification (UD-R-31)

1. In `_rk4_step`, evaluate the spin at each stage. Decay is exponential at a constant rate, so use
   `spin * exp(-k * τ)` with `τ = 0, dt/2, dt/2, dt`; return the spin at `dt` and remove the separate
   `compute_spin_decay` call. Keep `compute_spin_decay` as a public helper.
2. After UD-R-20 and UD-R-21, change the test above to `abs=1e-3` m for carry and apex, and add a wedge launch
   (40 m/s, 30°, 9500 rpm).
3. Do not raise the tolerance if the test fails; find the remaining model difference.

### Tests to Add (UD-R-31)

`tests/unit/physics/test_enhanced_simulator_landing.py::test_position_error_is_fourth_order`: position at `t = 4 s`
for `dt = 0.02` and `0.01` against `dt = 0.001`; both errors are below 1e-6 m and their ratio exceeds 8.

### Acceptance Criteria (UD-R-31)

- [ ] The two simulators agree within 1 mm on the three launches when the wheel is installed. Checked as reachable with a
      subclass (`work/UD-R/probe_agreement.py`): with equal viscosity, interpolated landing and in-stage decay, carry and apex
      agree within 1e-5 m for a driver, an iron and a wedge launch.
- [ ] The 5 % and 10 % tolerances are gone.

## Reproduction Scripts

- [`t02_enh_consistency.py.txt`](../evidence/UD-A/t02_enh_consistency.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
