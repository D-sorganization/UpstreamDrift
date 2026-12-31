# UD-A-01: Record Enhanced-Simulator Forces From the Model That Is Integrated

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-01`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | implementation-bug                                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Confirmed by independent verifier                                                                 |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | M                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | `UD-A-03`                                                                                         |
| Shares Files With        | `UD-A-03`, `UD-A-10`, `UD-R-13`                                                                   |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | overlaps F-UD-002 (fixed only for `BallFlightSimulator`)                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I recomputed the integrator's acceleration at every recorded state and compared it with the recorded one, with and without the Rust kernel. Worst difference over the full flight: driver at defaults 0.00 %, wedge (40 m/s, 30°, 9,500 rpm) 2.16 %, `drag_coefficient=0.25` 31 %, Reynolds correction off 46 %, Magnus cap 0.10 33 %. In the last two cases the carry stayed at 229.553 m, so those settings are ignored.

**Reach is much narrower than stated.** No code in `src/` reads the recorded `forces` or `acceleration` of these points. All three production constructors use the default configuration. Two of them are fallbacks used only when the Rust kernel is missing, and the MCP path serialises only time, position and velocity. The golf simulation suite builds the simulator but never runs it. I therefore rate it Medium, not High.

## Locations

- `rust_core/upstream-physics/src/aerodynamics.rs` (lines 211-232)
- `src/shared/python/physics/aerodynamics/_config.py` (lines 59)
- `src/shared/python/physics/aerodynamics/_rust_facade.py` (lines 190-206, 195-203)
- `src/shared/python/physics/ball_enhanced_simulator.py` (lines 192-211, 246-250, 246-256)
- `tests/rust_bindings/test_aerodynamics_engine_parity.py`

## Problem

`EnhancedBallFlightSimulator` advances the ball with one aerodynamic model (`_default_force_provider` →
`_rust_facade.compute_total_force`) and fills every `TrajectoryPoint.acceleration` / `.forces` from another
(`AerodynamicsEngine.compute_forces` → `DragModel` / `MagnusModel`). The two differ in the lift cap (0.26
integrated, `magnus_coefficient` = 0.25 recorded), in how a non-default `drag_coefficient` is applied (floor shift
vs whole-curve scaling) and in whether `reynolds_correction_enabled` exists at all. As a result the recorded
accelerations are not the time derivative of the recorded velocities, and three `AerodynamicsConfig` fields
(`reynolds_correction_enabled`, `magnus_coefficient`, `lift_coefficient`) have no effect on the trajectory although
they change the recorded forces or the reported `cl_max`.

## Evidence

Recorded path, `ball_enhanced_simulator.py:246-250`:

```python
        else:
            aero_forces = self._aero_engine.compute_forces(
                velocity, spin, t=t, position=position
            )
            total_force = aero_forces["total"] + gravity_force
```

Integrated path, `ball_enhanced_simulator.py:192-211` (abridged) and `_rust_facade.py:195-203`:

```python
        spec = AerodynamicsSpec(
            ...
            drag_coefficient=self.aero_config.drag_coefficient,
            ...
        return _rust_facade.compute_total_force(spec, rel_velocity, spin)
```

```python
        cd = cd_spinning_ball(re_clamped, spin_param, base_cd=spec.drag_coefficient)
        ...
        cl = min(
            MAX_LIFT_COEFFICIENT,
            PENNER_LIFT_SCALE * spin_param**PENNER_LIFT_EXPONENT,
```

Recorded-only model, `_models.py:155-169` and `:281-284`:

```python
        if not self.reynolds_correction:
            return self.base_coefficient
        ...
        cd = cd_spinning_ball(re_clamped, spin_ratio, base_cd=_DEFAULT_DRAG_COEFFICIENT)
        return cd * self.base_coefficient / _DEFAULT_DRAG_COEFFICIENT
```

```python
        return min(
            self.coefficient,
            calculate_spin_lift_coefficient(float(spin_param)),
        )
```

Reproduction (`../evidence/UD-A/t02_enh_consistency.py.txt`, core):

```python
def check(label, cfg, launch):
    sim = EnhancedBallFlightSimulator(aero_config=cfg)
    tr = sim.simulate_trajectory(launch, max_time=12.0, dt=0.01)
    t = np.array([p.time for p in tr]); v = np.array([p.velocity for p in tr]); a = np.array([p.acceleration for p in tr])
    dv = np.gradient(v, t, axis=0)            # acceleration implied by the integrated trajectory
    i = slice(2, 40)
    rel = np.linalg.norm(dv[i]-a[i],axis=1)/np.linalg.norm(dv[i],axis=1)
```

Output (driver = 70 m/s, 12°, 2,700 rpm; wedge = 40 m/s, 30°, 9,500 rpm):

```
default config                         carry=229.553 m  max|a_rec - dv/dt|/|dv/dt| = 0.0001
drag_coefficient=0.25                  carry=201.832 m  ... = 0.1312
reynolds_correction_enabled=False      carry=229.553 m  ... = 0.2056
magnus_coefficient=0.10                carry=229.553 m  ... = 0.2031
lift_coefficient=0.0                   carry=229.553 m  ... = 0.0001
wedge, default config                  carry= 94.239 m  ... = 0.0215
```

## Why It Is Wrong

A trajectory sample's acceleration must satisfy **a** = d**v**/dt for the integrated state; the per-point force
breakdown is advertised as the forces acting on that trajectory. With the default configuration the wedge case is
already 2.15 % inconsistent because the recorded Magnus force is capped at C_L = 0.25 while the integrator uses 0.26.
Turning the Reynolds correction off or lowering `magnus_coefficient` leaves the carry unchanged to the millimetre
(229.553 m) while the recorded forces change by 20 %, so the configuration surface misreports what was simulated.
`model_metadata["cl_max"]` reports `min(0.26, magnus_coefficient)` = 0.25, not the 0.26 that was integrated.

## Impact

Every consumer of `EnhancedBallFlightSimulator` trajectories: `src/sim_run/golf_simulator_run.py:66` (the
`ud-sim-mcp` run path), `src/shared/python/golf_simulator/adapters/local.py:78`,
`src/tools/golf_simulation_suite/__main__.py:41`. Force/acceleration plots and any energy or work computed from
recorded forces are wrong by ~2 % for high-spin shots at defaults and by 13–21 % under non-default configuration;
users who disable the Reynolds correction or change the Magnus cap get an unchanged trajectory with no warning.

## Fix Specification

1. In `aerodynamics/_rust_facade.py` add `compute_force_components(spec, rel_velocity, spin) -> dict[str, np.ndarray]`
   returning `{"drag", "magnus", "total"}` computed by exactly the code now in the Python fallback
   (`_rust_facade.py:190-206`); make `_python_fallback_total` return `components["total"]` so there is one formula.
   When the Rust kernel is available, obtain the breakdown from the kernel as well (the crate already exposes a
   per-force result, `AeroForces {drag, lift, magnus}` from `compute_aero_forces`,
   `rust_core/upstream-physics/src/aerodynamics.rs:211-232`); if the PyO3 `AerodynamicsEngine` binding does not yet
   expose it, add that accessor in the same PR rather than re-deriving the split in Python.
2. In `ball_enhanced_simulator.py::_evaluate_step_forces` replace the `self._aero_engine.compute_forces(...)` branch
   with a call to a new private `_aero_force_components(velocity, spin, t, position)` that builds the same
   `AerodynamicsSpec` as `_default_force_provider` (extract the spec construction at `:192-209` into
   `_build_aero_spec()` and use it from both) and returns the components from step 1. Keep the `"lift"` key as a
   zero vector for schema compatibility.
3. Make the three knobs fail closed until they are implemented in both the Python fallback and the Rust kernel:
   in `EnhancedBallFlightSimulator.__init__`, raise `ValueError` if `aero_config.reynolds_correction_enabled is False`,
   or `aero_config.magnus_coefficient != MAX_LIFT_COEFFICIENT` (after step 4), or `aero_config.lift_coefficient`
   differs from its default, with a message naming the unsupported field. Do **not** silently accept them.
4. Remove the 0.25 / 0.26 split: set the `AerodynamicsConfig.magnus_coefficient` default
   (`aerodynamics/_config.py:59`) from `MAX_LIFT_COEFFICIENT`, and make `model_metadata["cl_max"]` report the value
   actually passed to the integrator.
5. Leave `AerodynamicsEngine`/`DragModel`/`MagnusModel` in place for their other callers but add to their class
   docstrings that they are not the flight integrator's model. Do not "fix" the mismatch by changing the Rust kernel
   constants or by loosening `tests/rust_bindings/test_aerodynamics_engine_parity.py` tolerances.
6. Update the flight chapter of `manuals/upstreamdrift` (calculation reference) to state the single force law and
   add a change fragment (`python3 shared_scripts/changes_fragment.py new --issue N --summary "..."`).

## Tests to Add

`tests/unit/physics/test_enhanced_force_consistency.py`:

- `test_recorded_acceleration_matches_integrated_velocity`: for driver (70 m/s, 12°, 2,700 rpm) and wedge
  (40 m/s, 30°, 9,500 rpm) at dt = 0.01 s, assert `max |a_rec − np.gradient(v, t)| / |dv/dt| < 2e-3` over samples
  2–40 (finite-difference truncation at dt = 0.01 s is ~1e-4; today the wedge gives 2.15e-2).
- `test_force_components_sum_to_mass_times_acceleration`: `drag + magnus + gravity == m·a` to 1e-12 N per point.
- `test_unsupported_aero_knobs_raise`: each of the three knobs set to a non-default value raises `ValueError`.
- `test_cl_max_metadata_equals_integrated_cap`: metadata `cl_max` equals `MAX_LIFT_COEFFICIENT`.

## Acceptance Criteria

- [ ] `t02_enh_consistency.py` reports ≤ 2e-3 for every supported configuration.
- [ ] No `AerodynamicsConfig` field can change recorded forces without changing the trajectory.
- [ ] One function computes drag and Magnus for both the RK4 derivative and the recorded breakdown.
- [ ] `ruff check`, `ruff format --check`, and the existing aerodynamics parity tests pass unchanged.

## Size and Dependencies

M. Independent of the other findings; do it before UD-A-03 (both touch `ball_enhanced_simulator.py`).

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
