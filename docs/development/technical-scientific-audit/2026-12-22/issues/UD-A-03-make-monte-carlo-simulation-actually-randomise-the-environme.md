# UD-A-03: Make `monte_carlo_simulation` Actually Randomise the Environment

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-03`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | implementation-bug                                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Confirmed by independent verifier                                                                 |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | `UD-A-01`                                                                                         |
| Related                  | `UD-A-04`                                                                                         |
| Shares Files With        | `UD-A-01`, `UD-A-10`, `UD-R-13`                                                                   |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

With 10 % density, 50 % wind-speed and 0.5 rad wind-direction randomisation enabled, eight samples gave one identical carry (211.879 m, standard deviation 0). With gusts on, results were identical whether randomisation was enabled or disabled, so `RandomizationConfig` has no effect at all; the existing variation test passes on gust noise only. Feeding sampled density and wind into the simulator directly gave a 9.6 m standard deviation, which is what users should see.

Medium rather than High: only tests call `monte_carlo_simulation`; nothing in `src/` does.

**Fix gaps:** when `track_altitude_density=True`, the integrator overwrites the engine's density at every step, so a sampled density set through the constructor would be lost. `temperature_variance` would also stay inert, because viscosity and density are not derived from temperature on this path.

## Locations

- `src/shared/python/physics/aerodynamics/_config.py`
- `src/shared/python/physics/aerodynamics/_engine.py` (lines 106-107)
- `src/shared/python/physics/aerodynamics/_environment.py` (lines 46-79)
- `src/shared/python/physics/ball_enhanced_simulator.py` (lines 180-182, 531-550, 531-558)

## Problem

`EnhancedBallFlightSimulator.monte_carlo_simulation` builds a fresh `EnvironmentRandomizer`, `WindModel` and
`AerodynamicsEngine` per sample but none of them influences the integration: randomisation is applied only when
`compute_forces(..., resample=True)` is called (it never is), the per-run `WindModel` is not the one the integrator
reads (`self._wind_model`), and `randomize_wind_config` / `randomize_temperature` are never called. Every sample
returns the same trajectory.

## Evidence

`ball_enhanced_simulator.py:531-550`:

```python
        for i in range(n_samples):
            # Create new randomizer with different seed for each run
            seed = (self._seed or 0) + i
            randomizer = EnvironmentRandomizer(self.randomization_config, seed=seed)
            wind_model = WindModel(self.wind_config, seed=seed)
            ...
            old_engine = self._aero_engine
            self._aero_engine = engine

            # Simulate
            traj = self.simulate_trajectory(launch, max_time, dt)
```

`_engine.py:106-107` (the only place randomisation is applied):

```python
        if resample and self.randomization:
            self._current_air_density = self.randomization.randomize_air_density(
```

Integrated force reads the original wind model, `ball_enhanced_simulator.py:180-182`:

```python
        wind = np.zeros(3, dtype=float)
        if self._wind_model is not None:
            wind = self._wind_model.get_wind_at(time, position)
```

Reproduction (`../evidence/UD-A/t01_mc.py.txt`):

```python
launch = LaunchConditions.from_user_units(70.0, 12.0, 0.0, 2700.0)
rc = RandomizationConfig(enabled=True, air_density_variance=0.10, wind_variance=0.5, wind_direction_variance=0.5, temperature_variance=10.0)
sim = EnhancedBallFlightSimulator(randomization_config=rc, wind_config=WindConfig(base_velocity=np.array([-5.0,0.0,0.0])), seed=42)
res = sim.monte_carlo_simulation(launch, n_samples=8, max_time=10.0)
c = np.array([r["carry_distance"] for r in res])
```

Output:

```
MC carries: [211.879126 211.879126 211.879126 211.879126 211.879126 211.879126 211.879126 211.879126]
MC carry std: 0.0  unique: 1
```

## Why It Is Wrong

A 10 % relative standard deviation in air density alone should move a 212 m carry by several metres between
samples; a 50 % spread in a 5 m/s headwind should move it by more. A Monte Carlo that returns zero spread is not
an uncertainty estimate. The existing test `tests/unit/test_enhanced_ball_flight.py::test_monte_carlo_results_have_variation`
only observes variation because it enables gusts, whose state is shared across samples; it does not exercise
`RandomizationConfig`. The config docstring also calls the parameters "variance" while `_environment.py:48`
(`std = base_density * self.config.air_density_variance`) uses them as a relative standard deviation.

## Impact

Any dispersion or confidence band derived from this API is identically zero (or gust noise only). There is no
caller in `src/` today (tests only), which limits the present blast radius, but the method is public API on the
simulator used by `ud-sim-mcp`.

## Fix Specification

1. In `monte_carlo_simulation`, per sample `i`:
   a. derive an independent generator: `ss = np.random.SeedSequence(self._seed).spawn(n_samples)[i]`
   (compute the spawn list once before the loop); pass an integer seed from `ss.generate_state(1)[0]` to
   `EnvironmentRandomizer` and `WindModel`;
   b. `density_i = randomizer.randomize_air_density(self.environment.air_density)`;
   c. `wind_cfg_i = randomizer.randomize_wind_config(self.wind_config)`; `wind_i = WindModel(wind_cfg_i, seed=...)`;
   d. build the engine with `air_density=density_i` and `wind_model=wind_i`;
   e. swap **both** `self._aero_engine` and `self._wind_model` inside `try: ... finally:` and restore both.
2. Confirm the integrated force uses `density_i`: `_default_force_provider` reads
   `self._aero_engine._current_air_density` (`:186-190`), so setting it via the engine constructor is sufficient;
   add an explicit public accessor on `AerodynamicsEngine` (`current_air_density`) and use it instead of `getattr`
   on a private attribute.
3. Add `"sampled_air_density"` and `"sampled_wind_base"` to each returned analysis dict so the draw is auditable.
4. Rename nothing, but fix the `RandomizationConfig` docstring (`aerodynamics/_config.py`) to say the `*_variance`
   fields are relative standard deviations (or absolute, for temperature in K and direction in rad), matching
   `_environment.py:46-79`.
5. Do not call `compute_forces(resample=True)` inside the RK4 loop — that would resample density at every stage
   and make the ODE discontinuous.
6. If UD-A-01 is implemented first, the per-sample wind/density must flow through `_build_aero_spec()`.

## Tests to Add

`tests/unit/test_enhanced_ball_flight.py` (extend the Monte Carlo class):

- `test_monte_carlo_density_randomisation_changes_carry`: `air_density_variance=0.10`, no wind, no gusts,
  `n_samples=16`, seed 42 → `np.std(carries) > 1.0` m and `len(set(carries)) == 16`.
- `test_monte_carlo_wind_randomisation_changes_carry`: steady 5 m/s headwind, `wind_variance=0.5`, density
  variance 0 → `np.std(carries) > 1.0` m.
- `test_monte_carlo_is_reproducible`: same seed twice → identical carry lists; different seed → different lists.
- `test_monte_carlo_restores_state`: `sim._aero_engine` and `sim._wind_model` are the original objects afterwards,
  including when `simulate_trajectory` raises (use a launch that triggers a validation error).
- `test_disabled_randomisation_gives_identical_runs`: `enabled=False` → all carries equal.

## Acceptance Criteria

- [ ] `t01_mc.py` prints 8 distinct carries with a standard deviation above 1 m.
- [ ] Sampled density and wind are reported per run and reproduce from the seed.
- [ ] Simulator state is restored after the loop even on exception.

## Size and Dependencies

S–M. After UD-A-01 (same file). UD-A-04 changes `WindModel` internals but not its constructor.

## Reproduction Scripts

- [`t01_mc.py.txt`](../evidence/UD-A/t01_mc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
