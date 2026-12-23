# UD-A-04: Replace the Gust Accumulator With A Step-Independent Poisson Process

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-04`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | numerical-method                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | None                                                                                              |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/aerodynamics/_config.py` (lines 112)
- `src/shared/python/physics/aerodynamics/_wind.py` (lines 139-160, 153-157)

## Problem

`WindModel._maybe_spawn_gust` is documented as a Poisson process with rate `gust_frequency` [Hz], but its spawn
probability at each call is `gust_frequency × (time since the last spawn)`, tested at every call. The hazard grows
linearly with elapsed time, so the mean inter-arrival is ≈ `sqrt(π·dt / (2·f))`, which depends on the integrator
step and on how many times per step the wind is queried. With the default 0.1 Hz the realised rate is 0.8–3.6 Hz.

## Evidence

`_wind.py:153-157`:

```python
        self._dt_accumulator += dt
        spawn_probability = self.config.gust_frequency * self._dt_accumulator

        if self._rng.random() < spawn_probability:
            self._dt_accumulator = 0.0
```

`_config.py:112`, `:122`: `gust_frequency: Average gust frequency [Hz]`, default `0.1`.
Reproduction (`../evidence/UD-A/t03_gusts.py.txt`; base wind 5 m/s, `gust_frequency=0.1`, `gust_intensity=0.3`,
`gust_duration_mean=2.0`, 1,000 s, mean of 5 seeds):

```
dt= 0.100s  gusts in 1000s: mean    821.0  (documented 0.1 Hz -> 100);  realised rate = 0.821 Hz;  mean wind_x = 6.120 m/s (base 5.0)
dt= 0.010s  gusts in 1000s: mean   2550.0  (documented 0.1 Hz -> 100);  realised rate = 2.550 Hz;  mean wind_x = 8.510 m/s (base 5.0)
dt= 0.005s  gusts in 1000s: mean   3587.0  (documented 0.1 Hz -> 100);  realised rate = 3.587 Hz;  mean wind_x = 9.950 m/s (base 5.0)
theory for accumulator scheme: mean inter-arrival = sqrt(pi*dt/(2 f)) -> [1.253, 0.396, 0.28] s
```

## Why It Is Wrong

For a Poisson process of rate λ the probability of an event in a short interval Δt is λ·Δt, independent of the
time since the last event, and the count over T has mean λT (here 100) regardless of Δt. With the accumulator the
survival function after k checks is Π(1 − λ·j·Δt) ≈ exp(−λΔt·k²/2), a Rayleigh law whose mean is
`sqrt(π Δt / (2λ))`; the measured rates match that expression. The gusts overlap, so the mean wind rises from
5 to 6.1–10 m/s as the step shrinks. Because the wind object is also queried at each RK4 stage and again when
recording, the realised wind depends on call order — refining the time step changes the physics, not just the error.

## Impact

Any run with `gusts_enabled=True` (off by default; no `src/` caller enables it today) gets 8–36× too many gusts,
a 20–100 % bias in mean wind speed and results that do not converge under step refinement. The Rust wind model
deliberately has no gusts, so the Python/Rust paths also diverge here.

## Fix Specification

1. In `WindModel.__init__` add `self._next_gust_time: float | None = None`.
2. Rewrite `_maybe_spawn_gust(t)`:
   - if `gust_frequency <= 0`: return;
   - on first call set `self._next_gust_time = t + self._rng.exponential(1.0 / self.config.gust_frequency)`;
   - `while t >= self._next_gust_time:` spawn one gust whose start time is `self._next_gust_time` (not `t`), using
     the existing duration/intensity sampling, then advance
     `self._next_gust_time += self._rng.exponential(1.0 / self.config.gust_frequency)`.
   - Remove `_dt_accumulator` and `_last_check_time`.
3. Calls with a time earlier than the latest queried time (RK4 stages step back by dt/2) must not spawn or delete
   gusts: evaluate active gusts purely from the stored list of `(start, duration, vector)` so that
   `get_wind_at(t, x)` is a pure function of `t` once the schedule up to `t` exists.
4. Fix the docstring to state the process and its parameters; keep `gust_frequency` in Hz.
5. Do not "calibrate" `gust_frequency` to hide the bias, and do not move gust spawning into the simulator loop.

## Tests to Add

`tests/unit/test_aerodynamics.py` (or a new `tests/unit/physics/test_wind_gust_process.py`):

- `test_gust_rate_is_step_independent`: for dt in (0.1, 0.01, 0.005), T = 1,000 s, f = 0.1 Hz, 5 seeds →
  each count within 100 ± 40 (4σ of Poisson(100)); today 821–3,587.
- `test_gust_schedule_identical_across_step_sizes`: same seed, dt = 0.1 and 0.01 → identical lists of gust start
  times.
- `test_wind_is_pure_function_of_time`: query t = 1.0, 2.0, then 1.0 again → first and third results equal.
- `test_mean_wind_is_step_independent`: mean along-wind speed over 1,000 s at dt = 0.1 s and dt = 0.005 s agree
  within 5 % for the same seed (today 6.12 vs 9.95 m/s).

## Acceptance Criteria

- [ ] `t03_gusts.py` reports ≈ 100 gusts at all three step sizes.
- [ ] Trajectories with gusts enabled converge as dt → 0 (carry difference between dt = 0.01 and 0.005 below 0.05 m for a fixed seed).
- [ ] `_wind.py` contains no accumulator-based probability.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`t03_gusts.py.txt`](../evidence/UD-A/t03_gusts.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
