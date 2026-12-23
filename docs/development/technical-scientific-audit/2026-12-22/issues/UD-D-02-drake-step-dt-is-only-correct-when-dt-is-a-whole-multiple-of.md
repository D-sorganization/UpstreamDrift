# UD-D-02: Drake `step(dt)` Is Only Correct When `dt` Is a Whole Multiple of the Plant Period

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-02`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | numerical-method                                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-01`, `UD-D-05`                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/api/routes/simulation_ws.py` (lines 557-563)
- `src/api/services/simulation_service.py`
- `src/engines/physics_engines/drake/python/drake_physics_engine.py` (lines 98)
- `src/sim_run/engine_run.py` (lines 89)
- `src/sim_run/worker.py` (lines 53)

## Problem

The engine builds a discrete `MultibodyPlant` with a 1 ms update period, then implements `step(dt)` as
`simulator.AdvanceTo(t + dt)` for arbitrary `dt`. A discrete plant only changes state at multiples of its period.
For `dt` below the period the state jumps a full period on the first call and then freezes; for non-integer
multiples the state corresponds to a different time than `get_time()` reports.

## Evidence

```python
214:     def step(self, dt: float | None = None) -> None:
...
221:         current_time = self.context.get_time()
222:         step_size = dt if dt is not None else self.plant.time_step()
223:         self.simulator.AdvanceTo(current_time + step_size)
```

`../evidence/UD-D/t02_drake_step_control.py.txt`, `dp_undamped.urdf`, `q0 = [0.7, -0.4]`, `v0 = 0`, default engine:

```
== A. step(dt) with dt smaller than the plant's discrete period (default engine, time_step=0.001)
  after step 1: t=0.00025 q=[ 0.69999066 -0.3999819 ] v=[-0.00933526  0.01810341]
  after step 2: t=0.00050 q=[ 0.69999066 -0.3999819 ] v=[-0.00933526  0.01810341]
  after step 3: t=0.00075 q=[ 0.69999066 -0.3999819 ] v=[-0.00933526  0.01810341]
  after step 4: t=0.00100 q=[ 0.69999066 -0.3999819 ] v=[-0.00933526  0.01810341]
== B. step(dt) with dt = 2.5 plant periods
  t = 0.0025 state [ 0.69994399 -0.39989138] [-0.0280055   0.05430969]
  pinocchio same dt    0.0025 [ 0.69997083 -0.39994343] [-0.02333802  0.0452584 ]
```

In A the velocity after the first 0.25 ms call is already the full 1 ms value. In B the Drake velocity at reported
`t = 2.5 ms` is 20 % larger than Pinocchio's (it is the 3 ms state).

Callers pass caller-chosen step sizes to an engine built with no arguments (`engine_run.py:89`
`return engine_type(), version, adapter.extension`; `:126` `engine.step(timestep)`), and
`simulation_ws.py:557-563` deliberately issues a shorter "remainder" final step (`final_step_dt`).

Refutation attempt: default step sizes (`_DEFAULT_TIMESTEP = 0.001`, `sim_run/worker.py:53`; `timestep or 0.001` in
`simulation_service.py`) equal the plant period, so default runs are unaffected. The defect needs a non-default
`timestep` or a remainder step.

## Why It Is Wrong

`_simulation_interface.py:107-126` states the postcondition of `step(dt)`: "get_time() increased by dt; State
updated according to dynamics". For a discrete Drake plant the state update happens only at `k · time_step`.

## Impact

A `sim_run` or API rollout on Drake with `timestep` ≠ k·1 ms writes rows whose time column advances by `timestep`
but whose state is either frozen or belongs to a later instant, and records `"timestep_s": timestep` in the
manifest. Cross-engine trajectory comparisons at such a step size attribute the offset to engine disagreement.

## Fix Specification

1. In `DrakePhysicsEngine.step`, after resolving `step_size`, read `period = self.plant.time_step()`.
2. If `period > 0`: compute `n = step_size / period`. If `round(n) < 1` or
   `abs(n - round(n)) > 1e-9 * max(1.0, abs(n))`, raise `ValueError` naming both numbers, e.g.
   `"dt=0.00025 is not a positive whole multiple of the Drake plant period 0.001; construct the engine with time_step=dt or time_step=0.0"`.
3. If `period == 0` (continuous plant): keep the current `AdvanceTo`.
4. Give callers a way to match the plant to the requested step: add an optional `engine_kwargs` to
   `sim_run.engine_run._load_engine` and pass `{"time_step": timestep}` for the `drake` adapter in `run_engine`; do
   the same where `simulation_service` and `sim_run/worker.py` construct engines.
5. In `simulation_ws.py`, when the engine is Drake with a discrete plant, drop the remainder step (or round the
   step count) rather than issuing a non-multiple `final_step_dt`; report the actual simulated end time.
6. Add `plant_time_step_s` to the `sim_run` manifest `parameters` for Drake so the recorded step is the one used.

## Tests to Add

- `tests/engines/drake/test_drake_step_period.py` (`unit`, `requires_drake`):
  - `test_step_rejects_sub_period_dt`: default engine, `step(0.00025)` raises `ValueError`.
  - `test_step_rejects_non_integer_multiple`: `step(0.0025)` raises.
  - `test_step_accepts_integer_multiple`: `step(0.002)` advances time by 0.002 and state equals two `step(0.001)` calls.
  - `test_engine_built_with_requested_period`: `DrakePhysicsEngine(time_step=0.00025)`; four steps of 0.25 ms give
    four distinct states.
- `tests/unit/sim_run/` (existing layout): a Drake `run_engine` with `timestep=0.0005` produces strictly changing
  velocity rows (`requires_drake`).

## Acceptance Criteria

- [ ] No Drake `step(dt)` call can return with `get_time()` advanced and state unchanged while `v̇ ≠ 0`.
- [ ] `sim_run` Drake rollouts at 0.5 ms and 2 ms have per-row state changes consistent with the recorded step.
- [ ] Manifest records the plant period actually used.

## Size and Dependencies

S–M (step guard is 10 lines; plumbing the period through three callers is the bulk). Independent.

## Reproduction Scripts

- [`t02_drake_step_control.py.txt`](../evidence/UD-D/t02_drake_step_control.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
