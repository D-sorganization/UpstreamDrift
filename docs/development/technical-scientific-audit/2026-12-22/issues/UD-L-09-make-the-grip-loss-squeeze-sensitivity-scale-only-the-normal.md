# UD-L-09: Make the Grip-Loss Squeeze Sensitivity Scale Only the Normal Force

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-09`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | `UD-L-07`                                                                                                 |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-10`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/grip_contact/grip_loss_evaluator.py` (lines 90-100, 98-99)

## Problem

`_scale_loads` implements "squeeze harder/softer" by multiplying both the normal force and the tangential force by
`squeeze_scale`. The Coulomb margin `(μ f_n − f_t)/(μ f_n)` is invariant under that common scaling, so every
`squeeze_scale` row of the sensitivity table is identical (only the absolute normal floor can change a row).

## Evidence

`grip_loss_evaluator.py:98-99`:

```python
        normal_force_n=np.asarray(loads.normal_force_n, float) * squeeze_scale,
        tangential_force_n=np.asarray(loads.tangential_force_n, float) * squeeze_scale,
```

Reproduction (`../evidence/UD-L/grip_loss.py.txt`, part 1): one pad, 100 N normal, tangential demand ramping 0 → 120 N over 0.2 s,
μ = 0.8.

```python
thr = GripBreakawayThresholds(slip_enter_margin=0.0, slip_exit_margin=0.1, release_enter_margin=-0.2,
                              min_slip_dwell_s=0.0, min_release_dwell_s=0.0)
t = np.linspace(0.0, 0.2, 201)
loads = GripLoadSeries("demo", "demo", ("lead:0",), t, np.full((201, 1), 100.0), np.linspace(0, 120, 201)[:, None])
ev = GripLossEvaluator(GripLossPhysicsConfig(friction=0.8, normal_floor_n=1.0, thresholds=thr))
rep = ev.evaluate_with_sensitivity(loads, friction_scales=[1.0], squeeze_scales=[0.25, 0.5, 1.0, 2.0, 4.0])
for row in rep.sensitivity: print(row)
```

Actual output:

```text
{'friction_scale': 1.0, 'squeeze_scale': 0.25, 'first_slip_s': 0.134, 'first_release_s': 0.16}
{'friction_scale': 1.0, 'squeeze_scale': 0.5, 'first_slip_s': 0.134, 'first_release_s': 0.16}
{'friction_scale': 1.0, 'squeeze_scale': 1.0, 'first_slip_s': 0.134, 'first_release_s': 0.16}
{'friction_scale': 1.0, 'squeeze_scale': 2.0, 'first_slip_s': 0.134, 'first_release_s': 0.16}
{'friction_scale': 1.0, 'squeeze_scale': 4.0, 'first_slip_s': 0.134, 'first_release_s': 0.16}
```

## Why It Is Wrong

The tangential demand on the grip is set by the club's inertial loads (what the hands must transmit to produce the
recorded motion); squeezing harder raises the normal force and therefore the friction capacity `μ f_n`, not the
demand. Expected for this case: slip when `f_t = μ·s·100 N`, i.e. at `t = 0.2·(80 s/120)`: 0.033 s (s = 0.25),
0.067 s (0.5), 0.133 s (1.0), never (2.0 and 4.0, capacity 160 N and 320 N exceed the 120 N peak).

## Impact

The offline grip-loss report's `--sensitivity-squeeze` rows show no dependence on squeeze, which a reader will take
as "grip pressure does not matter for slip onset" — the opposite of the physics the module is meant to expose.

## Fix Specification

1. In `_scale_loads` multiply only `normal_force_n` by `squeeze_scale`; leave `tangential_force_n` unchanged.
   State in the docstring that the tangential series is treated as externally imposed demand.
2. If the tangential series was recorded from a simulation in which friction saturated (`tangential_source ==
"recorded"`, see UD-L-07), the demand is under-estimated wherever the recorded pad was already slipping; add that
   caveat to the report text and prefer the estimated-demand series for sensitivity rows.
3. Do NOT also scale the friction coefficient here — that is the separate `friction_scale` axis.

## Tests to Add

`tests/unit/grip_contact/test_grip_loss_sensitivity.py::test_squeeze_scale_changes_slip_onset`: the case above;
assert `first_slip_s` ≈ 0.033, 0.067, 0.133 (± one sample, 0.001 s) for s = 0.25, 0.5, 1.0 and `None` for 2.0, 4.0.
`test_tangential_unchanged_by_squeeze`: `_scale_loads(loads, 2).tangential_force_n` equals the input.

## Acceptance Criteria

- [ ] Sensitivity rows differ across `squeeze_scale` and match the closed-form onset times above.
- [ ] `tangential_force_n` is not modified by `_scale_loads`.

## Size and Dependencies

S (<60 lines). After UD-L-07 (shares `GripLoadSeries`).

## Reproduction Scripts

- [`grip_loss.py.txt`](../evidence/UD-L/grip_loss.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
