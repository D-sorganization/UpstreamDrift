# UD-E-15: Read Leg Muscle Capacity Away From the Millard Minimum-Activation Clamp

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-15`                                                           |
| Severity                 | Low                                                                 |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 3                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | None                                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/musculoskeletal_static_opt.py` (lines 112-125, 113-118)
- `src/engines/physics_engines/opensim/python/spine/static_optimization.py` (lines 408-427, 85-86)

## Problem

`MuscleBasis.evaluate` takes the force at `setActivation(0.0)` as "passive" and the difference to the force
at activation 1 as "active". `Millard2012EquilibriumMuscle` clamps activation to its minimum (0.01), so the
"passive" value contains 1 % of the active capacity and "active" is 99 % of it.

## Evidence

`musculoskeletal_static_opt.py:113-118`:

```
        for muscle in self.muscles:
            muscle.setActivation(self.state, 0.0)
        self.model.realizeDynamics(self.state)
        passive = np.array([m.getActuation(self.state) for m in self.muscles])
        for muscle in self.muscles:
            muscle.setActivation(self.state, 1.0)
```

Reproduction (`../evidence/UD-E/repro_minact.py.txt`, rigid-tendon Millard muscle, no passive force at this length):

```
ignore_activation_dynamics = False  ignore_tendon_compliance = True  minimum activation = 0.01
setActivation(0.00): getActivation=0.0100  actuation=0.253336 N  active-along-tendon=0.253336  passive-along-tendon=0.000000
setActivation(1.00): getActivation=1.0000  actuation=25.333594 N  active-along-tendon=25.333594  passive-along-tendon=0.000000
true linear model F = P + a*A from a=0.5,1.0: P = 0.000000  A = 25.333594  -> repo passive is P + 0.0100*A; repo active is 0.9900*A
```

## Why It Is Wrong

The static-optimisation model is `F = P + a A`. With the clamped read the model becomes
`F = (P + 0.01 A) + 0.99 a A`, which is exact only at `a = 1` and at the clamp, and 0.5 % of `A` high at
`a = 0.5`. The spine module in the same package already avoids this by sampling at 0.5 and 1.0.

## Impact

Up to 1 % of each muscle's capacity is booked as passive force and cannot be switched off by the optimiser;
activations are biased by up to 0.01. Small, but it is a systematic bias with an in-repo correct pattern.

## Fix Specification

1. In `MuscleBasis.evaluate` sample `F_half` at activation 0.5 and `F_full` at 1.0; set
   `active = np.maximum(2.0 * (F_full - F_half), 0.0)` and `passive = np.maximum(F_full - active, 0.0)`.
2. Reuse the helper the spine module uses if it is importable without a cycle (`spine/static_optimization.py:408-427`); otherwise copy the two-point logic and cite the line.
3. Add a sentence to the docstring: "activation 0 is not used because Millard2012EquilibriumMuscle clamps it to 0.01".

## Tests to Add

- `tests/unit/engines/opensim/test_muscle_basis_linear_model.py` (`requires_opensim`): on the one-muscle pendulum, `passive == getPassiveFiberForceAlongTendon` to 1e-9 and `active == F(1) - passive` to 1e-9; `passive + 0.3 * active == getActuation` at activation 0.3 to 1e-9.

## Acceptance Criteria

- [ ] `passive` is 0.0 (not 0.253) for the reproduction state.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`repro_minact.py.txt`](../evidence/UD-E/repro_minact.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
