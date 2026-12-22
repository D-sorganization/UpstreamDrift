# UD-G-13: Check Convergence of the Passive-Coordinate Equilibrium

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-13`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/motion_matching/passive_response.py` (lines 100-102, 57-72)

## Problem

`_equilibrium` finds the starting pose of the passive coordinates (a flexible shaft) by at most 20 Newton iterations with a forward-difference Jacobian, and returns whatever it has, converged or not. The tolerance is `1e-12` on a load in N·m and the finite-difference step is `1e-7`, so the last digits of convergence are not guaranteed, and nothing tells the caller when the target was missed. (The documented postcondition, passive rows of `M a + b` zero at every frame, still holds, because the passive accelerations are solved exactly afterwards; what is unverified is the initial condition.)

## Evidence

```python
# passive_response.py:60–72
    for _ in range(_EQUILIBRIUM_ITERATIONS):
        load = _static_load(adapter, idx, other, q, a)
        if np.abs(load).max() <= _EQUILIBRIUM_TOLERANCE:
            break
        ...
        q[idx] -= np.linalg.solve(jac, load)
    return q[idx]
```

There is no `else` branch, no residual returned, and no exception on a singular Jacobian other than NumPy's own.

## Why It Is Wrong

The start pose of the passive coordinates (a flexible shaft) sets the initial condition of the semi-implicit Euler integration that follows. An unconverged start injects a spurious oscillation at the shaft's natural frequency, which then appears in the passive rows and in `shaft_mismatch_n_m`.

## Impact

Low: with the default rigid or stiff shaft the Newton iteration very likely converges in a few steps. The gap matters for soft shafts or poor initial poses, where the failure would be silent.

## Fix Specification

1. After the loop, recompute the load. If its maximum absolute value exceeds a documented tolerance (keep `1e-12` as the target, and accept up to a scaled bound such as `1e-9 · max(1, |initial load|)`), raise `ArithmeticError` with the residual, matching how the pose closer fails.
2. Return the final residual to `passive_response` and expose it to the kinetic-match receipt as `passive_equilibrium_residual_n_m`.
3. Switch the Jacobian to central differences with the same step.
4. Do **not** raise the iteration cap to mask non-convergence.

## Tests to Add

- A stub adapter with a stiff nonlinear spring for which 20 iterations converge: assert the residual is reported and under tolerance.
- A stub adapter with no equilibrium (constant non-zero load): assert `ArithmeticError`.

## Acceptance Criteria

- [ ] A non-converged equilibrium raises.
- [ ] The receipt reports the equilibrium residual when passive coordinates exist.

## Size and Dependencies

S. None.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
