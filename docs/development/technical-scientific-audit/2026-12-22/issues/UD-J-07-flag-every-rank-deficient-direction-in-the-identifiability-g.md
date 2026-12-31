# UD-J-07: Flag Every Rank-Deficient Direction in the Identifiability Gate and Scale the Probe

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-07`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | numerical-method                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | None                                                                                                    |
| Shares Files With        | None                                                                                                    |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/shared/python/estimation/identifiability.py` (lines 216-217)
- `tests/unit/estimation/test_non_finite_and_gate.py` (lines 139-193)

## Problem

The gate flags a parameter only when a null vector has a component above `alignment = 0.5` on it. A null
direction spread evenly over `k ≥ 5` parameters has components `1/√k < 0.5`, so nothing is flagged: policy
`"raise"` returns normally and `"lock"` locks nothing although `rank < n_free`. Separately, the SVD is taken
on the raw Jacobian, so the verdict changes with the unit of a parameter.

## Evidence

`identifiability.py:339-341`:

```python
        for index, name in enumerate(names):
            if abs(float(vector[index])) > alignment and name not in flagged:
                flagged.append(name)
```

`../evidence/UD-J/run.sh.txt r03_estimation_gates.py` (residual depends only on differences `p_i − p_0`; common mode is exactly
unobservable):

```
k=4: raised UnidentifiableParametersError (correct)
k=5: rank=4 of 5; flagged=()  -> policy 'raise' did NOT raise
k=8: rank=7 of 8; flagged=()  -> policy 'raise' did NOT raise
=== G2. gate verdict depends on the unit of a parameter (same physics) ===
x unit scale=1: singular values=[3.3409995  2.19948229], rank=2, flagged=()
x unit scale=0.001: singular values=[2.23606802 0.00328634], rank=2, flagged=()
x unit scale=1e-07: singular values=[2.23606798e+00 3.28633535e-07], rank=1, flagged=('x',)
```

Refutation attempt: `test_non_finite_and_gate.py:139-193` covers only a parameter absent from the residual
(null vector aligned with one axis).

## Why It Is Wrong

Non-identifiability is a property of the subspace: if `rank < n_free`, some combination is unobservable and
the solve must be refused or constrained regardless of how the null vector is distributed. Typical golf
examples are exactly of the spread kind (a common scale of all segment lengths against camera distance; total
mass against all joint torques). Rank decisions on an unscaled Jacobian are not invariant to units; standard
practice scales columns by parameter range or prior SD.

## Impact

`solve_single_trial_map` and `solve_multi_trial_map` under gate policies `"raise"` and `"lock"`: a confounded
problem proceeds to the optimiser and returns a point on the null manifold determined by the initial guess.

## Fix Specification

1. In `gate_shared_parameters`, scale the probe Jacobian columns by `upper − lower` of each free
   `SharedParameterSpec` (fall back to `max(|initial|, 1)` if a bound is infinite) before the SVD; store both
   scaled singular values and the scale vector in the report.
2. After computing `rank`: if `rank < len(names)`, the problem is unidentifiable. Under `"raise"`, raise
   `UnidentifiableParametersError` always, listing for each null vector the parameters whose scaled
   component magnitude is at least `0.5 × max component` of that vector.
3. Under `"lock"`, lock exactly `n − rank` parameters: for each null vector in turn (ordered by singular
   value), lock the not-yet-locked parameter with the largest scaled component, then re-project the
   remaining null vectors on the complement (greedy column-pivot selection). Re-run the SVD on the remaining
   columns and assert full rank; if not, raise.
4. Keep `alignment` only as the reporting threshold of `flagged_parameters` under `"warn"`.
5. Document in `IdentifiabilityGateOptions` that the probe holds the trajectory at the initial guess and that
   `relative_tolerance` applies to the range-scaled Jacobian.

## Tests to Add

`tests/unit/estimation/test_non_finite_and_gate.py`:

- `test_spread_null_direction_raises` for k = 5 and k = 8 with the residual of `r03`.
- `test_lock_policy_restores_full_rank_for_spread_null`: after locking, the reduced Jacobian has rank
  `n_free − 1` = number of remaining parameters.
- `test_gate_verdict_invariant_to_parameter_units`: scale 1, 1e-3, 1e-7 with bounds scaled accordingly give
  the same `rank` and `flagged_parameters`.

## Acceptance Criteria

- [ ] `rank < n_free` always raises under `"raise"`.
- [ ] `"lock"` leaves a full-rank reduced problem or raises.
- [ ] The verdict is unchanged when a parameter and its bounds are rescaled.

## Size and Dependencies

M (about 150 lines). Independent.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
