# UD-E-09: Do Not Report `success=True` When `redundancy.solve_frame` Stalls

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-09`                                                           |
| Severity                 | Medium                                                              |
| Category                 | numerical-method                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | None                                                                |
| Shares Files With        | None                                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/shared/python/myofullbody/attribution.py` (lines 61-69)
- `src/shared/python/myofullbody/redundancy.py` (lines 205-207, 206-207, 251-253)
- `src/shared/python/myofullbody/swing_pipeline.py` (lines 92-99)

## Problem

The projected-Newton solver documents `success` as "the projected-gradient residual is below `tol`". It
also sets `converged = True` whenever a line search produces no decrease. On random problems that branch
fires in about 40 % of cases while the documented residual is up to four orders of magnitude above `tol`
and the cost is up to 3 % above the optimum. The pipeline feeds this flag into the fail-closed
`qualification()` gate ("bounded least-squares did not converge on every frame"), which therefore cannot
trip on a stalled solve.

## Evidence

`redundancy.py:205-207`:

```
    Returns:
        A solution with ``success`` set when the projected-gradient residual is
        below ``tol``.  The two solvers agree to solver tolerance (tested).
```

`redundancy.py:251-253`:

```
        if improvement <= 1e-12 * (1.0 + f0):
            converged = True  # no representable decrease left (ill-conditioned tail)
            break
```

Reproduction (`../evidence/UD-E/repro_redundancy2.py.txt`; 300 random problems, 20–120 muscles, 3–19 coordinates, strengths
10–10^4 N, `reserve_weight = 100`; reference `scipy.optimize.lsq_linear(method="bvls")` on the stacked
system `[sqrt(w) G; I] a = [sqrt(w) b; 0]`):

```
success=True: 300 of 300 ; of those gap>1e-6: 125
reference BVLS gap max over all cases: 8.522853589543189e-08
among flagged-success-but-gap>tol: max |a - a_BVLS| = 0.004221133669660246  median = 0.00030043533875651063  max reserve diff [N m] = 0.03611315011477245  max rel cost excess = 0.029847959775199637
among success with gap<=tol: max |a - a_BVLS| = 2.2675207448888846e-07
```

## Why It Is Wrong

The problem is a strictly convex bounded quadratic programme with a unique minimiser. The reference meets
the documented criterion in every case (largest gap 8.5e-8), so the criterion is attainable and the cases
where the repo solver exceeds it are genuine non-convergence, not round-off: a strictly lower cost exists.
Declaring convergence without a residual check is exactly the pattern the gate is meant to catch.

## Impact

Activations differ from the optimum by up to 0.4 % of full activation and reserves by up to 0.04 N m in my
sample — small in absolute terms, so the main consequence is that the solver-convergence evidence in the
`QUALIFIED_SOFTWARE_ONLY` status is not evidence. The docstring's claim "the two solvers agree to solver
tolerance (tested)" is false for a large share of inputs.

## Fix Specification

1. Set `converged = True` only in the `gap.max() < tol` branch. In the stall branch set a local
   `stalled = True` and `break` without touching `converged`.
2. After the loop, if not converged, fall back to the exact solver: build `A = vstack([sqrt(w) * gain, eye(nm)])`,
   `b = concatenate([sqrt(w) * offset, zeros(nm)])`, call
   `scipy.optimize.lsq_linear(A, b, bounds=(0.0, 1.0), method="bvls", tol=1e-12, max_iter=10 * nm)`,
   recompute the gap for its solution and set `success = gap < tol`. (Measured cost at MyoFullBody size,
   416 muscles x 44 coordinates: 4.8 s per frame in SciPy, against 0.04 s for the Newton path.)
3. Return the number of fallback frames to the caller: add an optional field `method: str` (`"newton"` or
   `"bvls"`) to `FrameSolution` or return it alongside; have `swing_pipeline` write the count into its
   result next to `qualification`.
4. Correct the docstring sentence about agreement to describe the fallback.
5. Do not loosen `tol` and do not rescale the criterion so that the stalled cases pass.
6. Optional follow-up (separate PR): diagnose why the Armijo search fails (two-metric projection with a
   non-diagonal Newton step) and repair the step so the fallback becomes rare.

## Tests to Add

- `tests/unit/myofullbody/test_redundancy_solver_convergence.py`:
  - `test_success_implies_documented_gap`: the 300-problem generator above (`default_rng(1)`); for every case with `success`, the recomputed gap `< 1e-6`.
  - `test_agrees_with_bvls_reference`: `max |a - a_ref| < 1e-5` and relative cost excess `< 1e-9` in every case.
  - `test_fallback_is_reported`: at least one case reports `method == "bvls"` and the pipeline count matches.

## Acceptance Criteria

- [ ] `repro_redundancy2.py` prints `of those gap>1e-6: 0`.
- [ ] `qualification(..., solver_ok=False)` is reachable from `swing_pipeline` in a test that injects a non-convergent frame.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`repro_redundancy2.py.txt`](../evidence/UD-E/repro_redundancy2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
