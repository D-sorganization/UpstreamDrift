# UD-O-19: Complete the Active-Set Logic of `NullspaceQPSolver` or Stop It Reporting Success

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-19`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | numerical-method                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | referenced in code as issue #8022 (a different defect — dropped inequalities — fixed)        |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/control/whole_body/qp_solver.py` (lines 553-584, 573-581, 684-696)

## Problem

For box-bounded problems the fallback solver pins the worst-violating variable at its bound and re-solves, but
it never checks multiplier signs and never releases a pinned variable. A bound that was violated by an early
iterate but is inactive at the optimum stays pinned. The solver then returns a feasible but non-optimal point
with `success=True`.

## Evidence

`qp_solver.py:573-581`:

```python
        for _ in range(n + 1):
            x, dual = self._solve_kkt(problem, pinned)
            index, value = self._worst_bound_violation(x, problem, pinned)
            if index is None or value is None:
                status = "KKT solved" if problem.A_eq is not None else "Direct solve"
                if pinned:
                    status = f"{status} ({len(pinned)} bound(s) active)"
                return x, dual, status
            pinned[index] = value
```

Reproduction `../evidence/UD-O/qp_repro.py.txt` (300 random strictly convex 3-variable QPs with bounds [−1, 1], reference
from SciPy L-BFGS-B):

```
random bounded QPs tried: 300; solver reported success but was suboptimal by >1e-6 in 13 cases
worst case: H =
 [[ 3.23573 -1.00448 -1.72204]
 [-1.00448  1.77861  0.0667 ]
 [-1.72204  0.0667   1.23801]]
 g = [-6.02491 -3.87017  2.22429]
 repo x  = [1. 1. 1.]  cost = -7.204446850412377  status: Direct solve (3 bound(s) active)  success: True
 true x* = [ 1.       1.      -0.45957]  cost = -8.523136405507625
 cost gap = 1.318689555095248
```

Refutation attempt: `create_default_solver()` (`qp_solver.py:684-696`) returns the SciPy SLSQP solver whenever
SciPy is importable, so this solver is used only as a fallback or when requested explicitly — hence Medium.

## Why It Is Wrong

Optimality of a bound-constrained QP requires the KKT sign conditions: at a variable pinned to its upper
bound the multiplier `λ_i = −(Hx + g)_i` must be ≥ 0 (≤ 0 gradient pushing outward), at a lower bound the
reverse. A primal active-set method must drop a constraint whose multiplier has the wrong sign and continue
(Nocedal & Wright, _Numerical Optimization_, 2nd ed., Algorithm 16.3).

## Impact

When the fallback is active (no SciPy, or `NullspaceQPSolver()` passed explicitly), about 4 % of small random
problems — and in WBC use, any step where an acceleration or force bound is transiently violated — return
non-optimal accelerations/forces flagged as optimal.

## Fix Specification

1. After a KKT solve with no primal violation, compute the reduced gradient `r = H x + g + A_eqᵀ ν` on the
   pinned indices. For each pinned index `i`: at an upper bound require `r_i ≤ tol`; at a lower bound require
   `r_i ≥ −tol` (`tol = 1e-9·(1+‖g‖)`). If any pinned variable violates its sign condition, release the one
   with the largest violation and re-solve; otherwise return.
2. Move along the segment from the previous feasible iterate to the new KKT point and pin the first bound hit
   (ratio test) instead of pinning the worst violation of an infeasible point; this is the standard primal
   active-set step and guarantees monotone cost decrease.
3. Cap iterations at `10·n` and, if the cap is reached or cycling is detected (a repeated working set), return
   `success=False` with status `"active-set did not converge"`. `_final_acceptance_failure` must also check
   the multiplier signs.
4. Track which bound (lower/upper) each pinned index sits on (`dict[int, tuple[float, int]]`).

## Tests to Add

`tests/robotics/test_nullspace_qp_active_set.py`:

- `test_random_box_qps_match_reference`: 300 seeded random problems (generator from `qp_repro.py`), compare
  cost with `scipy.optimize.minimize(method="L-BFGS-B")` to 1e-7; skip if SciPy missing.
- `test_known_release_case`: the H, g above → `x* = [1, 1, −0.45957]` (tolerance 1e-4).
- `test_with_equality_constraints`: add `x_0 + x_1 + x_2 = 0.5`; compare with SLSQP.
- `test_reports_failure_on_iteration_cap` (monkeypatch the cap to 1).

## Acceptance Criteria

- [ ] `qp_repro.py` reports 0 suboptimal successes.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`qp_repro.py.txt`](../evidence/UD-O/qp_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
