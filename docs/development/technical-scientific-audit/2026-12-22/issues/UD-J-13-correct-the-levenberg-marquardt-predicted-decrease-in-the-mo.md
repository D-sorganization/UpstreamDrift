# UD-J-13: Correct the Levenberg–Marquardt Predicted Decrease in the MOSAIC Outer Solve

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-13`                                                                                               |
| Severity                 | Low                                                                                                     |
| Category                 | numerical-method                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | S                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 3                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | None                                                                                                    |
| Shares Files With        | None                                                                                                    |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/shared/python/estimation/mosaic/outer_solve.py` (lines 259-264, 526, 526-527)

## Problem

The module's cost is `F = rᵀr` (no factor ½), with `H = JᵀJ` and `g = Jᵀr`. The model decrease for the damped
step is then `hᵀ(μDh − g)`, but the code multiplies it by ½, so the gain ratio is twice its true value. The
Nielsen damping update and the stall test both use the halved quantity.

## Evidence

`outer_solve.py:526-527`:

```python
    predicted = 0.5 * float(step @ (damping * scale * step - gradient))
    rho = (ev.cost - candidate.cost) / max(predicted, np.finfo(float).tiny)
```

`../evidence/UD-J/run.sh.txt r11_lm_gain.py` (calls the repository's `_try_step` on an exactly linear residual, for which the
Gauss–Newton model is exact and ρ must be 1):

```
damping= 1.0e-06  actual decrease= 90.279491  'predicted'= 45.139746  rho=2.000000  (exact model => 1)
damping= 1.0e+02  actual decrease=  2.824382  'predicted'=  1.412191  rho=2.000000  (exact model => 1)
true rho 0.30 -> code rho 0.60 -> damping multiplied by 0.992 (decrease)  vs correct 1.064 (increase)
```

## Why It Is Wrong

`F(x + h) ≈ F + 2hᵀg + hᵀHh`; with `(H + μD)h = −g`, `F − model = −2hᵀg − hᵀHh = hᵀ(μDh − g)`. The ½ belongs to
the convention `F = ½rᵀr` (Madsen, Nielsen and Tingleff, _Methods for Non-Linear Least Squares Problems_,
2004, eq. 3.14), which this module does not use.

## Impact

Damping is relaxed when the true gain ratio is between 0.25 and 0.5 (where the standard rule increases it), and
steps with true ρ just above 0 are treated as ρ up to 2× better. The stall test at line 563 compares half the
predicted decrease with the tolerance. Convergence is still guarded by actual cost decrease, so the effect is
on iteration counts and robustness in poorly conditioned stages, not on the converged estimate.

## Fix Specification

1. `outer_solve.py:526`: `predicted = float(step @ (damping * scale * step - gradient))`.
2. Add a comment stating the cost convention (`F = rᵀr`, `H = JᵀJ`, `g = Jᵀr`).
3. Re-run the MOSAIC unit tests; if a receipt pins iteration counts, regenerate it with the repository's
   generator and record the before/after counts in the PR. Do not change tolerances.

## Tests to Add

`tests/unit/estimation/mosaic/test_outer_solve.py::test_gain_ratio_is_one_for_linear_residual`: monkeypatch
`_evaluate` with the linear residual of `r11`; assert `rho == pytest.approx(1.0, abs=1e-9)` for dampings
`1e-6, 1e-2, 1, 100`.

## Acceptance Criteria

- [ ] Gain ratio equals 1 to 1e-9 on a linear residual.
- [ ] Planar oracle tests still pass without tolerance changes.

## Size and Dependencies

S. Independent.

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
