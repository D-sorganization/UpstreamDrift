# UD-J-06: Stop the Default Regularisation From Masking Rank-Deficient Multi-Trial Covariances

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-06`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | numerical-method                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation  |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | None                                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | referenced in code as issue #11548 (the fail-closed behaviour it introduced is what the default defeats) |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/estimation/fit_uncertainty.py` (lines 202-209, 204)
- `src/shared/python/estimation/multi_trial.py` (lines 120, 287, 580-583)
- `tests/unit/estimation/test_multi_trial_map.py` (lines 482)

## Problem

`_marginal_shared_block` documents "Rank deficiency fails closed" (NaN and status `"rank_deficient"`), but it
tests the rank of `JᵀJ + λI`, and the problem default is `λ = 1e-12`. For any Jacobian whose largest squared
singular value is below about `1e-12/(n·eps)` ≈ 4500/n, `λ` lifts the zero eigenvalue above the rank tolerance,
so a confounded parameter is reported as `"estimated"` with a variance of order `1/λ`. The unit tests only
exercise the fail-closed path with the regularisation explicitly set to `0.0` (test lines 482, 500, 534,
613).

## Evidence

`multi_trial.py:580-583`:

```python
    fisher = matrix.T @ matrix + regularization * np.eye(n_columns)
    if np.linalg.matrix_rank(fisher, hermitian=True) < n_columns:
        return np.full((side, side), np.nan, dtype=float), "rank_deficient"
    full = shared_parameter_covariance(matrix, regularization=regularization)
```

`../evidence/UD-J/run.sh.txt r03_estimation_gates.py`:

```
MultiTrialMapProblem.covariance_regularization default = 1e-12
regularization=0: status='rank_deficient' marginal variance=[nan]
regularization=1e-12: status='estimated' marginal variance=[4.99887491e+11]
=== F2. end-to-end: the repo's own confounded test problem, default regularisation ===
covariance_regularization=0: status='rank_deficient' posterior variance(club_length_m)=nan
covariance_regularization=1e-12: status='estimated' posterior variance(club_length_m)=157288767590.73956
```

Refutation attempt: the docstring says "A positive `lambda` large enough to clear the tolerance makes `F`
invertible; the result is then the exact marginal of the regularised problem" — true, but the default is such
a `lambda`, so the documented failure mode is unreachable by default. The single-trial path
(`fit_uncertainty.py:202-209`) uses `regularization=0.0` and does fail closed.

Secondary inconsistency (Confirmed-By-Reading): the multi-trial covariance is `pinv(JᵀJ + λI)` with
`noise_variance = 1.0` (`multi_trial.py:287`, `:583`), whereas the single-trial path scales by
`σ² = 2·cost/(m − n_free)` (`fit_uncertainty.py:204`). The same data therefore give differently scaled
posterior variances in the two solvers unless residuals are whitened exactly; this is not stated.

## Why It Is Wrong

A marginal variance of 1.6e11 m² for a club length is a numerical artefact of an undeclared prior of variance
`1/λ`, not an estimate; downstream code that checks only `covariance_status == "estimated"` treats it as
valid. Fail-closed behaviour must not depend on a default that disables it.

## Impact

`MultiTrialMapResult.covariance_status`, `posterior_variance()` and anything that propagates the shared
covariance (for example persistent-parameter variance budgets in `loop_nullspace.variance_propagation`).

## Fix Specification

1. In `_marginal_shared_block` compute the rank on the **unregularised** Fisher matrix:
   `rank = np.linalg.matrix_rank(matrix.T @ matrix, hermitian=True)`. If `rank < n_columns` and
   `regularization <= sigma_max(F) * n_columns * eps * 1e6`, return NaN and `"rank_deficient"`.
2. Add a third status `"regularized"` to `CovarianceStatus`: returned when the unregularised matrix is rank
   deficient but the caller supplied a regularisation above that bound; the covariance is then the
   prior-augmented marginal, and the status says so.
3. Change the default `MultiTrialMapProblem.covariance_regularization` to `0.0`.
4. Add `MultiTrialMapProblem.residual_variance: Literal["unit", "estimate"] = "unit"`; when `"estimate"`,
   scale by `2·cost/(m − n)` exactly as `fit_uncertainty.py:204` does. State in the docstrings of both solvers
   which convention applies.
5. Update `posterior_variance` docstring to list the three statuses.
6. Do not raise the rank tolerance to make existing fixtures pass.

## Tests to Add

`tests/unit/estimation/test_multi_trial_map.py`:

- `test_default_problem_fails_closed_when_confounded`: the existing confounded problem **without** overriding
  the regularisation → `"rank_deficient"`, NaN.
- `test_marginal_block_small_regularisation_does_not_mask_rank` (`[[1,1]]`, λ = 1e-12) → NaN.
- `test_marginal_block_declared_prior_reports_regularized` (λ = 1.0) → status `"regularized"`, value
  `(F + I)⁻¹` block computed in closed form: `F+I = [[2,1],[1,2]]`, marginal = 2/3.
- `test_residual_variance_estimate_matches_single_trial` on a one-trial problem.

## Acceptance Criteria

- [ ] The repo's confounded problem returns NaN with the default configuration.
- [ ] No status `"estimated"` is returned when `rank(JᵀJ) < n`.
- [ ] Single- and multi-trial variances agree on a one-trial problem when `residual_variance="estimate"`.

## Size and Dependencies

S–M (about 120 lines). Independent.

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
