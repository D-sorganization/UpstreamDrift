# UD-O-20: Make the Differentiable-Engine Optimiser Do What Its Interface Says and Report Honest Convergence

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-20`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | numerical-method                                                                             |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-02`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/research/differentiable/engine.py` (lines 498, 548-555, 561, 681)

## Problem

1. `optimize_trajectory` documents `method` ∈ {"adam", "sgd", "lbfgs"}; anything other than `"adam"` —
   including `"lbfgs"` — runs plain fixed-step gradient descent with no line search and no warning.
2. `success` is `best_loss < 0.1`, an absolute threshold with no relation to the loss's units or scale; a
   squared-error loss in metres² and one in millimetres² get opposite verdicts for the same trajectory, and a
   run that made no progress but started below 0.1 is a "success".
3. The randomized-smoothing gradient estimator draws from the global `np.random` state, so results are not
   reproducible and are perturbed by any other consumer of the global generator.
4. Gradients are central finite differences through the engine (the class name says "differentiable"); with
   the state-reset defect in UD-O-02 they are differences of unrelated rollouts on real engines.

## Evidence

`engine.py:548-555`:

```python
            if method == "adam":
                ...
                controls = controls - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            else:
                controls = controls - learning_rate * gradient
```

`engine.py:561`: `success=best_loss < 0.1,` (again at `:810`);
`engine.py:681`: `noise = np.random.randn(*controls.shape) * sigma`.
Not executed (straight-line reading suffices; the lines are unconditional).

## Why It Is Wrong

L-BFGS is a quasi-Newton method with a Wolfe line search; substituting gradient descent under its name
misreports the algorithm behind a result. A convergence flag must be based on stationarity or relative
progress (‖∇J‖, relative decrease), not on an absolute objective value. Monte-Carlo estimators used in
research code must take an explicit generator for reproducibility (NumPy's own guidance: use
`default_rng(seed)`).

## Impact

Reported optimisation outcomes ("L-BFGS converged, success") are unreliable; smoothing-based results cannot
be reproduced run to run.

## Fix Specification

1. Validate `method` against `{"adam", "sgd", "lbfgs"}`; raise `ValueError` otherwise. Implement `"lbfgs"`
   with `scipy.optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=…)` using the existing
   loss/gradient closure (flatten controls); map `result.success`, `result.nit`, `result.message` into the
   result object.
2. Replace `success=best_loss < 0.1` with
   `success = (grad_norm <= gtol * max(1, initial_grad_norm)) or (relative_decrease_over_last_k < ftol)`,
   expose `gtol=1e-4`, `ftol=1e-8`, and add `termination_reason` and `gradient_norm` fields. Keep an optional
   `target_loss` argument for callers who really want a threshold.
3. Add a `seed`/`rng` parameter to the smoothing methods (`np.random.default_rng(seed)` stored on the
   instance); remove all `np.random.randn` calls. Use antithetic pairs (`+ε`, `−ε`) to reduce variance.
4. Rename user-facing wording from "differentiable"/"analytical gradient" to "finite-difference gradient"
   wherever the gradient is numerical; state the step size and its `O(h²)` truncation error in the docstring.

## Tests to Add

`tests/research/test_differentiable_engine_optimizer.py` (mock engine with the UD-O-02 state helper):

- `test_unknown_method_rejected`.
- `test_lbfgs_solves_quadratic_tracking`: linear double integrator, quadratic tracking loss → matches the
  dense least-squares optimum to 1e-6.
- `test_success_is_scale_invariant`: multiply the loss by 1e6 → same `success`.
- `test_smoothed_gradient_is_reproducible_with_seed` and `..._differs_across_seeds`.
- `test_finite_difference_gradient_matches_analytic` on the linear plant (1e-6 relative).

## Acceptance Criteria

- [ ] No `np.random.` global calls remain in `src/research/differentiable/`.
- [ ] `method="lbfgs"` runs L-BFGS-B.

## Size and Dependencies

M. After UD-O-02.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
