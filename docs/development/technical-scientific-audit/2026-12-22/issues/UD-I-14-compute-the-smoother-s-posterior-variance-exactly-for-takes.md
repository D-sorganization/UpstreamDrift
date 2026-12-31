# UD-I-14: Compute the Smoother's Posterior Variance Exactly for Takes Longer Than 2000 Frames

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-14`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-15`                                                                                                     |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/motion_capture/reconstruct/temporal.py` (lines 168-172, 44)

## Problem

The penalised least-squares smoother returns a per-sample posterior standard deviation. Up to 2000 samples it
is the exact diagonal of `A⁻¹`. Above 2000 samples it is replaced by `1/diag(A)`, described as a "banded
approximation". That quantity is a strict lower bound on the true variance and, for this strongly coupled
system, far below it.

## Evidence

`temporal.py:168-172`:

```python
    if n <= _EXACT_COV_MAX_N:
        cov_diag = np.array([lu.solve(e)[i] for i, e in enumerate(np.eye(n))])
    else:  # banded approximation for long takes
        cov_diag = 1.0 / np.maximum(a.diagonal(), 1e-12)
    return x, np.sqrt(np.maximum(cov_diag, 0.0))
```

`../evidence/UD-I/r06_temporal_uncertainty.py.txt` (240 fps, acceleration prior 50 m/s², 5 mm measurement noise; true
signal known), actual output:

```
T=2000: reported posterior std (median interior) = 1.939e-03 m | actual RMS error of fit = 1.633e-03 m | ratio actual/reported = 0.8
T=2001: reported posterior std (median interior) = 3.535e-04 m | actual RMS error of fit = 1.645e-03 m | ratio actual/reported = 4.7
```

## Why It Is Wrong

For a symmetric positive-definite `A`, `(A⁻¹)ᵢᵢ ≥ 1/Aᵢᵢ` with equality only when row `i` is uncoupled. Here
the smoothing prior couples each sample to its neighbours with weights much larger than the data weight, so
`1/Aᵢᵢ` mostly reflects the prior stiffness, not the estimation error. Adding one frame changes the reported
uncertainty by a factor of 5.5 while the actual error is unchanged.

## Impact

A 240 fps capture passes 2000 frames after 8.3 s. Every uncertainty derived from the smoother (hand speed
uncertainty in `analytics.py`, cleaned-joint uncertainty) is then under-reported several-fold, which defeats
gates that compare errors with stated uncertainty.

## Fix Specification

1. Replace the `else` branch with an exact computation in blocks, reusing the existing factorisation:
   for `start in range(0, n, 512)`: build `E` of shape `(n, m)` with `E[start + j, j] = 1`, solve
   `X = lu.solve(E)`, set `cov_diag[start:start + m] = X[start + np.arange(m), np.arange(m)]`.
2. Use the same block routine for `n <= 2000` and delete `_EXACT_COV_MAX_N`.
3. If profiling on a 60 000-frame series exceeds 10 s, implement the O(n) selected-inverse recursion for the
   banded Cholesky factor instead (optional follow-up); do not reintroduce an approximation.
4. Do **not** scale `1/diag(A)` by an empirical factor.

## Tests to Add

- `tests/motion_capture/reconstruct/test_temporal_uncertainty_long_take.py`: for `T` in `(1999, 2001, 6000)`
  with identical noise settings, the median interior posterior std agrees within 2 % across `T`, and the
  simulated RMS error of the fit is within a factor 0.7–1.3 of it (fixed seed, 5 mm noise).

## Acceptance Criteria

- [ ] `r06` prints a ratio between 0.7 and 1.3 for both `T=2000` and `T=2001`.
- [ ] No `1/diag` approximation remains in `temporal.py`.

## Size and Dependencies

S. UD-I-15 builds on it.

## Reproduction Scripts

- [`r06_temporal_uncertainty.py.txt`](../evidence/UD-I/r06_temporal_uncertainty.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
