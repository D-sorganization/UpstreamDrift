# UD-J-05: Gate Whiteness per Channel With Sample-Size-Aware Thresholds

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-05`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | scientific-accuracy                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | S                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | `UD-J-04`                                                                                               |
| Shares Files With        | `UD-J-04`                                                                                               |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/shared/python/estimation/mosaic/jerk_whiteness.py` (lines 150-151)
- `tests/unit/estimation/mosaic/test_jerk_whiteness.py` (lines 108)

## Problem

The gate averages the signed lag-1 autocorrelation and the Durbin–Watson statistic over all residual channels
and compares the averages with fixed thresholds. One strongly correlated channel is diluted by white ones,
positive and negative correlations cancel, and the fixed threshold 0.25 is far too loose for long records and
too tight for short ones. `max_abs_autocorr` is computed but not used.

## Evidence

`jerk_whiteness.py:150-151`, `:195-196`:

```python
    mean_autocorr = float(np.mean(autocorrs))
    mean_dw = float(np.mean(dw_stats))
...
    passed_autocorr = abs(mean_autocorr) <= max_autocorr
    passed_dw = dw_min <= mean_dw <= dw_max
```

`../evidence/UD-J/run.sh.txt r07_whiteness.py` (unit-variance AR(1) channels, N = 2000):

```
all 12 channels white                                      status=pass  rms=0.996 mean rho1=-0.005 mean DW=2.008 max|rho1|=0.044
1 channel AR(1) rho=0.9 alone (under-resolved)             status=fail  rms=0.970 mean rho1=+0.892 mean DW=0.213 max|rho1|=0.892
same rho=0.9 channel + 11 white channels (dilution)        status=pass  rms=1.008 mean rho1=+0.072 mean DW=1.853 max|rho1|=0.902
6 channels rho=+0.8 and 6 channels rho=-0.8 (cancellation) status=pass  rms=0.983 mean rho1=-0.002 mean DW=2.002 max|rho1|=0.823
all 12 channels rho=0.2, N=2000 (z = rho*sqrt(N) = 8.9)    status=pass  rms=0.999 mean rho1=+0.198 mean DW=1.602 max|rho1|=0.230
truly white, 1 channel, N=12 frames: gate fails in 1018/2000 = 50.9% of draws
```

Refutation attempt: the existing tests (`test_jerk_whiteness.py:108`, `:140`) use residuals that are white in
all channels or under-resolved in all channels, so they cannot see dilution.

## Why It Is Wrong

For white noise the lag-1 autocorrelation estimate has standard error about `1/√N`; a test at level α uses
`|ρ̂₁| ≤ z_{1−α/2}/√N` per channel (Box–Jenkins), with a multiplicity correction over channels. A pass message
"Residuals are white noise ... uncorrelated in time" is false for the second, third and fourth rows above. In
a golf swing the fast distal markers are the ones an under-resolved basis misfits, so dilution by slow
proximal markers is the expected case.

## Impact

Held-out whiteness status in leave-one-trial-out receipts; after UD-J-04 also `all_gates_passed`. An
under-resolved basis for the club or hands passes; short trials fail at random.

## Fix Specification

1. In `_compute_residual_statistics` keep per-channel arrays `rho1[c]`, `dw[c]`, `rms[c]`.
2. In `evaluate_whiteness_gate` replace `max_autocorr: float = 0.25` by `alpha: float = 0.01` and
   `min_effect: float = 0.1`. Per-channel bound: `bound = max(min_effect, z / sqrt(N))` with
   `z = NormalDist().inv_cdf(1 − alpha / (2 * n_channels))` (Bonferroni). Fail if any `|rho1[c]| > bound`.
   Keep `max_autocorr` as an optional override that, if given, is applied per channel.
3. RMS: fail if any channel RMS is outside `[min_rms, max_rms]`; keep the pooled RMS in `details`.
4. Remove the Durbin–Watson pass condition (it is `≈ 2(1 − ρ₁)`, redundant) but keep the per-channel values
   in `details`.
5. Return `status="unqualified"` with a reason when `N < 30` (bound exceeds 0.47 at α = 0.01), instead of a
   coin-flip verdict.
6. Add `worst_channel` and `max_abs_autocorr` to `details`; update the pass message to state the bound used.

## Tests to Add

`tests/unit/estimation/mosaic/test_jerk_whiteness.py`:

- `test_single_correlated_channel_fails_among_white` (ρ = 0.9 + 11 white, N = 2000, seed fixed) → `fail`.
- `test_opposite_sign_correlations_fail` (6×+0.8, 6×−0.8) → `fail`.
- `test_white_noise_false_failure_rate`: 500 seeded draws of 12×2000 white noise fail in < 3 % of draws.
- `test_short_record_is_unqualified` (N = 12).

## Acceptance Criteria

- [ ] The three failing scenarios of `r07` return `fail`.
- [ ] False-failure rate on white noise is at most about α (assert < 3 % at α = 0.01).
- [ ] No pooled mean of signed statistics is used for the verdict.

## Size and Dependencies

S (under 100 lines plus tests). Independent; pairs with UD-J-04.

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
