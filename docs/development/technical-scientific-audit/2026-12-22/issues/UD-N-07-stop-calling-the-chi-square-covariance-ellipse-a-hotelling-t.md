# UD-N-07: Stop Calling the Chi-Square Covariance Ellipse a "Hotelling T² Confidence Ellipse"

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-07`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | scientific-accuracy                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Physics                                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | None                                                                                                             |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `src/tools/launch_monitor_analytics/_gui_analysis_compare.py` (lines 132, 132-149, 176-180, 200)
- `src/tools/launch_monitor_analytics/reporting.py` (lines 93)

## Problem

The Launch Monitor Analytics report states the dispersion method as "95% bivariate normal confidence
ellipse (Hotelling T^2)". The ellipse actually drawn scales the **sample** covariance by the asymptotic
χ²₂(0.95) = 5.991. That is neither a Hotelling T² region for the mean nor a 95 % prediction region for
shots; with the sample sizes typical of a range session it contains far fewer than 95 % of future shots
(85 % at n = 10, 44 % at the minimum n = 3). Two further defects in the same tab: the default
"(all shots)" grouping pools every club and monitor into one ellipse, and one group with fewer than three
shots aborts the whole grouped analysis; the ellipse is centred on the mean while the tabulated centre and
radial statistics use the median.

## Evidence

`reporting.py:93`: `"- Dispersion: 95% bivariate normal confidence ellipse (Hotelling T^2)\n"`.
Tools `dispersion.py:84-85`: `chi_square_95 = 5.991464547` / `radii = np.sqrt(eigenvalues * chi_square_95)`; `:74` `if len(values) < 3: raise ValueError(...)`.
`_gui_analysis_compare.py:132` `groups = [("All Shots", frame)]`; `:145-147` calls `analyze_dispersion` inside the loop with no per-group error handling; `:178-179` adds `result.mean_forward/mean_lateral` to the ellipse; `:200` title "95% Dispersion Ellipses".
Reproduction (`../evidence/UD-N/t5_ellipse_coverage.py.txt`: bivariate normal shots, 20,000 trials per n, probability that the next shot lies inside the shipped ellipse; the T² column uses `2(n−1)(n+1)/(n(n−2)) · F₂,ₙ₋₂(0.95)`):

```
 n  chi2-scale  prediction(T2)-scale  area-ratio  P(next shot inside shipped ellipse)  P(inside with T2 scale)
  3  5.991         1064.000           0.006      0.444                         0.950
  5  5.991           30.567           0.196      0.705                         0.951
 10  5.991           11.036           0.543      0.848                         0.949
 20  5.991            7.879           0.760      0.908                         0.952
 30  5.991            7.150           0.838      0.918                         0.948
100  5.991            6.304           0.950      0.942                         0.949
```

Refutation attempts: searched `src/tools/launch_monitor_analytics` and Tools `launch_monitor` for an F or T² quantile — none; the Tools docstring itself says only "95% covariance ellipse".

## Why It Is Wrong

For n shots from a bivariate normal with unknown mean and covariance, the region that contains the next
shot with probability 1 − α is `(x − x̄)ᵀ S⁻¹ (x − x̄) ≤ p(n−1)(n+1)/(n(n−p)) · F_{p,n−p}(α)` with p = 2
(Hotelling's T² prediction ellipsoid; e.g. Johnson and Wichern, _Applied Multivariate Statistical
Analysis_, prediction region for a future observation). A Hotelling T² _confidence_ ellipse for the mean is
smaller still by a factor n. χ²₂ is the n → ∞ limit only. The simulation confirms the T² scale gives 95 %.

## Impact

Reports and plots understate dispersion area by 46 % at 10 shots and 16 % at 30 shots while citing a method
that would not. Pooled "All Shots" ellipses across clubs are dominated by between-club carry differences.
A session with one two-shot club cannot be analysed by club at all.

## Fix Specification

1. UpstreamDrift, immediately (no Tools change needed): change `reporting.py:93` to `"- Dispersion: 95% covariance ellipse (sample covariance scaled by chi-square(2) = 5.991; large-sample approximation, not a small-sample prediction region)\n"` and the plot title to "95% Covariance Ellipses (Large-Sample)".
2. Tools (canonical owner; open a Tools issue and a coordinated PR, do not edit `vendor/ud-tools`): add `method: Literal["chi2", "prediction"] = "chi2"` and `level: float = 0.95` to `analyze_dispersion`; for `"prediction"` use `scale = 2 (n−1)(n+1) / (n (n−2)) · scipy.stats.f.ppf(level, 2, n−2)` and require n ≥ 4; add `ellipse_method` and `ellipse_scale` fields to `DispersionResult` (append at the end; regenerate the Tools API baseline as its policy requires).
3. After the Tools pin is bumped, UpstreamDrift passes `method="prediction"` and restores a truthful label: "95% prediction ellipse (Hotelling T², small-sample)".
4. `_compute_dispersion`: wrap the per-group call; on `ValueError` append a row `{"group": name, "sample_count": n, "status": "insufficient shots (<3)"}` and continue; surface the skipped groups in the status label.
5. Default the "Group By" selector to `club` when that column exists; when "(all shots)" is chosen and more than one club is present, add a status-line warning "pooled across N clubs".
6. Either centre the ellipse on the tabulated centre or add `mean_forward`/`mean_lateral` columns next to the ellipse columns and say in the table header that the ellipse is mean-centred and the radial statistics median-centred (the simpler option).

## Tests to Add

- UpstreamDrift `tests/unit/tools/test_launch_monitor_reporting.py::test_dispersion_method_label_matches_implementation` — the report text does not contain "Hotelling" unless `analyze_dispersion` is called with `method="prediction"`.
- UpstreamDrift `tests/unit/tools/test_launch_monitor_dispersion_groups.py::test_small_group_does_not_abort_grouped_analysis` — frame with clubs A (10 shots) and B (2 shots) yields a result for A and a status row for B.
- Tools `tests/.../test_dispersion.py::test_prediction_ellipse_coverage` — seeded simulation, n = 10, 4,000 trials, coverage in [0.93, 0.97]; and `test_prediction_scale_closed_form` — n = 10 gives 11.036 (±1e-3).

## Acceptance Criteria

- [ ] No UpstreamDrift text names Hotelling T² for a χ²-scaled ellipse.
- [ ] Grouped dispersion completes when some groups have fewer than three shots.
- [ ] (After the Tools change) coverage test passes at n = 10.

## Size and Dependencies

S in UpstreamDrift (steps 1, 4–6, ≈80 lines); S–M in Tools (step 2). Step 3 depends on the Tools pin bump.

## Reproduction Scripts

- [`t5_ellipse_coverage.py.txt`](../evidence/UD-N/t5_ellipse_coverage.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
