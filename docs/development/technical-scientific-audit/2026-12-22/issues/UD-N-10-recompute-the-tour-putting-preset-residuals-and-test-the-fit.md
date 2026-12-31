# UD-N-10: Recompute the Tour Putting Preset Residuals and Test the Fit, Not the Literals

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-10`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | validation-gap                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | `UD-N-02`                                                                                                        |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `src/shared/python/putting_analytics/calibration.py` (lines 231-256, 258-294)
- `tests/unit/putting_analytics/test_calibration.py` (lines 107-116)

## Problem

`CALIBRATED_PRESETS` records, as literals, the RMS error and per-distance residuals of each skill preset
against its calibration table. For the tour preset the literals are not what the code computes: recorded
RMS 0.60 points with all residuals within ±1.1, recomputed 0.91 with residuals up to +2.0. The three
amateur presets reproduce exactly at `FitSettings(n=1000, seed=0)` but their recorded RMS moves by 30–70 %
when the Monte Carlo size is raised, so the recorded figures are single-seed values, not converged fit
quality. The only test of these fields compares the literals with a constant.

## Evidence

`calibration.py:240-255`: `rms_error_pct=0.60, residuals_pct=(-0.20, 0.30, 0.00, -0.40, 0.00, -0.10, -0.60, -1.10, -0.80, -0.80, -0.40, -0.70, 0.00)`.
`test_calibration.py:107-116`:

```python
def test_calibrated_presets_record_provenance_and_residuals() -> None:
    presets = cal.CALIBRATED_PRESETS
    for key in ("tour", "scratch", "10", "20"):
        ...
        assert preset.rms_error_pct < 2.0
        assert len(preset.residuals_pct) >= 8
```

Reproduction (`../evidence/UD-N/t6_calibration.py.txt`, `../evidence/UD-N/t6b_broadie_consistency.py.txt`; `compare_seeded(preset.profile, reference_table(preset.source_id, preset.target_group), FitSettings(n, seed))`):

```
-- FitSettings(n=1000, seed=0)
tour     recorded rms 0.60 | recomputed rms 0.91 | rms of recorded residual literals 0.54 | max |recorded-recomputed residual| 2.00
scratch  recorded rms 1.01 | recomputed rms 1.01 | rms of recorded residual literals 1.01 | max |recorded-recomputed residual| 0.00
10       recorded rms 0.44 | recomputed rms 0.44 | rms of recorded residual literals 0.44 | max |recorded-recomputed residual| 0.00
20       recorded rms 1.67 | recomputed rms 1.67 | rms of recorded residual literals 1.67 | max |recorded-recomputed residual| 0.00
-- FitSettings(n=4000, seed=0)
tour     recorded rms 0.60 | recomputed rms 0.99 | rms of recorded residual literals 0.54 | max |recorded-recomputed residual| 2.22
scratch  recorded rms 1.01 | recomputed rms 1.28 | rms of recorded residual literals 1.01 | max |recorded-recomputed residual| 1.80
10       recorded rms 0.44 | recomputed rms 0.75 | rms of recorded residual literals 0.44 | max |recorded-recomputed residual| 1.51
tour recorded residuals : (-0.2, 0.3, 0.0, -0.4, 0.0, -0.1, -0.6, -1.1, -0.8, -0.8, -0.4, -0.7, 0.0)
tour recomputed (n=1000, seed=0): (0.0, 0.3, 2.0, 1.1, 0.0, -1.6, -0.6, -1.1, -0.2, -0.8, -0.4, -0.7, 0.0)
```

(The n = 4000 run was stopped by my 290 s timeout before the 20-handicap row; the tour literal's own RMS is 0.54, not the recorded 0.60.)
Refutation attempts: tried the module default `FitSettings()` (n = 1000, seed 0) and a larger n; neither reproduces the tour literals. Other tests (`test_calibration.py:95-104, 134-140`) do recompute fits but with loose bounds (< 3.0, < 3.5, < 8.0) that would not notice a 50 % degradation.

## Why It Is Wrong

A recorded residual is evidence only if it can be regenerated from the stated inputs. The tour record
cannot. For the others, a figure that changes from 0.44 to 0.75 when sampling noise is reduced is dominated
by Monte Carlo error at 3-ft-to-60-ft make rates near 0 or 100 % (binomial SE at n = 1000 is up to 1.6
points), so it does not characterise the fit.

## Impact

The `rms_error_pct`/`residuals_pct` fields are surfaced as preset provenance (dataclass docstring: "recorded
provenance, scales, and residuals"). Users are told the tour preset matches ShotLink make rates to 0.6
points; the code gives about 1.0. The presets themselves (the scales) are unaffected.

## Fix Specification

1. Add `scripts/regenerate_putting_preset_residuals.py` that, for each preset, calls `compare_seeded(profile, table, FitSettings(n=20000, seed=0))`, prints the residual tuple rounded to 0.01 and the RMS, plus the same at seed 1 to show Monte Carlo spread, and rewrites the literals in `calibration.py` between marker comments.
2. Store in `CalibratedPreset` the settings used: new fields `fit_n: int`, `fit_seed: int`, and `rms_mc_se_pct: float` (half the absolute difference between the two seeds is acceptable as a simple spread estimate; say so in the docstring).
3. Regenerate all four presets and commit the new literals. Do not re-tune the scales in the same PR.
4. Replace `test_calibrated_presets_record_provenance_and_residuals` by a test that recomputes each preset at its recorded `(fit_n, fit_seed)` but with a smaller deterministic n if runtime requires (mark `slow` for the full-n check) and asserts recorded vs recomputed residuals agree within `3 × rms_mc_se_pct + 0.01`.
5. Keep the cheap structural assertions (names, positive scales).

## Tests to Add

- `tests/unit/putting_analytics/test_calibration.py::test_recorded_residuals_reproduce` (`@pytest.mark.slow`): as in step 4, all four presets.
- `tests/unit/putting_analytics/test_calibration.py::test_recorded_rms_matches_recorded_residuals`: `sqrt(mean(residuals²)) == rms_error_pct` within 0.01 (cheap; fails today for tour: 0.54 vs 0.60).

## Acceptance Criteria

- [ ] For every preset, recorded residuals equal recomputed residuals at the recorded settings.
- [ ] Recorded RMS equals the RMS of the recorded residuals.
- [ ] No test asserts only on literals.

## Size and Dependencies

S–M (≈120 lines). Touches the same test file as UD-N-02; land UD-N-02 first if the tour reference test changes.

## Reproduction Scripts

- [`t6_calibration.py.txt`](../evidence/UD-N/t6_calibration.py.txt)
- [`t6b_broadie_consistency.py.txt`](../evidence/UD-N/t6b_broadie_consistency.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
