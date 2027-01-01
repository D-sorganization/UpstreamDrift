# UD-N-12: Return NaN, Not Zero, for Markers and Phases With No Valid Observations

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-12`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | implementation-bug                                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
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

- `src/shared/python/pendulum_simulator/upper_body_replay.py` (lines 231)
- `src/shared/python/tour_baselines/baseline_package.py` (lines 266)
- `src/shared/python/tour_baselines/canonical_targets.py` (lines 133-141, 155-156)
- `src/shared/python/tour_baselines/fit_metrics.py` (lines 148-156, 159-203, 226-227)

## Problem

`compute_fit_metrics` reports RMSE = max = p95 = 0.0 for a marker that was never observed and for a swing
phase with no valid samples. The sibling module in the same package states the opposite rule in its
docstring and returns NaN. A club marker that drops out for the whole capture, or a downswing phase with no
valid frames, is therefore reported as a perfect fit.

## Evidence

`fit_metrics.py:148-151`:

```python
def _compute_distribution_metrics(errors_sq: np.ndarray) -> tuple[float, float, float]:
    """Compute RMSE, max, and p95 given an array of squared Euclidean errors."""
    if len(errors_sq) == 0:
        return 0.0, 0.0, 0.0
```

`canonical_targets.py:155-156`: "Missing club clusters or entirely missing phases are NEVER scored as 0.0 error; when no valid samples exist in a category, the result is float('nan')."
Reproduction (`../evidence/UD-N/t8_fitmetrics_work.py.txt`; 3 markers × 20 frames, third marker never valid, frames 10–19 all invalid):

```
ClubHead per-marker: MarkerMetricSummary(rmse_m=0.0, max_m=0.0, p95_m=0.0, valid_count=0, total_count=20)
downswing per-phase: PhaseMetricSummary(rmse_m=0.0, max_m=0.0, p95_m=0.0, valid_count=0)
backswing per-phase: PhaseMetricSummary(rmse_m=0.08660254037844389, max_m=0.08660254037844395, p95_m=0.08660254037844395, valid_count=20)
```

Refutation attempts: `valid_count=0` is reported next to the zero, so a careful consumer can filter; but
`PhysicalFitMetrics` is serialised into baseline packages (`tour_baselines/baseline_package.py:266, 417`) and
produced for real replays by `pendulum_simulator/upper_body_replay.py:231`. I found no in-repository threshold on
the per-marker/per-phase `rmse_m` today, so the present harm is what reports and packages display; any later
gate of the form `rmse_m <= limit` would pass a never-observed marker.
`_compute_planar_residuals` (`:226-227`) has the same 0.0 fallback (unreachable today because `n_valid > 0`
is enforced, but the same pattern).

## Why It Is Wrong

An RMSE over an empty set is undefined. Zero is the best possible value of the metric, so using it as the
"no data" value makes missing data indistinguishable from a perfect fit in any threshold or ranking — the
exact failure the package's own contract forbids.

## Impact

Per-marker and per-phase rows of fit reports and baseline packages for captures with dropped markers (the
club head and feet are the usual casualties) or with phases outside the valid window.

## Fix Specification

1. `_compute_distribution_metrics`: return `(nan, nan, nan)` for an empty input.
2. `_compute_planar_residuals`: use `float("nan")` instead of `0.0` in both fallbacks.
3. `MarkerMetricSummary.to_dict` / `PhaseMetricSummary.to_dict` and `PhysicalFitMetrics.to_dict`: serialise NaN as JSON `null` (strict JSON has no NaN) and make `from_dict` map `None` back to `float("nan")`; bump nothing else in the schema, but add a line to the schema docstring.
4. Grep consumers of `per_marker`/`per_phase` summaries (`pendulum_simulator/upper_body_replay.py`, `tour_baselines/baseline_package.py`, any `qualification*` module) and make every comparison on `rmse_m`/`p95_m`/`max_m` treat NaN as "not evaluated → fail closed" (`math.isnan(x) or x > limit`).
5. Do not change `whole_marker_rmse_m` behaviour (already guarded by `n_valid > 0`).

## Tests to Add

`tests/unit/tour_baselines/test_fit_metrics.py`:

- `test_unobserved_marker_reports_nan` and `test_empty_phase_reports_nan` — the reproduction above; assert `math.isnan(rmse_m)` and `valid_count == 0`.
- `test_metrics_round_trip_with_nan` — `from_dict(json.loads(json.dumps(to_dict())))` preserves NaN-as-null.
- Wherever a gate consumes these summaries: a marker with no observations fails (or is reported "not evaluated"), never passes.

## Acceptance Criteria

- [ ] No code path in `tour_baselines` returns 0.0 for a statistic over zero samples.
- [ ] Serialised packages contain `null`, not `0.0`, for such entries, and load back.
- [ ] Gates fail closed on NaN.

## Size and Dependencies

S (≈60 lines plus consumer checks). Independent.

## Reproduction Scripts

- [`t8_fitmetrics_work.py.txt`](../evidence/UD-N/t8_fitmetrics_work.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
