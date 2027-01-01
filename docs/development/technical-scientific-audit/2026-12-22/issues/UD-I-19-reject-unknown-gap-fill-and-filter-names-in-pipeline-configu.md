# UD-I-19: Reject Unknown Gap-Fill and Filter Names in Pipeline Configuration

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-19`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | implementation-bug                                                                                            |
| Auditor Confidence       | Confirmed-By-Reading                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/shared/python/motion_pipeline/preprocessing/apply.py` (lines 36-41)

## Problem

When a configuration names a gap-fill strategy or filter type that does not exist, the `ValueError` from the
enum is suppressed, the value stays `None`, and the step silently uses its default (linear fill, Butterworth).
An unknown **step** name raises (`apply.py:73-74`), so only these two parameters fail open. Separately, the
Savitzky–Golay and Gaussian options use fixed sample counts (`window_length=11`, `sigma=1.0`), so their
smoothing bandwidth changes with frame rate and cannot be set from configuration.

## Evidence

`apply.py:36-41`:

```python
            strategy_str = params.get("strategy")
            strategy = None
            if strategy_str:
                with contextlib.suppress(ValueError):
                    strategy = GapFillStrategy(strategy_str)
```

`pipeline.py:119-120`:

```python
        if self.filter_type is None:
            self.filter_type = FilterType.BUTTERWORTH
```

`filter.py:105-106`, `:111`:

```python
        filtered = _savgol_filter(
            data, window_length=min(11, len(seq.frames)), polyorder=2
...
        filtered = _gaussian_filter(data, sigma=1.0)
```

## Why It Is Wrong

A request for `filter_type: "kalmann"` or `strategy: "spline"` runs a different algorithm than the one asked
for and records nothing. An 11-sample window is 92 ms at 120 fps and 46 ms at 240 fps: the same configuration
gives different smoothing on different cameras.

## Impact

Misconfigured runs look successful. Results are not comparable across frame rates for two of the five filter
types.

## Fix Specification

1. Remove both `contextlib.suppress` blocks. On an invalid value raise
   `ValueError(f"Unknown gap-fill strategy {value!r}; expected one of {[s.value for s in GapFillStrategy]}")`
   (and the analogue for filters). A missing key keeps the documented default.
2. Add optional parameters `window_s` (Savitzky–Golay) and `sigma_s` (Gaussian); convert with the step's fps
   (`window_length = 2 * round(window_s * fps / 2) + 1`, minimum `polyorder + 2`; `sigma = sigma_s * fps`).
   Keep the sample-count defaults when the new parameters are absent, and write the effective window in
   seconds to metadata.
3. Do **not** change the default algorithms.

## Tests to Add

- `tests/unit/motion_pipeline/preprocessing/test_apply_config_validation.py`: invalid strategy and filter names
  raise with the list of valid names; valid names in any letter case that the enum accepts still work;
  `window_s=0.05` gives 7 samples at 120 fps and 13 at 240 fps.

## Acceptance Criteria

- [ ] No `contextlib.suppress(ValueError)` remains in `apply.py`.
- [ ] Effective smoothing window in seconds appears in metadata for Savitzky–Golay and Gaussian filters.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
