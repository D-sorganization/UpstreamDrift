# UD-D-12: `evaluate_cross_engine_parity` Passes the COP Metric With Zero Loaded Samples and Hides What Was Checked

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-12`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | None                                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/shared/python/physics/cross_engine_parity_contract.py` (lines 265-280)

## Problem

When no sample exceeds the vertical-load threshold, the COP RMS is set to `0.0`, which is below any tolerance, and
`"cop_rms_m"` is still appended to `checked`. The returned verdict carries `passed`, `failed`, `id_rel`, `cop_rms`
but not the `checked` list, so a caller cannot tell a metric that passed from one that was never evaluated. The
function also accepts identical reference and candidate engines.

## Evidence

```python
269:         checked.append("cop_rms_m")
...
274:         use = mask if mask is not None else np.ones(len(norms), dtype=bool)
275:         cop_rms = float(np.sqrt(np.mean(norms[use] ** 2))) if np.any(use) else 0.0
276:         if cop_rms > t.cop_rms_m:
277:             failed.append("cop_rms_m")
278:     _req(bool(checked), "no metrics evaluated")
279:     args = (reference_engine, candidate_engine, t.tolerance_id)
280:     return ParityVerdictV1(*args, not failed, tuple(failed), id_rel, cop_rms)
```

## Why It Is Wrong

An empty comparison is not agreement. `_req(bool(checked), ...)` is satisfied by the vacuous COP entry, so a call
with only unloaded-foot samples returns `passed=True` with `cop_rms_m = 0.0`.

## Impact

A ground-contact parity verdict can be green when the feet never carried load in the compared window (for example
a wrong load threshold or wrong units on `fz`).

## Fix Specification

1. Replace line 275 with: if `not np.any(use)`, raise the module's contract error (`_req(False, "cop_rms_m: no
samples above vertical_load_threshold_n")`); otherwise compute the RMS.
2. Add `checked: tuple[str, ...]` and `n_cop_samples: int` to `ParityVerdictV1` (new optional fields at the end to
   keep positional compatibility) and populate them.
3. Add `_req(reference_engine != candidate_engine, "reference and candidate engines must differ")` at the top.

## Tests to Add

- All `fz` below threshold → contract error, not a passing verdict.
- Verdict for a call with only `pos_m` supplied has `checked == ("pos_m",)`.
- Same engine name for both arguments → contract error.

## Acceptance Criteria

- [ ] No verdict has `passed=True` for a metric with zero evaluated samples.
- [ ] Verdict lists the metrics evaluated.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
