# UD-K-09: Give "X-Factor Stretch" One Definition and Rename the Peak-Separation Outputs

| Field                    | Value                                                                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-09`                                                                                                                                               |
| Severity                 | Medium                                                                                                                                                  |
| Category                 | docs-vs-code                                                                                                                                            |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                                                    |
| Independent Verification | Not independently re-verified                                                                                                                           |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting                                                     |
| Suggested Issue Template | Bug                                                                                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                   |
| Size                     | M                                                                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                                                                         |
| Wave                     | 2                                                                                                                                                       |
| Depends On               | None                                                                                                                                                    |
| Related                  | `UD-K-05`                                                                                                                                               |
| Shares Files With        | `UD-K-04`, `UD-K-05`, `UD-K-12`, `UD-K-13`, `UD-K-15`                                                                                                   |
| Owner Decision Needed    | No                                                                                                                                                      |
| Prior Coverage           | referenced in code as issue #14426 (the Cheetham definition and the deprecation of `compute_x_factor_stretch`); the remaining conflicts are not covered |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                          |

## Locations

- `src/shared/python/analysis/dataclasses.py` (lines 76-82)
- `src/shared/python/biomechanics/metric_definitions/xfactor_kinematic_sequence.py` (lines 124-151, 143-146)
- `src/shared/python/biomechanics/x_factor_literature.py`
- `src/shared/python/injury/spinal_load_analysis.py` (lines 473-475, 488-489)
- `src/shared/python/swing_comparison/metrics.py` (lines 986-988)
- `src/shared/python/swing_comparison/segment_rotation.py` (lines 137, 42)
- `src/shared/python/swing_comparison/turn.py`

## Problem

The repository has a registered, literature-based definition of X-factor stretch (the increase of X-factor from the top of the backswing to its maximum early in the downswing, Cheetham et al. 2001). Two other modules publish a quantity with the same name that is the maximum absolute X-factor over the whole swing, and one of them attaches the Cheetham citation to it.

## Evidence

`segment_rotation.py:137` (docstring): `- X-factor stretch: maximum absolute X-factor during the swing.` and `:159`: `stretch = float(np.nanmax(np.abs(xf))) if np.isfinite(xf).any() else float("nan")`, exported at `:121` as `"x_factor_stretch_deg"`.

`spinal_load_analysis.py:488-489`: `peak_idx = np.argmax(np.abs(x_factor_angle))` / `x_factor_stretch = np.abs(x_factor_angle[peak_idx])`, with `methodology: MethodCitation = CITATION_X_FACTOR` (`:91`), where `dataclasses.py:76-82` is:

```python
CITATION_X_FACTOR = MethodCitation(
    name="X-Factor",
    authors="Cheetham et al.",
    year=2001,
    title="The importance of stretching the X-Factor in the downswing of golf",
    notes="Pelvis-thorax separation angle and stretch-shortening cycle.",
)
```

`xfactor_kinematic_sequence.py:143-146`: `top_val, max_idx_rel = float(xf[top_idx]), int(np.argmax(ds_xf))` … `stretch_deg = max(0.0, max_val - top_val)`.

The reproduction in UD-K-05 shows the two numbers for one swing: 41.8° ("stretch" in the analyzer) against 5.8° (Cheetham stretch).

## Why It Is Wrong

Cheetham et al. (2001) define the stretch as the additional separation gained after the top of the backswing; skilled golfers in that study increased X-factor by roughly a fifth during the early downswing, a few degrees to about ten. The peak separation is typically 40–60°. A field named `x_factor_stretch_deg` that holds the peak is therefore several times larger than the literature quantity of the same name, and the whole-swing search can pick a follow-through value of opposite sign.

## Impact

Comparison receipts (`ComparisonReport.differences["x_factor_stretch_deg"]`), the spinal analyzer and the injury scorer all publish a mis-named number. A reader comparing against published stretch values, or against the repository's own `x_factor.stretch.cheetham_2001` metric, will be off by a factor of about five to ten.

## Fix Specification

1. In `SegmentRotationMetrics` add `x_factor_peak: float` (current computation, but restricted to address → impact and reported with the backswing sign) and compute `x_factor_stretch` with `compute_cheetham_xfactor_stretch(xf, t, events.top_idx, events.impact_idx)` (use `nan` when the top or the window is unavailable). Export both as `"x_factor_peak_deg"` and `"x_factor_stretch_deg"`.
2. Because the meaning of `"x_factor_stretch_deg"` changes, bump the schema or version tag of every artefact that carries it and add the entry to the migration note. If a schema bump is not acceptable, keep the old key with its old value for one release under the name `"x_factor_stretch_deg"` plus a `"x_factor_stretch_definition": "peak_abs_legacy"` field, and add `"x_factor_stretch_cheetham_deg"`; state the removal release.
3. Apply the matching rename in `XFactorMetrics` (see UD-K-05 step 5).
4. Add the two measurands to `biomechanics/x_factor_literature.py` as registered ids so every published value carries its definition.
5. Update `swing_comparison/metrics.py:986-988`, `turn.py` block definitions and any documentation table that lists the field.

## Tests to Add

- `tests/unit/swing_comparison/test_segment_rotation.py` (new file; the module is currently exercised only through `test_metrics.py`) `::test_stretch_is_cheetham_increase` — synthetic markers giving X-factor 36° at the top and 42° at 0.07 s into the downswing: `x_factor_stretch == pytest.approx(6.0, abs=0.5)`, `x_factor_peak == pytest.approx(42.0, abs=0.5)`.
- `::test_follow_through_does_not_set_peak` — a larger opposite-sign separation after impact does not change either value.

## Acceptance Criteria

- [ ] `rg -n "x_factor_stretch" src` shows no assignment from `max(abs(...))` over a whole record.
- [ ] Every exported stretch value is produced by `compute_cheetham_xfactor_stretch`.
- [ ] Artefact versions or definition tags are updated.

## Size and Dependencies

M (about 150 lines with tests and schema notes). Do before or with UD-K-05.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
