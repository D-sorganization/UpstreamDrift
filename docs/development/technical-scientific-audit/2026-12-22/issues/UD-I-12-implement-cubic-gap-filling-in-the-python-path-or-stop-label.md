# UD-I-12: Implement Cubic Gap Filling in the Python Path or Stop Labelling Linear Output as Cubic

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-12`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | docs-vs-code                                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | `UD-I-06`                                                                                                     |
| Related                  | None                                                                                                          |
| Shares Files With        | `UD-I-01`, `UD-I-06`                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `rust_core/upstream-mocap-preproc/src/gap_fill.rs`
- `src/shared/python/motion_pipeline/preprocessing/_gap_fill_pure_python.py`
- `src/shared/python/motion_pipeline/preprocessing/gap_fill.py` (lines 344-361, 354-361)

## Problem

`GapFillStrategy.CUBIC` calls the linear routine in the pure-Python path and records `strategy: cubic` in the
output metadata. With the Rust wheel the same request runs a natural cubic spline. Output and its provenance
label therefore disagree, and results differ by backend.

## Evidence

`gap_fill.py:354-361`:

```python
def _cubic_interp_markers(
    frames: list[MarkerFrame],
    start: int,
    end: int,
) -> list[MarkerFrame]:
    """Cubic spline interpolation for markers (placeholder)."""
    # For now, fall back to linear
    return _linear_interp_markers(frames, start, end)
```

`../evidence/UD-I/r03_gapfill.py.txt`, actual output:

```
linear A.x frames 4..7 = [16.0, 37.0, 48.0, 49.0]   (truth [16.0, 25.0, 36.0, 49.0]) | metadata strategy: linear
cubic  A.x frames 4..7 = [16.0, 37.0, 48.0, 49.0]   (truth [16.0, 25.0, 36.0, 49.0]) | metadata strategy: cubic
scipy natural cubic spline at 5,6                 : [25.002 36.001]
```

## Why It Is Wrong

Metadata that names a method which was not applied is a false provenance record. For an accelerating marker
the linear fill is biased (27, 38 at best) where the cubic fill is accurate to 0.002.

## Impact

Users selecting cubic filling for fast segments get linear filling (and, before UD-I-06 is fixed, wrongly
anchored linear filling) while reports state cubic.

## Fix Specification

1. After UD-I-06, implement `_cubic_fill_1d(t, y, valid)` in `_gap_fill_pure_python.py`: for each fillable run,
   fit `scipy.interpolate.CubicSpline(t[valid], y[valid], bc_type="natural")` on the marker's valid samples
   and evaluate inside the run. Read `rust_core/upstream-mocap-preproc/src/gap_fill.rs` `cubic_fill_1d` first
   and match its support (which samples it uses) and boundary condition so the two backends agree.
2. If fewer than two valid samples exist on either side of a run, fill that run linearly and record
   `metadata["gap_fill_fallbacks"] += 1`.
3. Set `metadata["strategy"]` to the requested strategy and add `metadata["strategy_applied"]` per the above.
4. Do **not** leave the placeholder functions in place.

## Tests to Add

- x = i² with frames 5–6 missing → cubic fill within 0.01 of (25, 36); linear fill equals (27, 38).
- Parity with the Rust kernel on overlapping gaps (wheel required), 1e-9.

## Acceptance Criteria

- [ ] `r03` prints different values for linear and cubic, cubic within 0.01 of truth.
- [ ] No function in `gap_fill.py` documented as "placeholder".

## Size and Dependencies

S. Depends on UD-I-06.

## Reproduction Scripts

- [`r03_gapfill.py.txt`](../evidence/UD-I/r03_gapfill.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
