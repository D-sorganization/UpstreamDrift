# UD-H-10: Refuse or Mask Missing Samples Instead of Bridging and Zero-Filling Them

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-10`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | validation-gap                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | `UD-H-01`                                                                                             |
| Shares Files With        | `UD-H-01`, `UD-H-03`, `UD-H-04`, `UD-H-08`, `UD-H-16`, `UD-R-25`                                      |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | overlaps F-UD-017 (Still present); the gap-bridging and zero-fill behaviour is new                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/apps/golf_gui/Motion Capture Plotter/mocap_data_loader.py` (lines 25-30)
- `src/shared/python/motion_matching/_series_interp.py` (lines 14)
- `src/shared/python/motion_matching/align_to_simulation_grid.py` (lines 91)
- `src/shared/python/motion_matching/club_target.py` (lines 62)
- `src/shared/python/motion_matching/cost.py`
- `src/shared/python/motion_matching/loaders/_align.py` (lines 61-104, 96-104, 96-98)
- `src/shared/python/motion_matching/loaders/_marker_clusters.py`
- `src/shared/python/motion_matching/loaders/c3d.py` (lines 158, 262-274, 271-274)
- `src/shared/python/motion_matching/loaders/excel.py` (lines 175, 175-191, 194)
- `src/shared/python/motion_matching/loaders/matlab_dataset.py` (lines 248)
- `tests/unit/motion_matching/test_loaders_align.py`

## Problem

Two loaders turn missing data into plausible-looking numbers:

- **C3D club loader.** Frames where the cluster pose is not finite are deleted, and the survivors are
  interpolated straight across the hole by `resample_target`, with no mask, no gap-length limit and no
  record in the provenance. (Short gaps up to the configured limit are already filled earlier; this is
  about what remains.)
- **Excel loader.** The legacy sheet parser converts every blank or non-numeric cell to `0.0`. A blank
  clubhead cell becomes a clubhead at the laboratory origin; the resulting one-frame jump is the fastest
  motion in the file, so the speed-peak heuristic declares it impact.

## Evidence

`c3d.py:271-274`: `time = time[keep]` … `return time, pose.butt[keep], pose.clubhead[keep], quat`.

`mocap_data_loader.py:25-30` (consumed at `excel.py:175`):

```python
    if pd.isna(value):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default
```

Reproduction 1 (`../evidence/UD-H/t03_gaps.py.txt`), runs of deleted frames after the short-gap fill:

```
data/C3D_TA_Driver.c3d
   dropped-frame runs after short-gap fill: [(518, 555), (557, 563), (652, 653)]
data/C3D_TA_Iron.c3d
   dropped-frame runs after short-gap fill: [(544, 560)]
```

The first driver run is 38 frames (105 ms) and starts 43 frames after impact (raw frame 475).

With the default window (50 ms after impact) these holes fall just outside; with
`simulation_time_s`/`impact_target_t_s` chosen to include follow-through they are bridged silently.

Reproduction 2 (`../evidence/UD-H/t15_xlsx_e2e.py.txt`; a workbook in the legacy layout, 882 rows at 240 Hz, peak speed
40 m/s at row 519; second copy with the three clubhead cells of row 300 left empty):

```
clean sheet : clubhead at loader impact = [ 0.151  0.2   -0.089], peak speed 40.0 m/s
1 blank row : clubhead at loader impact = [-0.363  0.2    0.151], peak speed 105.8 m/s
true clubhead at sheet row I=519: [ 0.151  0.2   -0.089]; at blank row 300: [-0.345  0.2    0.136]
```

One empty cell triplet in the backswing moves "impact" to the backswing.

## Why It Is Wrong

Interpolating over a 105 ms hole in a club moving at tens of m/s invents up to metres of path. A missing
measurement is not a measurement of zero. Both violate the repository's own rule that unavailable data is
reported as unavailable (`fd_phase.py`, `lane.set_impact_split`).

## Impact

Club targets with follow-through windows contain fabricated samples indistinguishable from measured
ones; any workbook with an empty cell yields a target aligned on the wrong instant, with no error.

## Fix Specification

1. `loaders/excel.py`: after `process_excel_sheet`, re-read the sheet's numeric block once with
   `pd.read_excel(..., header=None, skiprows=3, usecols=range(1, 26))` and build `finite = notna & numeric`
   per row; rows that are not fully finite are set to NaN in `raw_butt`, `raw_clubhead` and the rotation
   stack (do not edit the legacy parser).
2. Add a shared helper `loaders/_align.drop_or_fail_on_gaps(time, *arrays, max_gap_s)` that removes
   non-finite rows and raises `ValueError` listing each remaining gap (start time, duration) longer than
   `max_gap_s` **inside the requested window** `[t_impact − impact_target_t_s, t_impact − impact_target_t_s + simulation_time_s]`.
   Default `max_gap_s = MAX_GAP_FRAMES / rate` (reuse the constant in `_marker_clusters.py`).
3. Call it from the C3D club loader (replacing the bare `keep` filtering) and from the Excel loader
   before `detect_impact_index`.
4. Add `valid: NDArray[bool] | None = None` to `ClubTarget` and fill it from `resample_target` (false
   where the sample lies outside the raw span or inside a bridged gap). This closes F-UD-017 as well;
   coordinate the dataclass change with UD-H-01 step 1.
5. Record `n_dropped_frames` and `max_bridged_gap_s` in `SourceProvenance`.

## Tests to Add

`tests/unit/motion_matching/test_loaders_missing_samples.py`:

- `test_blank_workbook_cell_is_not_zero_filled` — the `../evidence/UD-H/t15_xlsx_e2e.py.txt` workbook with one blank row: the
  loader either returns the clean-sheet impact position to 1 mm (gap short enough to bridge) or raises;
  it never returns the origin.
- `test_long_gap_inside_window_raises` — driver capture with `AlignOptions(simulation_time_s=0.6)`
  (window reaches the 105 ms hole) raises `ValueError` naming the gap.
- `test_valid_mask_marks_extrapolated_samples` — window extending past the last raw frame has `valid == False` there.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t15_xlsx_e2e.py.txt` "1 blank row" no longer reports a 105.8 m/s peak or an impact at row 300.
- [ ] No loader in `loaders/` returns samples interpolated across a gap longer than the stated limit without raising or masking.
- [ ] F-UD-017 can be marked Fixed.

## Size and Dependencies

M. Dataclass change shared with UD-H-01.

## Merged Report UD-R-07: Return a Validity Mask From `resample_target` and Reject Non-Monotonic Capture Time

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-07)

`resample_target` puts a capture onto the simulation grid `0 : 1/fs : T` with `np.interp`, which holds the
first and last sample outside the capture's time span. No mask says which output rows are extrapolated, and
the cost terms average over all rows. `np.interp` requires increasing abscissae and does not check; a
capture with re-ordered timestamps is interpolated without error.

### Evidence (UD-R-07)

`_series_interp.py:14` and `:19-20`:

```python
    """Linear interpolation of an ``(N, 3)`` series onto ``query_t`` (endpoint clamp)."""
    ...
    for k in range(3):
        out[:, k] = np.interp(query, source_t, source_xyz[:, k])
```

`_align.py:96-98`:

```python
    butt = interp_xyz_series(sim_time, raw_time, raw_butt)
    clubhead = interp_xyz_series(sim_time, raw_time, raw_clubhead)
    quat = slerp_series(sim_time, raw_time, raw_quat)
```

Reproduction (`../evidence/UD-R/repro_f017.py.txt`; clubhead moving at 10 m/s for 0.5 s captured at 100 Hz, impact at
the middle, window 1.0 s, `impact_target_t_s = 0.5`):

```
returned tuple length: 5 (no validity mask)
capture covers sim t in [0.25, 0.75] s of a [0, 1.0] s window (50% of samples)
  t=0.00s clubhead_x= 0.000 m
  t=0.25s clubhead_x= 0.000 m
  t=0.50s clubhead_x= 2.500 m
  t=0.75s clubhead_x= 5.000 m
  t=1.00s clubhead_x= 5.000 m
clubhead speed: 0.0 m/s at t=0.10 (outside), 10.0 m/s at t=0.50 (inside)
position cost of the TRUE motion: valid rows 9.645e-32 m^2, all rows 1.094 m^2
non-monotonic raw_time accepted; max |clubhead - monotonic result| = 0.050000000000000266 m
```

### Fix Specification (UD-R-07)

1. `_align.py::resample_target`: after shifting `raw_time`, add
   `require(np.all(np.diff(raw_time) > 0), "raw_time must be strictly increasing", ...)` (raise `ValueError`).
2. Compute `valid = (sim_time >= raw_time[0] - 1e-12) & (sim_time <= raw_time[-1] + 1e-12)` and return it as a
   sixth element: `(time, butt, clubhead, quat, impact_idx_1based, valid)`. Update every caller of
   `resample_target` in the same PR: `motion_matching/align_to_simulation_grid.py:91`, `loaders/c3d.py:158`,
   `loaders/excel.py:194`, `loaders/matlab_dataset.py:248`, and `tests/unit/motion_matching/test_loaders_align.py`.
3. Add `valid: np.ndarray | None = None` to `ClubTarget` (`src/shared/python/motion_matching/club_target.py:62`;
   and to the body-marker target type used by
   `_body_marker_term`); loaders store the mask. `None` means "all rows valid" so existing fixtures keep
   working.
4. In `cost.py`, make `_position_term`, `_orientation_term` and `_body_marker_term` average over valid rows
   only: `mask = club.valid if club.valid is not None else slice(None)`; divide by the number of valid rows;
   raise `ValueError` when no row is valid. `_anchor_term` must raise when the impact row is not valid.
5. Record the valid fraction in the fit report/provenance so a 50 %-covered target is visible.
6. Do not replace the hold with linear extrapolation.

### Tests to Add (UD-R-07)

`tests/unit/motion_matching/test_align_validity_mask.py`:

- `test_mask_marks_extrapolated_rows` — the repro inputs → `valid.sum() == 51` of 101 and `valid` true exactly on `0.25 ≤ t ≤ 0.75`.
- `test_non_monotonic_time_rejected` — swap two timestamps → `ValueError`.
- `test_position_cost_ignores_invalid_rows` — the true 10 m/s motion scores `< 1e-20` with the mask and `≈ 1.094` (`rel=1e-3`) when `valid=None` is forced.
- `test_half_covered_target_equals_zero_padded_masked_target` — cost of a target covering 50 % of the window equals the cost of the same target padded arbitrarily with `valid=False` rows, `rel=1e-12` (the review's verification).
- `test_anchor_term_requires_valid_impact_row`.

### Acceptance Criteria (UD-R-07)

- [ ] `resample_target` returns a mask and rejects non-increasing time.
- [ ] All five tests pass.
- [ ] Fit reports include the valid fraction.

## Reproduction Scripts

- [`t03_gaps.py.txt`](../evidence/UD-H/t03_gaps.py.txt)
- [`t15_xlsx_e2e.py.txt`](../evidence/UD-H/t15_xlsx_e2e.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
