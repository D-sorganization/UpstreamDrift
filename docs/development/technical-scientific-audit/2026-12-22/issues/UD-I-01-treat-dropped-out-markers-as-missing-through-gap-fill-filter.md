# UD-I-01: Treat Dropped-Out Markers as Missing Through Gap Fill, Filter and Resample

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-01`                                                                                                     |
| Severity                 | High                                                                                                          |
| Category                 | implementation-bug                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | L                                                                                                             |
| Suggested Assignee       | Senior agent or interactive session                                                                           |
| Wave                     | 1                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-06`, `UD-I-13`                                                                                          |
| Shares Files With        | `UD-I-06`, `UD-I-12`                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Checked on real captures in the repository, not only synthetic data. In `data/C3D_TA_Driver.c3d` 717 samples in 11 markers are missing; they arrive as NaN and the adapter drops the key, never setting `occluded`. `gap_fill` then filled 0 of them. Compared with the same data filled per marker first, a 12 Hz Butterworth moved _measured_ samples by 0.45 to 2.06 m, and `RShoulderTop`, absent in frame 0, vanished from all 654 frames. Resampling placed 116 marker samples at exactly (0,0,0), flagged as measured. **Severity lowered from Critical:** no default step filters or resamples. Preprocessing runs only through the library functions or an explicit `run-config` request, and in every run I made of `MotionPipeline` on a marker file the pipeline then stopped with "No skeleton provided", so no corrupted result reached a user through the API.

## Locations

- `src/motion_capture/opencap_ingest/augmenter.py` (lines 548)
- `src/shared/python/motion_pipeline/preprocessing/_frame_arrays.py` (lines 37-47)
- `src/shared/python/motion_pipeline/preprocessing/gap_fill.py` (lines 171-178)
- `src/shared/python/motion_pipeline/sources/c3d_adapter.py` (lines 291-295)

## Problem

The C3D and TRC adapters represent an occluded marker by leaving its key out of that frame's `markers` dict.
No adapter ever sets `occluded=True`. The preprocessing layer only understands `occluded=True`:

- `gap_fill` finds no gap, fills nothing and reports nothing;
- `markers_to_array` writes `(0, 0, 0)` for an absent marker, so the Butterworth filter sees a step to the lab
  origin and smears it into the neighbouring measured samples;
- the marker set is taken from frame 0 only, so a marker absent in frame 0 is deleted from every frame of the
  filtered output;
- `resample` interpolates through the zeros and returns the marker in every output frame with
  `occluded=False`.

## Evidence

`c3d_adapter.py:291-295` (Rust path; the ezc3d path at `:388-390` is the same):

```python
                if has_nan_coordinate(x, y, z):
                    continue
                markers[name] = marker_ctor(
                    name=name, x=x, y=y, z=z, residual=None, occluded=False
                )
```

`_frame_arrays.py:37-47`:

```python
    marker_names = list(frames[0].markers.keys())
    num_markers = len(marker_names)
    data = np.zeros((num_frames, num_markers, 3))

    for i, frame in enumerate(frames):
        for j, name in enumerate(marker_names):
            if name in frame.markers:
                marker = frame.markers[name]
                data[i, j, 0] = marker.x
```

`gap_fill.py:171-178` (absent keys fall to the branch that can only see `occluded` flags of present markers):

```python
        if markers.keys() == reference_keys:
            # Fast path: uniform marker schema, fully vectorizable reduction.
            for j, name in enumerate(marker_names):
                occ_matrix[i, j] = markers[name].occluded
        else:
            # Rare non-uniform schema: fall back to a per-frame scan, but
            # still fold the result into the same matrix/any() reduction.
            occ_matrix[i, 0] = any(m.occluded for m in markers.values())
```

Reproduction `../evidence/UD-I/r02_dropout_pipeline.py.txt` — a stationary marker `A` at x = 1.000 m, 100 Hz, absent in
frames 30–32 exactly as the adapters emit it; then `gap_fill(LINEAR, max_gap=10)`,
`apply_filter(BUTTERWORTH, cutoff=12, order=2)`, `resample(200 Hz)`. Actual output:

```
gap_fill filled the drop-out?  False | metadata gap_filled = None
A.x (true value 1.000 everywhere) frames 24..38 after filter:
   [1.028 1.035 1.017 0.949 0.805 0.597   nan   nan   nan 0.597 0.805 0.949 1.017 1.035 1.028]
  max |error| on *measured* samples: 0.403 m
marker B absent in frame 0 only -> frames that still contain B after filter: 0 of 60
resample 100->200 Hz: A present in all 119 frames, occluded flags: {False} | min A.x = 0.0
```

A repository-wide grep finds one producer of `occluded=True` (`src/motion_capture/opencap_ingest/augmenter.py:548`);
no source adapter sets it.

## Why It Is Wrong

A missing sample is not a measurement of the origin. Filtering a series that contains a step to zero convolves
that step into valid data (here 40 cm at the first neighbour, still 2.8 cm six frames away). Emitting an
interpolated-through-zero point with `occluded=False` presents fabricated data as measured. Gap filling exists
precisely for this case and silently does nothing.

## Impact

Any optical capture with an occlusion (routine for wrist, club and hip markers in a golf swing) produces
corrupted marker trajectories as soon as a filter or resample step is configured, with no warning. The
corruption then propagates into scaling, inverse kinematics and inverse dynamics. Markers that happen to be
missing in the first frame disappear entirely.

## Fix Specification

1. In `_frame_arrays.py` add `marker_names_union(frames) -> list[str]` (ordered by first appearance over all
   frames) and `markers_to_array_masked(frames) -> tuple[np.ndarray, np.ndarray, list[str]]` returning
   coordinates with `np.nan` for missing samples, a boolean `valid` mask `(frames, markers)` and the names. A
   sample is missing when the key is absent **or** `occluded is True`.
2. Rewrite `_find_gaps_markers` and the marker fill routines in `gap_fill.py` to work per marker on that mask
   (this is also the fix for UD-I-06): a gap is a run of missing samples of one marker bounded by two valid
   samples of the same marker; fill it only when its length ≤ `max_gap`; insert the filled `Marker` with
   `occluded=False`; count filled samples in `metadata["gap_filled"]` and unfilled runs in
   `metadata["gaps_unfilled"]`.
3. In `filter.py` marker path: build the masked array; for each marker filter each contiguous valid run
   separately; leave missing samples missing (key absent in the output frame). A run shorter than the filter's
   minimum length (for Butterworth, `3 * (2 * order + 1)` samples, the SciPy `filtfilt` default pad) is passed
   through unfiltered and counted in `metadata["filter_runs_unfiltered"]`.
4. In the resample path (`array_to_marker_frames_at_timestamps` and its caller): an output sample is valid
   only when both bracketing source samples of that marker are valid (or it coincides with a valid source
   sample); otherwise omit the key. Never interpolate across a missing sample.
5. Replace `frames[0].markers.keys()` with the union names in `array_to_marker_frames` and
   `array_to_marker_frames_at_timestamps`.
6. Apply the same mask rule to the Rust dispatch: pass NaN-masked arrays only to kernels that are documented
   to accept NaN; otherwise run the per-run logic in Python around the kernel call.
7. Do **not** change the adapters to emit zero or last-known coordinates with a flag; do **not** widen any test
   tolerance; do **not** make filter or resample raise on missing data by default (existing callers rely on
   pass-through of complete trajectories).

## Tests to Add

- `tests/unit/motion_pipeline/preprocessing/test_missing_markers.py`:
  - stationary marker with a 3-frame key-absent gap: after `gap_fill(LINEAR, max_gap=10)` the marker is present
    in all frames, every value equals the constant to 1e-12, `metadata["gap_filled"] == 3`;
  - same input without gap fill, through `apply_filter(BUTTERWORTH, 12 Hz)`: every sample that was measured
    stays within 1e-9 of the constant; the three missing frames still lack the key;
  - marker absent in frame 0 only: present in frames 1..N−1 after filtering;
  - `resample` 100 → 200 Hz of the gapped input: no output sample lies outside `[min, max]` of the measured
    values; output frames whose time falls inside the gap lack the key;
  - the same four cases with `occluded=True` instead of an absent key give identical results.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r02_dropout_pipeline.py.txt` prints `max |error| on *measured* samples: 0.000 m`, `60 of 60` for
      marker B, and no `0.0` minimum after resampling.
- [ ] No code path in `preprocessing/` writes a coordinate for a sample whose source was missing, except
      `gap_fill`.
- [ ] `metadata` reports the number of filled and unfilled samples.
- [ ] Existing preprocessing unit tests pass unchanged.

## Size and Dependencies

L. Do together with UD-I-06 (same functions). UD-I-13 touches the same resample helpers.

## Reproduction Scripts

- [`r02_dropout_pipeline.py.txt`](../evidence/UD-I/r02_dropout_pipeline.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
