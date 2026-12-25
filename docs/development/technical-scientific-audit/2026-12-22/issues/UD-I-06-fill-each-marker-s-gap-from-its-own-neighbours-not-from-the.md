# UD-I-06: Fill Each Marker's Gap From Its Own Neighbours, Not From the Union Window

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-06`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | numerical-method                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-01`, `UD-I-12`                                                                                          |
| Shares Files With        | `UD-I-01`, `UD-I-12`                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none (the divergence is described, and worked around, in the parity test's own docstring)                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Reproduced with both backends. Where marker A should fill as 27, 38, the Python path gives 37, 48; the Rust path gives 27, 38. **Correction:** the `max_gap` fault is not limited to the Python path. With the wheel installed, a 2-frame gap in A also stayed unfilled when marker B was out for 11 frames, because the Python wrapper deliberately skips frames inside oversized combined gaps to match the fallback. The fix must remove that skip (`_large_gap_frames`) as well. **Severity lowered to Medium:** no file adapter sets `occluded=True`, so for markers read from files this code currently finds no gaps at all (UD-I-01). It affects trajectories flagged by other code, and low-confidence keypoints. It becomes important once UD-I-01 is fixed, so the two belong together.

## Locations

- `src/shared/python/motion_pipeline/preprocessing/gap_fill.py` (lines 151-181, 256-269, 308-309)

## Problem

The pure-Python gap filler finds gaps as runs of frames in which **any** marker is occluded, then interpolates
every occluded marker between the frame before and the frame after that combined run. Two consequences:

1. When another marker is occluded in adjacent frames, a marker is interpolated with the wrong time fraction
   and the wrong anchor frames, so the filled values are wrong.
2. `max_gap` is compared with the combined run length, so a two-frame gap is left unfilled whenever another
   marker is missing for longer than `max_gap` around it.

The Rust kernel fills each marker over its own run. The same call therefore returns different numbers
depending on whether the native wheel is installed.

## Evidence

`gap_fill.py:308-309`, `:322`:

```python
    before = frames[start - 1]
    after = frames[end + 1] if end + 1 < len(frames) else None
...
                t = (i - start + 1) / (end - start + 2)
```

where `start`, `end` bound the combined run (`has_occluded = occ_matrix.any(axis=1)`).

`test_rust_parity.py:181-186` (docstring of the fixture builder):

```
    That distinction matters for parity: the pre-Rust Python path
    (``_linear_interp_markers``) anchors its interpolation ``t`` fraction to
    the *combined* window's start/end, while the Rust kernel fills each
    marker column using its *own* contiguous run. When gaps from different
    markers overlap/touch, those two boundaries diverge and the two paths
    would legitimately compute different (both "correct", but non-identical)
```

Reproduction `../evidence/UD-I/r03_gapfill.py.txt` — marker `A` with x = i² occluded in frames 5–6; marker `B` occluded
in frames 3–8. Actual output:

```
Rust kernel available: False
linear A.x frames 4..7 = [16.0, 37.0, 48.0, 49.0]   (truth [16.0, 25.0, 36.0, 49.0]) | metadata strategy: linear
correct local linear fill (anchors = frames 4 and 7): [27. 38.]
LINEAR, A alone occluded: A.x frames 5,6 = [27.0, 38.0]
A (2-frame gap) while B is out for 11 frames, max_gap=10 -> A filled? False
```

The filled values (37, 48) differ from the local linear answer (27, 38) by 10 units on a 33-unit span and
from the truth (25, 36) by 12. The same marker data gives the right answer when `B` is not occluded.

## Why It Is Wrong

Linear interpolation of a marker across a gap is defined by that marker's last valid sample before the gap
and first valid sample after it. Another marker's visibility carries no information about this marker. The
parity test's statement that both results are "correct" is not tenable: only one of them passes through the
bracketing measurements with constant velocity.

## Impact

Occlusions of different markers overlap in almost every real capture (a club or arm passing in front of the
torso hides several markers with different start and end frames). Filled values are then biased, short gaps
may be skipped, and results change with the installed backend.

## Fix Specification

1. Implement the per-marker mask-based gap search described in UD-I-01 step 2 and delete the union-window
   logic (`has_occluded` reduction and the `(start, end)` list shared by all markers).
2. For each marker and each of its own runs of missing samples bounded by valid samples at `i0` and `i1`:
   fill only if `i1 - i0 - 1 <= max_gap`, using timestamps for the fraction
   (`(t[i] - t[i0]) / (t[i1] - t[i0])`), not frame indices.
3. Runs touching the start or end of the trial are never filled (no extrapolation).
4. Apply the same rule to keypoints (`_linear_interp_keypoints`, `gap_fill.py:256-269`).
5. Rewrite the parity fixture in `test_rust_parity.py` to use overlapping and touching gaps and assert
   Python == Rust to 1e-9. Remove the docstring paragraph quoted above.
6. Do **not** change the Rust kernel to match the old Python behaviour.

## Tests to Add

- `tests/unit/motion_pipeline/preprocessing/test_gap_fill_per_marker.py`:
  - the scenario above → `A.x[5:7] == [27, 38]` exactly, independent of `B`'s occlusion;
  - `A` gap of 2 with `B` out for 11 frames, `max_gap=10` → `A` filled, `B` not filled;
  - non-uniform timestamps → fill uses time fraction;
  - gap at trial start or end → unfilled.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r03_gapfill.py.txt` prints `[16.0, 27.0, 38.0, 49.0]` for the linear case with and without `B`'s gap,
      and `A filled? True` for the `max_gap` case.
- [ ] Python fallback and Rust kernel agree on overlapping-gap fixtures.

## Size and Dependencies

M. Implement together with UD-I-01. UD-I-12 (cubic) builds on the same per-marker structure.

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
