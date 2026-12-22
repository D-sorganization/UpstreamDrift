# UD-H-12: Hash the Observation Data in `target_content_hash`

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-12`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | implementation-bug                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | None                                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/club_only/fast_matching.py` (lines 240-255, 247-253)

## Problem

The function named `target_content_hash`, used in the fast-matching cache key and checkpoint
compatibility check, hashes only the trial identifier, the sample count, the first and last time and the
median step. Two observations of the same trial with different marker data, calibration or masks get the
same hash, so a cached result or checkpoint from one is accepted for the other.

## Evidence

`fast_matching.py:247-253`:

```python
    payload = {
        "trial_id": observation.trial_id,
        "n_samples": int(times.size),
        "t0": float(times[0]),
        "t_end": float(times[-1]),
        "dt_median": float(np.median(np.diff(times))),
    }
```

Reproduction (`../evidence/UD-H/t07_cachekey.py.txt`; trial `TW_wiffle`, second observation has its face path shifted by 0.25 m):

```
trial TW_wiffle
max |face_xyz_b - face_xyz_a| = 0.25 m
hash a bde45a211dff8f53bfc92970c9cac2049c01734c369db66f7d39f4a1d3fd4d2e
hash b bde45a211dff8f53bfc92970c9cac2049c01734c369db66f7d39f4a1d3fd4d2e
identical: True
```

## Why It Is Wrong

A content hash must change when the content changes; otherwise the cache key
(`fast_matching.py:219-236`) cannot invalidate on re-calibration, the commonest reason to re-run a trial.

## Impact

After a calibration or filtering change the fast matcher can resume from a checkpoint computed for the
old target (skipping already "evaluated" branches) and return the old best match for the new data.

## Fix Specification

1. Hash, in a fixed order, the little-endian `float64` bytes of `native_time_s` and of every numeric
   array field of `ClubObservation` (positions, orientations, calibration transforms) and the bytes of
   every boolean mask, each preceded by its field name and shape; replace NaN by a fixed sentinel
   (`np.nan_to_num(arr, nan=0.0)` plus the `isnan` mask bytes) so equal data hash equally. Iterate
   `dataclasses.fields(observation)` so new fields are included automatically, and fail with `TypeError`
   on a field type the function does not know how to hash.
2. Keep `trial_id` in the payload. Add `"hash_version": 2` so old cache entries and checkpoints stop matching.
3. Update the docstring ("observation clock + trial identity") to describe the content hash.

## Tests to Add

`tests/unit/motion_matching/club_only/test_fast_matching_cache_key.py`:
`test_hash_changes_with_face_path`, `test_hash_changes_with_mask`,
`test_hash_stable_for_equal_content` (two independently built equal observations), and
`test_checkpoint_from_other_content_is_refused` (resume with a shifted observation raises the existing
compatibility error).

## Acceptance Criteria

- [ ] `../evidence/UD-H/t07_cachekey.py.txt` prints `identical: False`.
- [ ] Every array field of `ClubObservation` influences the hash (parametrised test over `dataclasses.fields`).

## Size and Dependencies

S. Invalidates existing fast-matching caches (intended).

## Reproduction Scripts

- [`t07_cachekey.py.txt`](../evidence/UD-H/t07_cachekey.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
