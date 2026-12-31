# UD-H-08: Compare C3D Event Times With File Time, Not the Loader's Re-Zeroed Clock

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-08`                                                                                             |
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
| Related                  | `UD-H-01`                                                                                             |
| Shares Files With        | `UD-H-01`, `UD-H-05`, `UD-H-10`, `UD-H-16`                                                            |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/loaders/c3d.py` (lines 222-274, 271-272, 330-345, 332-337)
- `src/shared/python/motion_matching/loaders/c3d_body.py` (lines 281-292)

## Problem

When a caller asks for alignment on a labelled C3D event, the loader finds the frame nearest to the
event time. The event time is in the file's time origin. The club loader's time vector has been
re-zeroed to the first frame that survived cluster-pose extraction, so the two clocks differ by the
length of any leading occlusion. The comment says the origin is subtracted; the code does not do it.

## Evidence

`c3d.py:332-337`:

```python
                # ``raw_time`` is referenced to its own zero (the first frame
                # in the trace). C3D ``EVENT.TIMES`` are referenced to the
                # capture's time origin, so subtract the same origin we
                # stripped from ``raw_time``.
                target_t = float(ev.time)
                idx = int(np.argmin(np.abs(raw_time - target_t)))
```

`c3d.py:271-272`: `time = time[keep]` / `time = time - float(time[0])`.

Reproduction (`../evidence/UD-H/t13_event.py.txt`; 100 Hz, first 30 club frames dropped, event at file time 1.00 s):

```
event at file time 1.00 s (file frame 100)
index returned into the kept arrays: 100 -> file frame 130 (file time 1.30 s)
correct index into the kept arrays : 70
alignment error: 300 ms
```

## Why It Is Wrong

`t_loader = t_file − t_file[first kept frame]`, so the event must be looked up at
`ev.time − t_file[first kept frame]`. A second, related defect sits in the reader the loader depends on
(Tools `sidekick/lab/bio/c3d_reader.py:789-790`, outside this slice): for the standard 2×N `EVENT:TIMES`
array it keeps only row 1 (seconds) and drops row 0 (minutes), so an event later than 60 s loses whole
minutes.

## Impact

Event-based alignment is the path the loader recommends over the speed heuristic. On any capture whose
club cluster is occluded at the start, impact is placed late by the occluded duration; the default 0.3 s
window then contains the wrong part of the swing. Untested: the fixtures have no events.

## Fix Specification

1. Make `_cluster_pose_from_dataframe` (`c3d.py:222-274`) return the stripped origin
   (`t0 = float(time[keep][0])` before re-zeroing) alongside its arrays; do the same in the non-cluster
   branch (origin 0.0 if it does not re-zero).
2. Pass `time_origin_s=t0` to `_resolve_alignment_index` and use `target_t = float(ev.time) - time_origin_s`.
3. If `target_t` is outside `[raw_time[0] − 0.5/rate, raw_time[-1] + 0.5/rate]` raise `ValueError`
   naming the event, its time and the usable span; do not clamp.
4. In `c3d_body._resolve_event_raw_index` (`:281-292`) the body clock is not re-zeroed; add the same
   out-of-range error there.
5. File a Tools issue for the minutes row (`60 * times[0, :] + times[1, :]`); do not patch `vendor/`.

## Tests to Add

`tests/unit/motion_matching/test_loaders_c3d_event_alignment.py`:

- `test_event_index_accounts_for_leading_dropped_frames` — the `../evidence/UD-H/t13_event.py.txt` arrays; expected index 70.
- `test_event_outside_usable_span_raises`.
- An end-to-end case written with `ezc3d` (a 2 s synthetic club cluster with NaN in the first 30 frames
  and an `EVENT` at 1.00 s): `load_club_target_c3d(..., event_label_for_alignment="Impact")` places the
  frame of file time 1.00 s at `impact_target_t_s` within half a sample.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t13_event.py.txt` reports an alignment error of 0 ms.
- [ ] No `np.argmin(np.abs(raw_time - ev.time))` on a re-zeroed clock remains in `loaders/`.

## Size and Dependencies

S. Shares the "raw time origin" concept with UD-H-01 step 1; implement that field once.

## Reproduction Scripts

- [`t13_event.py.txt`](../evidence/UD-H/t13_event.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
