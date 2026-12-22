# UD-H-14: Evaluate the Receipt's Top-of-Backswing Posture at the Detected Top

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-14`                                                                                             |
| Severity                 | Low                                                                                                   |
| Category                 | scientific-accuracy                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Physics                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                             |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 3                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-G-03`, `UD-H-13`, `UD-H-16`, `UD-H-17`                                                            |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `docs/development/full_body_models/RECEIPTS.md` (lines 30)
- `src/shared/python/motion_matching/pipeline/receipt.py` (lines 156-158)
- `src/tools/swing_report_package/bundle_phases.py`

## Problem

Every receipt's `posture_top_of_backswing` is the posture at a hard-coded 0.83 s into the capture.

## Evidence

`receipt.py:156-157`:

```python
    # Top of backswing posture at ~0.83 s
    tob_frame = min(int(round(0.83 * lane.rate_hz)), len(q_ref) - 1)
```

`../evidence/UD-H/t05_tob.py.txt`:

```
Driver rate 360.0 impact-ish frame 475 t 1.3194 | highest pre-impact head-cluster frame 319 t 0.8861 | frame used by receipt 299 t=0.83
   club_face.top_of_backswing_index: 397 t 1.1028
Iron rate 359.0 impact-ish frame 478 t 1.3315 | highest pre-impact head-cluster frame 324 t 0.9025 | frame used by receipt 298 t=0.83
   club_face.top_of_backswing_index: 394 t 1.0975
```

The receipt samples the posture about 0.27 s before the top found by the repository's own detector.

## Why It Is Wrong

The top of the backswing is an event of the swing, not a fixed capture time; it differs between the two
committed captures and will differ more for any other recording.

## Impact

A metadata field (consumed by `pipeline/receipt_schema.py:227` and the reports ledger) describes a
mid-backswing posture under the name "top of backswing". It does not feed acceptance.

## Fix Specification

1. In `write_receipt`, compute the top index with the detector `swing_report_package/bundle_phases.py`
   uses (`club_face.top_of_backswing_index` on the lane's calibrated face-centre path, restricted to
   frames before `lane.impact_index`).
2. When the lane has no impact split or no club triad, write `posture_top_of_backswing: null` and
   `posture_top_of_backswing_reason: "<why>"`; do not fall back to 0.83 s.
3. Add `posture_top_of_backswing_frame` and `_time_s` to the receipt and the schema; update `RECEIPTS.md:30`.

## Tests to Add

`tests/unit/motion_matching/pipeline/test_receipt_top_of_backswing.py::test_frame_is_detected_top` —
stub lane with a face path whose top is at a known frame (not `0.83·rate`); assert the receipt's frame.

## Acceptance Criteria

- [ ] The literal `0.83` no longer appears in `pipeline/receipt.py`.
- [ ] Regenerated driver receipt reports the top at 1.10 ± 0.01 s.

## Size and Dependencies

S. Changes receipt content; regenerate the committed evidence receipts in a follow-up, not in the same PR.

## Reproduction Scripts

- [`t05_tob.py.txt`](../evidence/UD-H/t05_tob.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
