# UD-H-13: Stop Presenting Fixed-Fraction Frames as Top and Impact in the Tour Matching Viewer

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-13`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | scientific-accuracy                                                                                   |
| Auditor Confidence       | Confirmed-By-Reading                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Physics                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                             |
| Size                     | M                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-14`, `UD-H-15`                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/api/services/matched_swings_service.py` (lines 579, 579-584)
- `src/tools/swing_report_package/bundle_phases.py`
- `src/tools/tour_matching_viewer/core.py` (lines 715-734, 779-792)
- `src/tools/tour_matching_viewer/gui.py` (lines 321, 549-554, 616)

## Problem

The viewer's swing events are not detected. "Top" is frame `0.35·N` and "Impact" is frame `0.60·N`; the
"Impact Zone" lasts a further `0.15·N` frames. These indices label the playback transport's event
markers and assign every frame's residual to a phase; the "worst phase" in the residual summary and in
the matched-swings API response comes from them. No caller passes real event indices.

## Evidence

`core.py:724`: `return int(0.35 * n_frames), int(0.60 * n_frames), max(0, n_frames - 1)`

`gui.py:549-554`:

```python
        event_indices = {
            "Address": 0,
            "Top": max(0, min(int(0.35 * (n_frames - 1)), n_frames - 1)),
            "Impact": max(0, min(int(0.60 * (n_frames - 1)), n_frames - 1)),
            "Finish": max(0, n_frames - 1),
        }
```

`compute_residual_summary(self._replay)` is called without `event_indices` at `gui.py:321,344,355,366,616`
and `matched_swings_service.py:579`.

On the committed captures (`../evidence/UD-H/t05_tob.py.txt` / `../evidence/UD-H/t02_desync.py.txt`): driver, 654 frames — the code's Top is frame
228 and Impact frame 392; the repository's own detectors give top of backswing at frame 397
(`club_face.top_of_backswing_index`) and impact at frame 475. Iron, 657 frames — 229 and 394 against 394
and 478. The viewer's "Impact" marker therefore sits on the real top of the backswing in both.

## Why It Is Wrong

Swing tempo varies; the fraction of a recording before the top depends on how long the player stood at
address. The repository already has detectors for both events and the report-package code uses them
(`swing_report_package/bundle_phases.py`).

## Impact

A user pressing "Impact" in the viewer sees the top of the backswing; residuals of the downswing are
reported under "Address / Backswing" and "Top / Early Downswing"; the API field `worst_phase` is wrong
for the same reason.

## Fix Specification

1. Add `detect_replay_events(replay) -> dict[str, int] | None` to `tour_matching_viewer/core.py`: when
   the replay has club-face (or clubhead-marker) trajectories, use
   `model_appearance.club_face.top_of_backswing_index` and the pipeline's impact detection, exactly as
   `swing_report_package/bundle_phases.py` does (factor that code into a shared function rather than
   copying it); return `None` when the needed markers are absent.
2. Pass the result to `compute_residual_summary(..., event_indices=…)` at all six call sites and to
   `PhysicalTimePlayback`.
3. When detection returns `None`: show only "Address" (frame 0) and "Finish" (last frame) on the
   transport, label every frame's phase `"unclassified"`, and set `worst_phase = "unclassified"`.
4. Delete the `0.35` / `0.60` / `0.15` literals. Do not replace them with other fractions.

## Tests to Add

`tests/unit/tools/test_tour_matching_viewer_phase_events.py`:

- `test_events_match_detectors_on_driver_capture` — replay built from `data/C3D_TA_Driver.c3d` target
  markers: Top within ±2 frames of 397, Impact within ±1 frame of 475.
- `test_no_events_without_club_markers` — summary phases are all `"unclassified"`.

## Acceptance Criteria

- [ ] `grep -n "0.35\|0.60" src/tools/tour_matching_viewer/` returns nothing.
- [ ] `worst_phase` in the API response is derived from detected events or is `"unclassified"`.

## Size and Dependencies

M. Reuses the detectors verified in "Verified Correct".

## Reproduction Scripts

- [`t02_desync.py.txt`](../evidence/UD-H/t02_desync.py.txt)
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
