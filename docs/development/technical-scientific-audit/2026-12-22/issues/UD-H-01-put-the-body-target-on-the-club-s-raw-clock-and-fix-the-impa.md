# UD-H-01: Put the Body Target on the Club's Raw Clock and Fix the Impact Index Base

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-01`                                                                                             |
| Severity                 | High                                                                                                  |
| Category                 | implementation-bug                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Confirmed by independent verifier                                                                     |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 1                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | `UD-H-05`                                                                                             |
| Shares Files With        | `UD-H-05`, `UD-H-08`, `UD-H-10`, `UD-H-16`                                                            |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

For both committed C3D files I recovered the raw frame behind each loaded sample by position matching. Club and body samples at the same simulation time come from raw frames 23.6 apart (65.7 ms, driver) and 11.6 apart (32.4 ms, iron). At club impact the loaded wrist markers are 0.37 and 0.53 m (driver) and 0.18 and 0.25 m (iron) from their captured positions. The body impact index is also one sample late (0.251 against 0.250 s). Reach today: the GUI's shared-clock load currently fails first, because its marker-set label is split into letters (UD-H-05), so the affected shipped caller is `scripts/motion_capture/upper_body_planarity_receipt.py`, plus any library user following the documented `impact_source=` advice. Severity stays High because every shared-clock load is wrong and fixing UD-H-05 alone would expose it in the GUI. Fix this one first.

## Locations

- `scripts/motion_capture/upper_body_planarity_receipt.py` (lines 120-124)
- `src/shared/python/motion_matching/body_target.py` (lines 163)
- `src/shared/python/motion_matching/club_target.py` (lines 132)
- `src/shared/python/motion_matching/loaders/_align.py` (lines 100)
- `src/shared/python/motion_matching/loaders/c3d.py` (lines 272)
- `src/shared/python/motion_matching/loaders/c3d_body.py` (lines 220-252, 238-240, 379-406, 389-406, 89-92)
- `src/shared/python/motion_matching/multi_source_target.py` (lines 102-107)
- `src/tools/starting_pose_matcher/gui_source_panel.py` (lines 393-398)
- `tests/unit/motion_matching/test_load_body_target_c3d.py` (lines 78-84)

## Problem

`load_body_target_c3d(..., impact_source=club)` is documented as putting the body markers on the club
target's time grid. It copies the club's time vector, but it places the body samples with a different
raw-time offset: the club was aligned on the clubhead-speed peak, the body is aligned on a wrist-speed
peak found independently in the same file. The two peaks are 12–24 raw frames apart on the repository's
captures, so the "synchronised" body is shifted by 33–67 ms against the club. In addition the club's
1-based `impact_idx` is copied unchanged into `BodyTarget.impact_idx`, which is 0-based, and when the
file has no wrist markers the offset is silently set to 0.0 s.

## Evidence

`src/shared/python/motion_matching/loaders/c3d_body.py:389-406`:

```python
    # Reuse the club's resampled-grid impact index directly so the two
    # clocks land on the same sample. ``impact_idx`` is 0-based on the
    # resampled grid (see ClubTarget contract). Re-deriving it via argmin
    ...
    impact_idx_out = int(impact_source.impact_idx)
    ...
    if event_raw_idx is not None:
        impact_raw = event_raw_idx
    elif any(m in chosen for m in ("RWristTop", "LWristTop")):
        impact_raw = _detect_impact_via_wrist(raw_time, z_up)
    else:
        return sim_time, impact_idx_out, 0.0
    return sim_time, impact_idx_out, float(raw_time[impact_raw]) - impact_target_t_s
```

The contracts it contradicts: `src/shared/python/motion_matching/club_target.py:132`
`if not (1 <= int(t.impact_idx) <= n):`, `src/shared/python/motion_matching/loaders/_align.py:100`
`impact_idx_out = int(np.argmin(np.abs(sim_time - opts.impact_target_t_s))) + 1`, and
`src/shared/python/motion_matching/body_target.py:163` `if not (0 <= int(t.impact_idx) < n):`.

Reproduction (`../evidence/UD-H/t02_desync.py.txt`, condensed; the full script maps the club loader's kept frames back to raw
frames and checks its own reconstruction to 0.00e+00 m):

```python
club = load_club_target_c3d(p, AlignOptions())
body = load_body_target_c3d(p, AlignOptions(), impact_source=club)
ci = club.impact_idx - 1
off_true = raw_time[i_club_raw] - club.time[ci]           # raw-clock offset the club actually used
truth = interp(club.time + off_true, raw_time_b, z_up["LWristTop"])
err = norm(body.marker_xyz[:, k, :] - truth, axis=1)
```

Output:

```
data/C3D_TA_Driver.c3d rate 360.0 frames 654
  club frames kept 607; first kept raw frame 0; internal dropped frames 45
  clubhead-speed peak : raw frame 475  t=1.3194 s
  wrist-speed peak (loader heuristic): raw frame 499  t=1.3861 s
  => body is shifted relative to club by 66.7 ms (24 raw frames)
    RWristTop finite=654 speed-peak t=1.3861 s
    LWristTop finite=654 speed-peak t=1.2528 s
  club.impact_idx=251 (1-based) body.impact_idx=251 (0-based contract): body.time[idx]=0.2510 vs club impact t=0.2500
  LWristTop error of loader body target vs same-raw-clock truth: max 0.561 m, at impact 0.365 m
  |LWristTop - grip cluster centroid| at club impact: loader 0.711 m vs synchronous 0.362 m
data/C3D_TA_Iron.c3d rate 359.0 frames 657
  clubhead-speed peak : raw frame 478  t=1.3315 s
  wrist-speed peak (loader heuristic): raw frame 490  t=1.3649 s
  => body is shifted relative to club by 33.4 ms (12 raw frames)
  LWristTop error of loader body target vs same-raw-clock truth: max 0.292 m, at impact 0.177 m
  |LWristTop - grip cluster centroid| at club impact: loader 0.489 m vs synchronous 0.345 m
```

`_detect_impact_via_wrist` (`c3d_body.py:238-240`) picks the wrist marker with the most finite samples
(both are complete here, and `max` keeps the first candidate, `RWristTop`); the two wrist markers peak
133 ms apart on the driver capture, so the choice of marker alone moves the body by that much. The
comment at `c3d_body.py:89-92` says the marker with the highest speed peak is taken; the code does not do that. The only test of this path,
`tests/unit/motion_matching/test_load_body_target_c3d.py:78-84`, asserts `body.time == club.time` and
cannot see the shift.

## Why It Is Wrong

Body and club markers of one C3D file share one camera clock. If the club sample at simulation time `t`
was taken from raw time `t + Δ_club`, the body sample at `t` must come from the same raw time. The loader
uses `Δ_body = t_wrist_peak − t_impact_target` instead of `Δ_club`. A wrist-marker speed peak is not an
estimate of impact: on the driver capture `LWristTop` peaks 67 ms before the clubhead and `RWristTop`
67 ms after it; on the iron capture 67 ms before and 33 ms after. The
index-base error is a direct contradiction of the two dataclass validators quoted above.

## Impact

Any consumer of `MultiSourceTarget` built the recommended way (`multi_source_target.py:106` tells callers
to pass `impact_source=`), the Starting Pose Matcher (`gui_source_panel.py:396`) and
`scripts/motion_capture/upper_body_planarity_receipt.py:123` receive body markers that are 0.18–0.37 m
away from where the hands were when the club was at the recorded position; the hand-to-grip distance at
"impact" reads 0.49–0.71 m instead of 0.35–0.36 m. A body-plus-club cost built on this target fits a pose
that never occurred. `BodyTarget.impact_idx` points one sample (1 ms at the default 1 kHz) after impact.

## Fix Specification

1. In `loaders/c3d.py` (`load_club_target_c3d`), record the raw-clock offset used for alignment: add a
   field `raw_time_offset_s: float | None = None` to `ClubTarget` (`club_target.py`), defined as
   `raw_file_time − sim_time` for the same physical instant, where raw file time is
   `frame_index / rate` of the C3D file (not the re-zeroed loader clock; add back the first kept frame's
   time that `c3d.py:272` subtracts). Fill it in every C3D branch; leave `None` in the Excel/`.mat`/synthetic
   loaders.
2. In `c3d_body._align_to_club_clock`: when `impact_source.raw_time_offset_s` is not `None` **and**
   `impact_source.source.sha256` equals the SHA-256 of the body file, return
   `(sim_time, impact_source.impact_idx - 1, impact_source.raw_time_offset_s)` and do not call
   `_detect_impact_via_wrist`.
3. When the club source is a different file (or has no offset), keep event-based alignment if an event
   label was requested; otherwise raise `ValueError("cannot place body markers on the club clock: the club target comes from a different capture and no event label was given")`.
   Delete the `return sim_time, impact_idx_out, 0.0` branch.
4. Always convert the index: `impact_idx_out = int(impact_source.impact_idx) - 1`; correct the comment.
5. Keep `_detect_impact_via_wrist` only for `_align_to_own_clock` (no club available) and rename the
   quantity it returns in logs and provenance to `wrist_speed_peak` so it is not read as impact.
6. Do not widen the `±5` frame tolerance in `test_load_body_target_c3d_happy_path` to make it pass.

## Tests to Add

`tests/unit/motion_matching/test_load_body_target_c3d.py`:

- `test_shared_clock_body_is_synchronous_with_club` — for both fixtures, load club and body with
  `impact_source=club`; rebuild the grip-cluster centroid from the body loader's own raw read
  (`_read_z_up_markers` with the three `Marker_3:3:*` labels) on the same grid and assert it equals
  `club.butt` to 1 mm at every sample where both are finite (expected: identical data, same clock).
- `test_shared_clock_impact_index_is_zero_based` — assert `body.impact_idx == club.impact_idx - 1` and
  `abs(body.time[body.impact_idx] - 0.25) < 0.5e-3`.
- `test_shared_clock_without_common_capture_raises` — synthetic `ClubTarget` with another SHA and no
  event label must raise `ValueError`.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t02_desync.py.txt` prints a body-versus-club shift of 0.0 ms and an LWristTop error below 1 mm on both fixtures.
- [ ] `BodyTarget.impact_idx == ClubTarget.impact_idx − 1` on the shared-clock path.
- [ ] No code path returns a time offset of exactly 0.0 by default.
- [ ] The three new tests pass; the existing loader tests pass unchanged.

## Size and Dependencies

M. Touches the `ClubTarget` dataclass (other auditor's module, additive optional field). Do before UD-H-05,
which unblocks the same GUI path.

## Reproduction Scripts

- [`t02_desync.py.txt`](../evidence/UD-H/t02_desync.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
