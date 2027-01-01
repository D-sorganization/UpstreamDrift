# UD-H-03: Map Workbook Event Samples Onto the Time Base the Starting Pose Matcher Actually Displays

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-03`                                                                                             |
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
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-04`, `UD-H-10`                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The real workbook is private, so I built sheets for three trials using the layout documented in `CLUB_IK_SPEC.md` and `TEST_TRIALS.md` (event band in row 1, data from row 4, centimetres, 240 Hz) and the event samples recorded in `workbook_identity.py`. Using the tool's own loader and its frame-lookup methods, sheets of 771–882 rows became 301-row tables. Address resolved to 11 ms before impact (true: about 1,170 ms before); Top, Impact and Finish all resolved to the last row, 50 ms after impact. The "Impact" club target was 1.39 m off on this constructed swing; that distance depends on the swing, while the row mapping depends only on the loader and the event numbers. The path is live through the `motion_target_preview` tile (status `ready`), and the frame-slider override that avoids it is off by default. The fix specification is sound.

## Locations

- `src/shared/python/motion_matching/loaders/excel.py` (lines 181-187, 188-191)
- `src/tools/starting_pose_matcher/core.py` (lines 196-200, 496-505, 503-505)
- `src/tools/starting_pose_matcher/gui_main_widget.py` (lines 988-998)
- `src/tools/starting_pose_matcher/gui_render_mixin.py` (lines 100-104, 112-125)

## Problem

The Starting Pose Matcher loads a workbook sheet twice: the motion through `load_mocap_xlsx`, the event
markers (Address, Top, Impact, Finish) through `read_event_header`. Since `load_mocap_xlsx` was switched to
the canonical `ClubTarget` loader, the motion is no longer the whole sheet: it is the default
`AlignOptions()` window, 0.3 s resampled to 1 kHz with impact at 0.25 s (301 rows). The event markers are
still row numbers of the full 240 Hz sheet (A=240, T=412, I=519, F=832 for sheet `TW_wiffle`,
`club_only/workbook_identity.py:56`). The GUI clamps them into the 301-row table, so every event resolves
to a frame within 50 ms of impact.

## Evidence

`src/tools/starting_pose_matcher/core.py:503-505`:

```python
    target = load_club_target(Path(xlsx_path), sheet=sheet_name, opts=AlignOptions())
    return _clubtarget_to_dataframe(target)
```

`src/shared/python/motion_matching/loaders/excel.py:188-191`:

```python
    impact_raw = detect_impact_index(raw_time, raw_clubhead)
    sim_time, butt, clubhead, quat, impact_idx = resample_target(
        raw_time, raw_butt, raw_clubhead, raw_quat, impact_raw, opts
    )
```

`src/tools/starting_pose_matcher/core.py:196-200` and `gui_render_mixin.py:100-104`:

```python
    def frame_for(self, label: str) -> int | None:
        v = getattr(self, f"{label}_sample", float("nan"))
        ...
        return max(0, int(v) - 1)
```

```python
    def _frame_for(self, label: str) -> int | None:
        f = self.events.frame_for(label)
        ...
        return max(0, min(f, len(self.df) - 1))
```

Reproduction 1 (`../evidence/UD-H/t15_xlsx_e2e.py.txt`): a workbook written in the legacy sheet layout (three header rows,
event band `A 240 T 412 I 519 F 832` in row 1, 882 data rows at 240 Hz in centimetres, a 1 m club whose
speed peaks at row 519) is read with the tool's own `load_mocap_xlsx` and `read_event_header`; each event
is then resolved exactly as `gui_render_mixin._frame_for` does and compared with the sheet row it names:

```
sheet: 882 rows at 240 Hz; events A=240 T=412 I=519 F=832
load_mocap_xlsx -> 301 rows, time 0.000..0.300 s; shaft length 1.000 m
  event A: sheet row 240 -> GUI row 239; |GUI clubhead - sheet clubhead at the event| = 0.577 m
  event T: sheet row 412 -> GUI row 300; |GUI clubhead - sheet clubhead at the event| = 1.440 m
  event I: sheet row 519 -> GUI row 300; |GUI clubhead - sheet clubhead at the event| = 1.660 m
  event F: sheet row 832 -> GUI row 300; |GUI clubhead - sheet clubhead at the event| = 1.038 m
```

Reproduction 2 (`../evidence/UD-H/t09_spm_events.py.txt`), the same at array level, with the time offsets:

```
raw sheet: 900 rows at 240 Hz (3.75 s); detected raw impact row 519 (sheet says I=519)
DataFrame handed to the GUI: 301 rows, time 0.000..0.300 s, impact row 251 (1-based)
  event A: sheet row  240 -> GUI row 239 =   -11.0 ms from impact; the event is really  -1162.5 ms from impact
  event T: sheet row  412 -> GUI row 300 =   +50.0 ms from impact; the event is really   -445.8 ms from impact
  event I: sheet row  519 -> GUI row 300 =   +50.0 ms from impact; the event is really     +0.0 ms from impact
  event F: sheet row  832 -> GUI row 300 =   +50.0 ms from impact; the event is really  +1304.2 ms from impact
```

## Why It Is Wrong

An index is meaningful only on the time base it was defined on. Event samples are 1-based rows of the raw
sheet at its native rate; the DataFrame rows are 1 ms steps of a window that starts 0.25 s before impact.
The address frame of a swing is more than a second before impact and is not in the window at all.

## Impact

The tool exists to match a model pose to the measured club at Address, Top and Impact. Its residual
read-out (`gui_render_mixin.py:127-152`, "|Δmid| … mm"), the shaft-snap (`gui_main_widget.py`), the
trace windows (`gui_render_mixin.py:247-248`) and the Address-to-Impact time mapping
(`gui_main_widget.py:737-758`) all use `_frame_for`. With real sheets the "Address" target is the club
11 ms before impact and the "Impact" target is the club 50 ms after impact. The two tests that load the
real workbook (`tests/unit/engines/simscape/three_d_gui/test_starting_pose_matcher.py:542-570`) only check
`len(df) > 100`, column names and a 0.7–1.4 m shaft length, so they pass.

## Fix Specification

1. In `core.load_mocap_xlsx`, stop resampling: add a keyword `full_capture: bool = True`. When true, read
   the sheet with the legacy parser the Excel loader already uses (`loaders/excel._import_mocap_loader().process_excel_sheet`),
   apply the same centimetre correction as `excel.py:181-187` (factor `0.01 / 0.0254`), and return every
   raw row at the native rate with a `time` column in seconds from the first row. Factor the unit
   correction into one helper in `loaders/excel.py` (for example `raw_sheet_in_metres(path, sheet)`) and
   call it from both places; do not copy the constant.
2. Keep the resampled path available as `full_capture=False` for callers that want the simulation window,
   and in that case also return the mapping from raw rows to window rows.
3. In `MocapEvents.frame_for` keep the 1-based-to-0-based conversion; in `gui_render_mixin._frame_for`
   replace the silent clamp with: return `None` (event unavailable) when `f >= len(self.df)`, and show
   "event outside loaded data" in the residual line.
4. Remove the unit heuristic at `core.py:488-492` (`if median shaft > 1.4: scale by CM_TO_M / 0.0254`);
   after step 1 the units are fixed in one place.
5. Update the module docstring (`core.py:24`) and the tile documentation to state the time base.

## Tests to Add

`tests/unit/tools/starting_pose_matcher/test_core_xlsx_adapters.py`:

- `test_event_samples_index_the_returned_frame` — build a small workbook in the legacy layout with a known
  speed peak at row `I` and a stationary club up to row `A`; assert
  `df.iloc[events.frame_for("I")]` is the peak-speed row (clubhead position equal to the sheet row to
  1e-9 m) and `df.iloc[events.frame_for("A")]` equals sheet row `A`.
- `test_out_of_range_event_is_unavailable` — events beyond the table return `None` from `_frame_for`.
  `tests/unit/engines/simscape/three_d_gui/test_starting_pose_matcher.py`: extend the real-workbook test to
  assert `len(df) >= events.F_sample` for sheet `TW_ProV1`.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t15_xlsx_e2e.py.txt` reports a clubhead difference below 1 mm for A, T, I and F.
- [ ] `load_mocap_xlsx` returns one row per sheet row by default.
- [ ] No index is clamped silently in `_frame_for`.
- [ ] The centimetre correction exists in exactly one function.

## Size and Dependencies

M. Independent of the other findings; touches `loaders/excel.py` (shared helper) and the tool.

## Reproduction Scripts

- [`t09_spm_events.py.txt`](../evidence/UD-H/t09_spm_events.py.txt)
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
