# UD-H-05: Translate the Marker-Set Label to Marker Names Before Loading a Body Capture

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-05`                                                                                             |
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
| Depends On               | `UD-H-01`                                                                                             |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-01`, `UD-H-08`, `UD-H-16`                                                                       |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/loaders/body_json.py`
- `src/shared/python/motion_matching/loaders/c3d_body.py` (lines 336-350, 343-349)
- `src/tools/starting_pose_matcher/gui_source_panel.py` (lines 393-398, 397)
- `src/tools/starting_pose_matcher/session_schema.py` (lines 61-67)

## Problem

The Starting Pose Matcher's body-source row passes the text of its marker-set combo box
(`"Anatomical 28"`, `"Lower body only"`, `"Upper body only"`, `"All markers"`) as the `marker_set`
argument. The loader expects a sequence of marker names; a string is a sequence of characters, so it asks
the C3D file for markers named `A`, `n`, `a`, … and raises. Every body load from this panel fails.

## Evidence

`gui_source_panel.py:397`: `marker_set=self.combo_marker_set.currentText(),`

`c3d_body.py:343-349`:

```python
        chosen = tuple(requested)
        ...
    missing = [m for m in chosen if m not in available_set]
    if missing:
        raise ValueError(f"Requested markers not present in C3D file: {missing}")
```

Reproduction (`../evidence/UD-H/t04_markerset.py.txt`, calls `load_body_target(Path("data/C3D_TA_Driver.c3d"), opts=AlignOptions(), impact_source=None, marker_set=label)` for each label in `DEFAULT_BODY_MARKER_SETS`):

```
'Anatomical 28' -> ValueError Requested markers not present in C3D file: ['A', 'n', 'a', 't', 'o', 'm', 'i', 'c', 'a', 'l', ' ', '2', '8']
'Lower body only' -> ValueError Requested markers not present in C3D file: ['L', 'o', 'w', 'e', 'r', ' ', 'b', 'o', 'd', 'y', ' ', 'o', 'n', 'l', 'y']
'Upper body only' -> ValueError Requested markers not present in C3D file: ['U', 'p', 'p', 'e', 'r', ' ', 'b', 'o', 'd', 'y', ' ', 'o', 'n', 'l', 'y']
'All markers' -> ValueError Requested markers not present in C3D file: ['A', 'l', 'l', ' ', 'm', 'a', 'r', 'k', 'e', 'r', 's']
```

## Why It Is Wrong

`load_body_target_c3d` documents `marker_set` as `Sequence[str] | None` of marker names; a display label
is not one. The GUI swallows the error into a warning dialog (`gui_source_panel.py:399-400`), so the
feature looks like a bad file rather than a bug.

## Impact

Body mocap cannot be loaded in the Starting Pose Matcher at all, so the club-plus-body workflow the panel
advertises is unusable. (Once this is fixed, UD-H-01 becomes reachable from the GUI.)

## Fix Specification

1. In `session_schema.py` add `BODY_MARKER_SETS: dict[str, tuple[str, ...] | None]` mapping each label to
   names: `"Anatomical 28"` → `default_anatomical_marker_set()` (from `loaders/c3d_body.py`);
   `"All markers"` → a sentinel handled in step 3; lower/upper → two explicit tuples that partition
   `default_anatomical_marker_set()` (hip, knee, ankle, heel and toe markers versus everything else).
   Define them next to the anatomical tuple in `loaders/c3d_body.py` (the tuple ending at `:87`) and add
   a module-level assertion that the two tuples are disjoint and together equal the anatomical set.
2. In `gui_source_panel._load_body` pass `marker_set=BODY_MARKER_SETS[label]`.
3. In `c3d_body._resolve_marker_set` reject a bare `str` with
   `TypeError("marker_set must be a sequence of marker names, not a string")`, and accept the sentinel
   `ALL_MARKERS` (module constant) meaning "every point label in the file".
4. Apply the same `str` guard in `loaders/body_json.py` where `marker_set` is filtered.

## Tests to Add

`tests/unit/tools/starting_pose_matcher/test_marker_set_labels.py`:

- `test_every_label_loads_the_driver_capture` — each label resolves and `load_body_target` returns a
  `BodyTarget` whose marker names equal the resolved tuple (27 names for the anatomical set at this commit: `len(default_anatomical_marker_set()) == 27`).
- `test_string_marker_set_is_rejected` — `load_body_target_c3d(..., marker_set="Anatomical 28")` raises `TypeError`.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t04_markerset.py.txt` prints `OK` for all four labels.
- [ ] A string `marker_set` raises `TypeError` in both body loaders.

## Size and Dependencies

S. Do together with or after UD-H-01.

## Reproduction Scripts

- [`t04_markerset.py.txt`](../evidence/UD-H/t04_markerset.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
