# UD-H-15: Use the Canonical Motion-File Unit Handling in the Tour Viewer's `.mot` Loader

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-15`                                                                                             |
| Severity                 | Low                                                                                                   |
| Category                 | units                                                                                                 |
| Auditor Confidence       | Confirmed-By-Reading                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Physics                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                             |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 3                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-13`                                                                                             |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/tools/tour_matching_viewer/core.py` (lines 473-489)

## Problem

`_load_mot_replay` decides which columns are angles by name suffix (`_tx/_ty/_tz/_px/_py/_pz`,
`TranslationInput*`) when a specification is supplied, and performs no conversion at all when it is not,
even if the file header says `inDegrees=yes`.

## Evidence

`core.py:475-489`:

```python
            if (
                in_degrees
                and not any(
                    name.endswith(suffix)
                    for suffix in ("_tx", "_ty", "_tz", "_px", "_py", "_pz")
                )
                and not name.startswith("TranslationInput")
            ):
                arr = np.deg2rad(arr)
            ...
    else:
        coordinates = table[:, 1:]
```

## Why It Is Wrong

In an OpenSim motion file the header flag applies to rotational coordinates only, and whether a
coordinate is rotational is a property of the model, not of its name. The repository already has a
model-aware implementation (`src/shared/python/motion_pipeline/sources/sto_mot_adapter.py`,
`osim_coordinates.py`). Without a specification the function returns degrees labelled as coordinates
in the same `ReplayData` field that elsewhere holds radians.

## Impact

The GUI always passes a specification (`gui.py:666`), so the visible path is affected only for
translational coordinates with other names. Library callers of `load_replay(path, None)` get degrees.

## Fix Specification

1. Delegate parsing and unit conversion to the canonical adapter in `motion_pipeline/sources/`.
2. If no model/specification is available and the header says degrees, raise
   `ValueError("cannot convert a degrees motion file without the model's coordinate types")`.
3. Remove the suffix list.

## Tests to Add

`tests/unit/tools/test_tour_matching_viewer_mot_units.py`: a two-coordinate file (`pelvis_tilt` 90,
`slide_custom` 0.5, `inDegrees=yes`) with a model declaring the second translational → `[π/2, 0.5]`;
the same file without a model raises.

## Acceptance Criteria

- [ ] No name-suffix unit heuristic remains in `tour_matching_viewer/core.py`.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
