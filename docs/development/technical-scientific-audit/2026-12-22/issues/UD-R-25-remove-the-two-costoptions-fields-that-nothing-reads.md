# UD-R-25: Remove the Two `CostOptions` Fields That Nothing Reads

| Field                    | Value                                                                                                                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-25`                                                                                                                                                                                   |
| Severity                 | Low                                                                                                                                                                                         |
| Category                 | docs-vs-code                                                                                                                                                                                |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                                                                                        |
| Independent Verification | Not independently re-verified                                                                                                                                                               |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review                                                                                                                 |
| Suggested Issue Template | Bug                                                                                                                                                                                         |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                       |
| Size                     | S                                                                                                                                                                                           |
| Suggested Assignee       | Low-level agent                                                                                                                                                                             |
| Wave                     | 3                                                                                                                                                                                           |
| Depends On               | None                                                                                                                                                                                        |
| Related                  | None                                                                                                                                                                                        |
| Shares Files With        | `UD-H-04`, `UD-H-10`                                                                                                                                                                        |
| Owner Decision Needed    | No                                                                                                                                                                                          |
| Prior Coverage           | F-UD-026 (Low) — **partly fixed**: `q_orientation_repr` is now honoured (`cost.py:191`) and `BallProperties.cl0/cl1/cl2` are documented as serialization-only; these two fields remain dead |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                              |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/default_cost_options.m`
- `src/shared/python/motion_matching/cost.py` (lines 73-75, 75, 85-86, 86)
- `src/shared/python/motion_matching/loaders/_align.py`

## Problem

`CostOptions.time_alignment` and `CostOptions.resample_to_hz` are documented as controlling alignment and
sample rate. No code reads them from a `CostOptions` object; setting them changes nothing.

## Evidence

`cost.py:85-86`:

```python
    time_alignment: TimeAlignment = "impact"
    resample_to_hz: float = 1000.0
```

`grep -rn resample_to_hz` over the Python tree returns only `cost.py:75` and `cost.py:86`. Reads of
`.time_alignment` elsewhere belong to other option types (for example `AlignOptions` in
`src/shared/python/motion_matching/loaders/_align.py`).

## Why It Is Wrong

An option that is accepted and ignored tells the caller that a setting took effect when it did not.

## Impact

A user who sets `resample_to_hz=500` gets the grid of the loader. No default result changes.

## Fix Specification

1. Delete both fields, their docstring lines and the `TimeAlignment` alias if it becomes unused.
2. Add one sentence to the class docstring: alignment and sample rate are set by the target loader
   (`AlignOptions`), and the MATLAB fields of the same names in `default_cost_options.m` have no Python counterpart.
3. `CostOptions` is a frozen dataclass, so a caller that passes a removed field gets a `TypeError`; that is the
   intended behaviour. Do not add a shim that ignores the argument.

## Tests to Add

In `tests/unit/motion_matching/test_cost.py`: `test_every_cost_option_changes_the_cost` — for each remaining field,
change it alone on a fixture where it applies and assert that the cost changes.

## Acceptance Criteria

- [ ] `CostOptions(resample_to_hz=500.0)` raises `TypeError`.
- [ ] The new test covers every field of the dataclass (it iterates `dataclasses.fields`).

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
