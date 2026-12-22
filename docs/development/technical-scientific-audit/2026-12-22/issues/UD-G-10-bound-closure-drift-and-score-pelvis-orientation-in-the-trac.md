# UD-G-10: Bound Closure Drift and Score Pelvis Orientation in the Tracked Kinetic Match

| Field                    | Value                                                                                                                                                                                                                                                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-G-10`                                                                                                                                                                                                                                                                      |
| Severity                 | Medium                                                                                                                                                                                                                                                                         |
| Category                 | validation-gap                                                                                                                                                                                                                                                                 |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                                                                                                                                                                           |
| Independent Verification | Not independently re-verified                                                                                                                                                                                                                                                  |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals)                                                                                                                                                           |
| Suggested Issue Template | Bug                                                                                                                                                                                                                                                                            |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                                                                                                          |
| Size                     | S                                                                                                                                                                                                                                                                              |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                                                                                                |
| Wave                     | 2                                                                                                                                                                                                                                                                              |
| Depends On               | None                                                                                                                                                                                                                                                                           |
| Related                  | `UD-G-01`, `UD-G-04`                                                                                                                                                                                                                                                           |
| Shares Files With        | `UD-G-01`, `UD-G-03`, `UD-G-04`, `UD-G-05`, `UD-H-02`                                                                                                                                                                                                                          |
| Owner Decision Needed    | No                                                                                                                                                                                                                                                                             |
| Prior Coverage           | Already reported as Weakness 1 (High) and Weakness 2 (Medium) in `docs/critiques/2026-12-18/weaknesses.md`. Both are unchanged in the current tree. They are carried here so the fix plan for the receipt is complete; no new evidence is claimed beyond confirming the lines. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                                                                                                 |

## Locations

- `docs/development/full_body_models/full_body_spec_v1.json`
- `src/shared/python/motion_matching/acceptance.py` (lines 115)
- `src/shared/python/motion_matching/kinetic_match.py` (lines 496-497, 531-535, 570-581)

## Problem

The tracked method (`feedback_tracked_dynamics`) checks its closure residual only for being a finite, non-negative number, so any amount of hand-on-club drift passes. Its tracking bands score joint coordinates (columns 6 onward) and pelvis translation (columns 0 to 2) and skip pelvis orientation (columns 3 to 5).

## Evidence

```python
# kinetic_match.py:577–581
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        return f"closure residual missing or not a number: {value!r}"
    if not np.isfinite(value) or value < 0:
        return f"closure residual must be finite and non-negative, got {value!r}"
    return None
```

```python
# kinetic_match.py:496–497
    joint = np.max(np.abs(error[:, 6:]), axis=1, initial=0.0)
    pelvis = np.linalg.norm(error[:, :3], axis=1)
```

The model's coordinates 3 to 5 are `HipInputX/Y/Z` (checked in `docs/development/full_body_models/full_body_spec_v1.json`). The same slicing is repeated at `kinetic_match.py:531–535`.

## Why It Is Wrong

The closure is what makes the grip force meaningful: the documentation states that "an open weld turns the grip force into a fake external moment" (`src/config/kinetic_match.json:24`). The default method projects to `1e-10` m; the tracked method accepts any drift. Pelvis orientation is the root of the kinematic tree, so an unscored pelvis rotation moves every distal segment while every scored band passes.

## Impact

A tracked kinetic match can be "plausible" with centimetres of hand-on-club separation or with the pelvis rotated away from the fit.

## Fix Specification

1. Add `max_closure_residual_m` to `KineticMatchSettings` and the JSON, with a stated basis. The acceptance engine already gates `max_closure_residual_m` at 0.005 m (`src/shared/python/motion_matching/acceptance.py:115`); read the default from that definition, do not copy the number.
2. In `feedback_tracked_kinetic_match`, add a reason when the recorded closure residual exceeds it.
3. In `_fit_window` and `_tracking_receipt`, add a third band: pelvis orientation error from columns 3 to 5, in radians, with its own setting (`pelvis_orientation_band_rad`). Wrap each angle difference to (−π, π] before taking the norm.
4. Split passive shaft coordinates out of the joint band, as the critique also asks, using `passive_indices(adapter)`.
5. Do **not** fold pelvis orientation into the joint band; its tolerance needs its own justification.

## Tests to Add

- A tracked-receipt test with a 0.05 m closure residual: assert `implausible`.
- A tracked-receipt test with a 0.5 rad error on column 4 only: assert `implausible` with a pelvis-orientation reason.
- A regression test that a small error on every band stays `plausible`.

## Acceptance Criteria

- [ ] Closure drift above the limit makes the tracked verdict implausible.
- [ ] Columns 3 to 5 are scored and reported.
- [ ] Both critique items can be marked resolved with a reference to the merged change.

## Size and Dependencies

S. Same file as UD-G-01 and UD-G-04.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
