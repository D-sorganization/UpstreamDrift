# UD-L-21: Derive Lead/Trail From Handedness in `grip_loss_loads`

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-21`                                                                                                 |
| Severity                 | Low                                                                                                       |
| Category                 | implementation-bug                                                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 3                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-07`                                                                                                 |
| Shares Files With        | `UD-L-07`, `UD-L-12`                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/grip_contact/grip_loss_loads.py` (lines 85)
- `src/shared/python/grip_contact/grip_margin_swing.py` (lines 134-139)

## Problem

`role = "lead" if side == "L" else "trail"` labels the left hand as the lead hand unconditionally. For a
left-handed golfer the lead hand is the right hand; `grip_margin_swing.py` in the same package resolves the role
from `subject_handedness(spec)`, and the repository supports mirrored left-handed specs
(`docs/agents/golfer_model_versions.md`).

## Evidence

```python
    for side in SIDES:
        role = "lead" if side == "L" else "trail"
```

## Why It Is Wrong

Pad labels `lead:i` / `trail:i` in the grip-loss report are swapped for left-handed subjects.

## Impact

Mislabelled per-hand slip/release results for left-handed golfers; numbers are unaffected.

## Fix Specification

1. Pass the spec (or handedness) into `load_series_from_contact_run` and use the same `lead_side` / `trail_side`
   helpers as `grip_margin_swing.py:134-139`; make the argument required so the default cannot silently be "right".
2. Do with UD-L-07 (same function).

## Tests to Add

`test_left_handed_roles`: a left-handed spec labels side `"R"` pads `lead:*`.

## Acceptance Criteria

- [ ] Roles follow `subject_handedness`.

## Size and Dependencies

S (<30 lines). Bundle with UD-L-07.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
