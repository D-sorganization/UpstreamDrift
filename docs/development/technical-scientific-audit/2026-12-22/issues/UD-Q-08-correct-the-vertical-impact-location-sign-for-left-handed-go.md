# UD-Q-08: Correct the Vertical Impact-Location Sign for Left-Handed Golfers

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-08`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New.                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/club_fitting/bundle_input.py` (lines 69)
- `src/shared/python/impact_parameters/adapters/club_face.py` (lines 43-74)
- `src/shared/python/impact_parameters/extract.py` (lines 170-173, 319)
- `src/shared/python/loop_nullspace/impact_series_adapter.py`
- `tests/unit/impact_parameters/test_extract.py` (lines 252-254)

## Problem

Face location uses `high = toe × n` with no handedness term. For a right-handed club (toe pointing away from the
golfer) this is up. For a left-handed club the toe points the other way and `toe × n` is down. Chapter 12 says
"Left-handedness mirrors lateral signs only", and `ImpactConditions` documents `strike_offset_y_m` as
"crown-positive".

## Evidence

`extract.py:170-173`:

```python
    toe = toe / np.linalg.norm(toe)
    high = np.cross(toe, n)
    rel = point - series.face_center_m[idx]
    return float(rel @ toe) * 1e3, float(rel @ high) * 1e3
```

Geometry: with `x_t` to target, `z_t` up and `y_t = z_t × x_t`, a right-handed golfer stands on `+y_t`, so the toe
points to `−y_t` and `(−y_t) × x_t = +z_t`. A left-handed golfer stands on `−y_t`, the toe points to `+y_t`, and
`y_t × x_t = −z_t`.

Reproduction (`../evidence/UD-Q/repro_lh_high.py.txt`, square zero-loft face, strike 10 mm toe-side and 4 mm above centre):

```text
right: toe_mm = +10.0, high_mm = +4.0   (true: +10.0 toe, +4.0 high)
left : toe_mm = +10.0, high_mm = -4.0   (true: +10.0 toe, +4.0 high)
```

The existing test cannot see this. It builds the contact point from the same expression it checks
(`test_extract.py:252-254`: `high = np.cross(toe, n)`; `contact = … + 0.004 * high`), and its scene sets
`toe_axis = cross(z_t, n)` (`:62`), which for a right-handed golfer points to the heel side and makes "high" point
down.

Refutation attempt: a left-handed series might be expected to supply a heel-pointing `toe_axis`. Then `toe_mm` would
be heel-positive for left-handers. One of the two outputs is wrong for left-handed data under either reading.

## Why It Is Wrong

The chapter and the `ImpactConditions` contract both promise that handedness changes lateral signs only. The cross
product is a pseudovector operation, so mirroring the toe axis flips it.

## Impact

For left-handed golfers, `high_mm` and `ImpactConditions.strike_offset_y_m` have the wrong sign. Modules that read
either field inherit it: `impact_parameters/panel_model.py`, `sg_optimizer/shot_model/skill_family.py`,
`impact_optimization/impact_target.py`, `target_deviation_ledger.py`, `trust_region_acceptance.py` and
`src/tools/native_viewer_export/impact_card.py`. How each one uses the sign was not traced.

## Fix Specification

1. Change `_face_location` to take the target frame: `high = frame.lateral_sign * np.cross(toe, n)`. Pass `frame`
   from the call at `extract.py:319`. Keep `face_location_mm` as the public alias with the new signature.
2. In chapter 12 step 10 write `û = s (t̂ × n̂)` and state that `a` points from heel to toe for both hands.
3. In `ClubheadSeries` document `toe_axis` as heel-to-toe in the world frame.
4. Check every producer of `toe_axis` (`impact_parameters/adapters/club_face.py:43-74` `ClubFaceSpec` /
   `NATIVE_CLUB_FACE` and `:146`, `club_fitting/bundle_input.py:69`, `loop_nullspace/impact_series_adapter.py`)
   and confirm the axis is heel-to-toe for a mirrored left-handed model. Record the result in the PR.
5. Rebuild the test scene so `toe_axis` is `-frame.lateral_sign * frame.y_t` projected onto the face.

## Tests to Add

- For both hands: a contact displaced `+4 mm` along world `z_t` on a zero-loft face gives `high_mm == +4.0`.
- For both hands: a contact displaced toward the physical toe gives `toe_mm > 0`.
- `ImpactConditions.from_parameters` keeps `strike_offset_y_m > 0` for a crown-side strike, left-handed.

## Acceptance Criteria

- [ ] `../evidence/UD-Q/repro_lh_high.py.txt` (updated call signature) prints `high_mm = +4.0` for both hands.
- [ ] The face-location test no longer builds its expected value from `np.cross(toe, n)`.
- [ ] Chapter 12 and the code state the same expression.

## Size and Dependencies

S. Changes a public helper signature in a UpstreamDrift-owned module; no Tools coordination needed.

---

## Reproduction Scripts

- [`repro_lh_high.py.txt`](../evidence/UD-Q/repro_lh_high.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
