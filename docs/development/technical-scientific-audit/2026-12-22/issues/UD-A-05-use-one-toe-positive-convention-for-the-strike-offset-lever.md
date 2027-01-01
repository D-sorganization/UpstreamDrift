# UD-A-05: Use One Toe-Positive Convention for the Strike Offset Lever Arm

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-05`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | implementation-bug                                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | `UD-A-02`                                                                                         |
| Shares Files With        | `UD-A-08`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/impact_model/README.md`
- `src/shared/python/physics/impact_model/contact_kinematics.py` (lines 26-45, 34-35)
- `src/shared/python/physics/impact_model/rigid_gear.py` (lines 27-41, 7-9)
- `tests/unit/physics/test_ball_putting_impact_15010.py`
- `tests/unit/physics/test_impact_central_contact_review.py`
- `tests/unit/physics/test_impact_tangential_impulse.py`
- `tests/unit/physics/test_validate_energy_balance_15043.py`

## Problem

The same `PreImpactState.impact_offset = [horizontal, vertical]` is interpreted with opposite horizontal signs
inside one solve. The gear-effect code (`compute_gear_effect_spin`, `rigid_gear_spin`, and the extraction side in
`impact_parameters`) treats positive as **toe** (−Y for the documented right-handed frame, +X target, +Y left,
+Z up). The lever-arm helper used by the legacy impulse model, `impact_offset_vector_3d`, maps positive to
`up × n` = +Y, the **heel** side. A "toe" strike therefore twists the clubhead as a heel strike would, while the
ball is given toe-strike (draw) gear spin — the head and ball rotate the same way, which contradicts the gear
mechanism — and the ω × r contribution of a rotating head is applied on the wrong side of the face.

## Evidence

`contact_kinematics.py:34-35` and `:45`:

```python
    up = np.array([0.0, 0.0, 1.0])
    horizontal_axis = np.cross(up, n_unit)
    ...
    return float(offset[0]) * horizontal_axis + v_offset * vertical_axis
```

`utils.py:61-62`, `:76`:

```python
        impact_offset: Offset from clubface center [m] (2,), toe-positive and
            high-positive for the right-handed convention.
    ...
    h_offset = impact_offset[0]  # + = toe side
```

`rigid_gear.py:7-9` and `:84`:

```python
speed and launch direction is not applied. Frame: x down-range, y left, z up;
the offset is (toe, high) from the face centre, toe-positive, as for the legacy
heuristic, which places the heel on the +y side (a right-handed golfer).
...
    return ball_spin(centre - toe * heel + high * up) - ball_spin(centre)
```

Reproduction (`../evidence/UD-A/t05_impact.py.txt`, sections B and C; square face n = +X, 50 m/s, 200 g, I = 4.5e-4):

```
 contact_kinematics.impact_offset_vector_3d(toe=+20mm) = [0.   0.02 0.  ]
 rigid_gear lever for same offset (-toe*heel + high*up)   = [ 0.   -0.02  0.  ]  (heel axis = [0. 1. 0.] )
 legacy model post clubhead angular velocity = [  0.      0.    147.017] rad/s
 coupled rigid_contact post clubhead angular velocity = [   0.       0.    -144.493] rad/s ; ball spin = [ 0.    0.   85.57]
 legacy gear heuristic spin (toe +20 mm) = [  0.   0. 175.]
=== C. closing clubhead (omega_z=+35 rad/s, RH closing: toe moving toward target), toe vs heel strike 20 mm
  offset toe=+20 mm -> ball speed 71.012 m/s
  offset toe=-20 mm -> ball speed 73.028 m/s
```

## Why It Is Wrong

For a right-handed golfer in this frame the heel is at +Y and the toe at −Y (stated in `rigid_gear.py:9`). A toe
strike applies the reaction −J·n̂ at r = −d·ŷ, so the torque on the head is (−d ŷ) × (−J x̂) = −dJ ẑ: the head
opens (ω_z < 0) and, by the gear effect, the ball acquires +Z (draw) spin. The coupled solver reproduces exactly
that (−144 rad/s head, +86 rad/s ball). The legacy path gives the head +147 rad/s and the ball +175 rad/s — same
sign. With a closing head (ω_z > 0) the toe moves toward the target, so a toe strike should be the faster one;
the legacy model makes it the slower one (71.0 vs 73.0 m/s).

## Impact

`PostImpactState.clubhead_angular_velocity` has the wrong sign for every off-centre legacy solve, and ball speed
and launch direction are wrong whenever an offset is combined with clubhead angular velocity (a 2.8 % speed error
in the example). Today `sg_optimizer` passes offsets with zero head rotation and the MuJoCo provider passes head
rotation without an offset, so ball results are not yet affected on those paths; nothing prevents the two inputs meeting in one call
(`PreImpactState` accepts both).

## Fix Specification

1. Move `face_frame` from `impact_model/rigid_gear.py:27-41` into `impact_model/contact_kinematics.py` (keep a
   re-export in `rigid_gear.py`), so both paths share one definition of (normal, heel, face-up).
2. Rewrite `impact_offset_vector_3d` as `-toe * heel + high * face_up` using that frame, with
   `toe, high = offset[0], offset[1]`; keep the existing fallback for a vertical normal.
3. Update the `PreImpactState.impact_offset` docstring (`types.py:38`) to: "Strike offset from the face centre
   [m] (2,), (toe, high); toe-positive and high-positive for the documented right-handed frame (heel on +Y)."
   It currently says "from CG", while `rigid_gear` adds the CG depth separately — state that the legacy path
   treats the face centre as lying on the normal through the CG.
4. Search for callers that built offsets against the old sign:
   `grep -rn "impact_offset" src/ tests/` — the four test modules that import `impact_offset_vector_3d`
   (`tests/unit/physics/test_validate_energy_balance_15043.py`, `test_impact_central_contact_review.py`,
   `test_impact_tangential_impulse.py`, `test_ball_putting_impact_15010.py`) compute their expectations through the
   helper and should remain valid; any test asserting a literal clubhead ω sign must be re-derived, not loosened.
5. Do not change `compute_gear_effect_spin` or `rigid_gear_spin` signs — they are the correct ones.
6. Note the convention once in `impact_model/README.md` and in the impact chapter of `manuals/upstreamdrift`.

## Tests to Add

`tests/unit/physics/test_impact_offset_sign_convention.py`:

- `test_toe_strike_opens_head`: n = +X, v = (50, 0, 0), offset (0.02, 0), ω = 0 → post clubhead ω_z < 0.
- `test_head_twist_opposes_gear_spin`: same case through `solve_with_gear_effect` → sign(clubhead ω_z) =
  −sign(ball ω_z).
- `test_legacy_lever_matches_rigid_gear_lever`: for random (toe, high) and lofts 0–60°,
  `impact_offset_vector_3d` equals `-toe*heel + high*up` from `face_frame` to 1e-15.
- `test_closing_head_toe_strike_is_faster`: ω_z = +35 rad/s → ball speed(toe +20 mm) > ball speed(toe −20 mm).
- `test_twist_sign_matches_coupled_solver`: sign of clubhead Δω_z equals that of `solve_rigid_contact` with
  lever `0.035·n − toe·heel` and inertia diag (3.0e-4, 2.5e-4, 4.5e-4).

## Acceptance Criteria

- [ ] One `face_frame` definition is used by both the legacy and the rigid-gear paths.
- [ ] `t05_impact.py` section B shows the legacy clubhead ω_z negative for a toe strike.
- [ ] Section C shows the toe strike faster than the heel strike for a closing head.

## Size and Dependencies

S. Independent; coordinate with UD-A-02 only for golden-file regeneration.

## Reproduction Scripts

- [`t05_impact.py.txt`](../evidence/UD-A/t05_impact.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
