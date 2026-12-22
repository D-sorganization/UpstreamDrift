# UD-A-08: Compute the Realised COR From Normal Contact-Point Velocities

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-08`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | validation-gap                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | `UD-A-05`                                                                                         |
| Shares Files With        | `UD-A-05`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/impact_model/contact_kinematics.py`
- `src/shared/python/physics/impact_model/solver.py` (lines 411-436)

## Problem

`ImpactSolverAPI.validate_cor_behavior` estimates the coefficient of restitution from speed magnitudes,
`(|v_ball,post| − |v_club,post|) / (|v_club,pre| − |v_ball,pre|)`. Restitution is defined on the normal component
of the relative velocity at the contact point. For any lofted face the estimate is wrong and the validator reports
a model that realises the configured COR exactly as failing; for an oblique glancing impact it could equally
report a wrong model as passing.

## Evidence

`solver.py:431-436`:

```python
            # COR = (v_ball_post - v_club_post) / (v_club_pre - v_ball_pre)
            approach = v_club_pre - v_ball_pre
            if approach > 0.1:  # Avoid division by small number
                separation = v_ball_post - v_club_post
                measured_cor = separation / approach
                measured_cors.append(measured_cor)
```

(`v_*` are `math.sqrt(np.dot(v, v))` magnitudes, `:413-429`.)
Reproduction (`../evidence/UD-A/t05_impact.py.txt`, section D; rigid model, e = 0.83, 40 m/s head):

```
  loft   0.0: 'measured_cor_mean' 0.8300 valid=True   (true normal COR at contact = 0.8300, configured 0.83)
  loft  10.5: 'measured_cor_mean' 0.7947 valid=True   (true normal COR at contact = 0.8300, configured 0.83)
  loft  34.0: 'measured_cor_mean' 0.4858 valid=False   (true normal COR at contact = 0.8300, configured 0.83)
  loft  46.0: 'measured_cor_mean' 0.2363 valid=False   (true normal COR at contact = 0.8300, configured 0.83)
  loft  56.0: 'measured_cor_mean' 0.0007 valid=False   (true normal COR at contact = 0.8300, configured 0.83)
```

## Why It Is Wrong

Newton's restitution: `e = −(u_post · n̂) / (u_pre · n̂)` with
`u = v_club + ω_club × r_c − v_ball − ω_ball × r_b` at the contact point. Speed magnitudes mix in the tangential
components, which restitution does not govern.

## Impact

The existing tests call the validator with square faces and tolerances of 0.1–0.15, so they pass; any use with a
realistic iron or wedge reports `valid=False` for a correct solve, and the reported "measured COR" is meaningless.

## Fix Specification

1. Add `post_impact_contact_relative_velocity(pre_state, post_state)` next to
   `pre_impact_contact_relative_velocity` in `impact_model/contact_kinematics.py`, using the same levers
   (`impact_offset_vector_3d(pre_state)` for the club, `−R·n̂` for the ball) and the post-impact linear and
   angular velocities.
2. In `validate_cor_behavior`, for each event compute `n = unit_face_normal(pre.clubhead_orientation)`,
   `a = u_pre · n`, `s = −u_post · n`; skip events with `a <= 0.1` m/s; `measured = s / a`.
3. When `pre_state.impact_offset` is set and gear spin was added, use the model's post state before the additive
   gear-spin increment, or document that the heuristic gear spin is excluded (ball spin about an axis parallel to
   the lever does not change the normal component for the ball's own lever −R·n̂, so no correction is needed there;
   say so in a comment).
4. Keep the returned keys; add `"definition": "normal_contact_point"`.
5. Do not raise the default tolerance.

## Tests to Add

`tests/unit/impact_model/test_c_o_r_validation.py`:

- `test_cor_validator_is_loft_independent`: lofts (0, 10.5, 34, 46, 56)° → `measured_cor_mean` = 0.83 ± 1e-9 and
  `valid is True` at `tolerance=1e-6`.
- `test_cor_validator_detects_wrong_restitution`: solve with `cor=0.83`, then validate against a solver whose
  `params.cor` was set to 0.70 after recording → `valid is False`.
- `test_cor_validator_off_centre_with_head_spin`: offset (0.02, 0.01), ω_club = (5, −10, 20) → 0.83 ± 1e-9.

## Acceptance Criteria

- [ ] `t05_impact.py` section D prints 0.8300 / valid=True for every loft.
- [ ] The validator fails when the realised normal restitution differs from the configured value by more than the tolerance.

## Size and Dependencies

S. If UD-A-05 lands first, use the corrected lever helper.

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
