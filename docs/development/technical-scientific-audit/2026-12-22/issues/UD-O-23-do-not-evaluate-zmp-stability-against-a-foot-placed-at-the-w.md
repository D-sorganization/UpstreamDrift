# UD-O-23: Do Not Evaluate ZMP Stability Against a Foot Placed at the World Origin by Default

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-23`                                                                                    |
| Severity                 | Low                                                                                          |
| Category                 | validation-gap                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 3                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/locomotion/zmp_computer.py` (lines 253-255, 496-503, 496-512)

## Problem

When no support polygon is supplied, the stability check uses a 0.26 m × 0.15 m rectangle centred at the world
origin and only logs a warning; the returned `(is_inside, margin)` is then a statement about a foot that is
not where the robot is. Separately, a centre of mass at or below ground height is silently replaced by a
height of 0.01 m in the capture-point computation.

## Evidence

`zmp_computer.py:496-503`:

```python
        if support_polygon is None:
            # Nominal adult single-foot bounding box centered at ankle/foot frame
            # (0.26 m x 0.15 m ~= 0.152 H foot length per Winter anthropometry).
            logger.warning(
                "Using default support polygon (0.26m x 0.15m). "
                "Provide measured foot contact polygon for accurate results."
            )
```

`zmp_computer.py:253-255`: `z_rel = com_position[2] - self._ground_height` / `if z_rel <= 0:` /
`z_rel = 0.01  # Avoid negative/zero height`.

## Why It Is Wrong

The ZMP criterion compares the ZMP with the convex hull of the actual contact points in the same frame
(Vukobratović & Borovac 2004). A polygon at the origin is only meaningful if the ZMP is expressed in the foot
frame, which the function does not require. `ω = sqrt(g/z)` with `z = 0.01` gives `ω ≈ 31 s⁻¹`, a fabricated
capture point for an invalid input.

## Impact

A caller that forgets the polygon gets a boolean stability verdict instead of an error; an invalid CoM height
produces a plausible-looking capture point.

## Fix Specification

1. Make `support_polygon` required in `is_zmp_stable`-type functions (raise `ValueError` when `None`); offer
   the nominal rectangle through an explicit helper `nominal_foot_polygon(center_xy, yaw)`.
2. For `z_rel <= 0` raise `ValueError("CoM height above ground must be positive")`.
3. Update callers and tests in the same PR.

## Tests to Add

`tests/robotics/test_zmp_preconditions.py`: `test_missing_support_polygon_raises`,
`test_nonpositive_com_height_raises`, `test_nominal_polygon_helper_is_centered_and_rotated`.

## Acceptance Criteria

- [ ] No default polygon is applied implicitly.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
