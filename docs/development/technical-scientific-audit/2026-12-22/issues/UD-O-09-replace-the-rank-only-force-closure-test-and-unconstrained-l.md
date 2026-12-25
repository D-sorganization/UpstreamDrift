# UD-O-09: Replace the Rank-Only Force-Closure Test and Unconstrained Load Sharing in Cooperative Manipulation

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-09`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | scientific-accuracy                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-11`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-11`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none (the sibling implementation in `src/robotics/contact/grasp_analysis.py` was             |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compared the check with an independent linear-programming test for force closure (16-sided friction cones). Three contacts on one face are accepted with quality 0.141 for friction coefficients 0, 0.5 and 5 alike, while the independent test rejects all three. Over 500 random grasps with three to five contacts and friction 0.3, the repository accepted all 500 and the independent test rejected 239. Load sharing asked to lift 10 N through the same top-face contacts returned normal components of −5, −2.5 and −2.5 N, which means pulling on the surface. Delegating to `src/robotics/contact/grasp_analysis.py`, as the fix proposes, is sensible: that version tests the interior of the wrench hull. Lowered to Medium: the manual describes the package as experimental and documents the check as a rank test, and nothing outside tests uses it.

## Locations

- `src/research/multi_robot/coordination.py` (lines 520-546, 536-546)
- `src/robotics/contact/friction_cone.py`

## Problem

`CooperativeManipulation.check_force_closure` declares force closure whenever the grasp matrix has rank 6. Its
`friction_coefficient` argument is unused. Rank 6 only says the contact forces span wrench space if they may
have any sign; real contacts push and are friction-limited. `compute_load_sharing` likewise returns the
minimum-norm solution of `G f = w` with no unilateral or friction constraint and returns all-zero forces if
the linear solve fails.

## Evidence

`src/research/multi_robot/coordination.py:536-546`:

```python
        G = self.compute_grasp_matrix(object_pose)

        # Simple check: rank of grasp matrix
        rank = np.linalg.matrix_rank(G, tol=1e-6)
        has_closure = rank >= 6

        # Quality metric: smallest singular value
        s = np.linalg.svd(G, compute_uv=False)
        quality = float(s[-1]) if len(s) > 0 else 0.0

        return has_closure, quality
```

Reproduction `../evidence/UD-O/grasp_repro.py.txt` — three contacts on the _same_ (top) face of a box, which cannot resist
lifting:

```
(1) research.multi_robot check_force_closure (three contacts on one face): (np.True_, 0.1412435831262479)
    robotics.contact check_force_closure on the same three contacts      : (False, 0.0)
```

## Why It Is Wrong

Force closure requires the origin of wrench space to lie strictly inside the convex hull of the primitive
contact wrenches generated by the friction cones (Ferrari & Canny, ICRA 1992; Murray, Li & Sastry 1994,
Prop. 5.2). The repository's own `robotics.contact.grasp_analysis.check_force_closure` docstring states that
rank is necessary but not sufficient. Any three non-collinear point contacts give rank 6.

## Impact

A multi-robot grasp planner using this check accepts grasps that drop the object; the returned "quality"
ranks such grasps as good. Load sharing can request pulling contact forces.

## Fix Specification

1. Require contact normals: `set_grasp_points` already stores `_grasp_normals`; make `check_force_closure`
   raise `ValueError` if normals are missing (object-frame inward normals, one per grasp point).
2. Implement `check_force_closure` by building `ContactState` objects in the world frame
   (`position = p_obj + R·r_i`, `normal = R·n_i`, `friction_coefficient = friction_coefficient`) and delegating
   to `src.robotics.contact.grasp_analysis.check_force_closure`; return its `(bool, epsilon)`.
3. `compute_load_sharing`: solve `min ‖f‖²  s.t.  G f = w,  n_iᵀf_i ≥ 0,  ‖f_i − (n_iᵀf_i)n_i‖ ≤ μ n_iᵀf_i`
   (use the linearised 8-face pyramid from `src/robotics/contact/friction_cone.py` and SciPy SLSQP, or reuse
   `required_contact_forces` once UD-O-11 is fixed). Add `friction_coefficient` parameter. On infeasibility
   or solver failure raise a domain error or return `None`; never return zero forces as a "solution".
4. Keep the DRY rule: no second copy of the hull test.

## Tests to Add

`tests/research/test_cooperative_force_closure.py`:

- `test_same_face_contacts_have_no_closure` (reproduction) → `(False, 0.0)`.
- `test_two_antipodal_hard_finger_contacts_have_no_closure`: two antipodal point contacts with friction
  cannot resist a torque about the line joining them → `False`.
- `test_three_equatorial_contacts_with_friction_have_closure`: three point contacts at 120° around the
  equator of a sphere, inward normals, μ = 0.5 → `True` with ε > 0.
- `test_load_sharing_respects_cones`: every returned contact force satisfies the cone to 1e-6.
- `test_load_sharing_infeasible_returns_none`: same-face contacts asked to lift.

## Acceptance Criteria

- [ ] `grasp_repro.py` (1) prints `False` for both implementations.
- [ ] `friction_coefficient` changes the result (μ = 0 vs μ = 1 on a friction-dependent grasp).

## Size and Dependencies

M. Step 3 depends on UD-O-11.

## Reproduction Scripts

- [`grasp_repro.py.txt`](../evidence/UD-O/grasp_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
