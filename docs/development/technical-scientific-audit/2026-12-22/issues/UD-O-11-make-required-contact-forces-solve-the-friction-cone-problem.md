# UD-O-11: Make `required_contact_forces` Solve the Friction-Cone Problem Its Docstring States

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-11`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | scientific-accuracy                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | `UD-O-09`                                                                                    |
| Shares Files With        | `UD-O-09`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/contact/friction_cone.py`
- `src/robotics/contact/grasp_analysis.py` (lines 335-392, 373-377)

## Problem

The docstring says "Solves: G @ f = w, with f in friction cones". The implementation bounds each _world-axis_
force component by `±normal_force·(1+μ)` — a box, not a cone, with no sign constraint on the normal component.
It therefore returns pulling forces as valid. In addition it hands the raw equality `G f = w` to SLSQP; for
every two-contact grasp `G` has a zero row (rank ≤ 5), SLSQP reports "Singular matrix C in LSQ subproblem",
and the function returns `None` ("infeasible") for wrenches that are feasible.

## Evidence

`src/robotics/contact/grasp_analysis.py:373-377`:

```python
    # Bounds: friction cone constraints (simplified as box for now)
    bounds = []
    for contact in contacts:
        max_force = contact.normal_force * (1 + contact.friction_coefficient)
        bounds.extend([(-max_force, max_force)] * 3)
```

Reproduction `../evidence/UD-O/grasp_repro.py.txt` (2) two opposing fingers along x, μ = 0.5, wrench = 14 N along +y
(feasible: squeeze ≥ 14 N per finger and carry 7 N of friction each); (3) three fingers pressing down on a top
face asked to lift with +30 N:

```
(2) required_contact_forces for a feasible-by-construction 2-finger problem -> None (None = reported infeasible)
(3) required_contact_forces for a +30 N lift with three contacts that can only push down -> [ 0.  0. 10. -0. -0. 10.  0. -0. 10.]
    contact 0: force [ 0.  0. 10.], component along its contact normal -10.000 N (must be >= 0 for a unilateral contact)
```

`../evidence/UD-O/grasp_dbg.py.txt` shows the cause of (2): `False Singular matrix C in LSQ subproblem`.

## Why It Is Wrong

Coulomb contact: `f_n = nᵀf ≥ 0` and `‖f − f_n n‖ ≤ μ f_n` per contact, in the contact frame. A world-axis box
contains forces outside the cone (including `f_n < 0`) and excludes admissible ones when the normal is not
axis-aligned. A rank-deficient equality system must be reduced to its independent rows (and checked for
consistency) before a solver that assumes full row rank is used.

## Impact

Grasp/force planning built on this helper accepts physically impossible contact forces and rejects feasible
two-finger grasps. Its result also depends on `contact.normal_force` (a _measured_ state) being used as a
force limit.

## Fix Specification

1. Build, per contact, an orthonormal contact frame `(t₁, t₂, n)` and the linearised cone rows from
   `src/robotics/contact/friction_cone.py` (reuse its face generator, `num_cone_faces=8`): `aⱼᵀ f_i ≥ 0`.
   Add `nᵀf_i ≥ 0` and an optional `nᵀf_i ≤ max_normal_force` (new keyword argument, default `None`); do not
   use `contact.normal_force` as a limit.
2. Reduce the equality: `U, s, Vt = svd(G)`; `r = rank`; require `‖U[:, r:]ᵀ w‖ ≤ 1e-9·(1+‖w‖)` (otherwise
   return `None`: the wrench is outside the range of `G`); use the `r` independent rows
   `U[:, :r]ᵀ G f = U[:, :r]ᵀ w` as the equality constraint.
3. Solve the QP `min ‖f‖²` with SLSQP using analytic Jacobians and a feasible-direction start
   (`f0 = lstsq solution + internal squeeze along normals`), or with `scipy.optimize.minimize(method=
"trust-constr")` and `LinearConstraint`. Return `None` only when the solver proves infeasibility or the
   final constraint violation exceeds 1e-6.
4. Remove the stray statement `len(contacts)` and correct the docstring to say the cone is linearised.

## Tests to Add

`tests/robotics/test_required_contact_forces.py`:

- `test_two_finger_shear_load_is_feasible`: reproduction (2) → result not `None`; each force inside the cone;
  `‖G f − w‖ < 1e-6`; each normal component ≥ 14 − 1e-3 N (closed form `f_t = 7 ≤ μ f_n`).
- `test_same_face_lift_is_infeasible`: reproduction (3) → `None`.
- `test_forces_always_inside_cone`: 50 random 3–4 contact grasps and wrenches; whenever a result is returned,
  `nᵀf ≥ −1e-8` and `‖f_t‖ ≤ μ f_n + 1e-6`.
- `test_wrench_outside_range_returns_none`: two contacts, torque about the line joining them.

## Acceptance Criteria

- [ ] `grasp_repro.py` (2) returns forces; (3) returns `None`.
- [ ] No box bound derived from `normal_force` remains.

## Size and Dependencies

M. Independent; UD-O-09 step 3 can reuse it.

## Reproduction Scripts

- [`grasp_dbg.py.txt`](../evidence/UD-O/grasp_dbg.py.txt)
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
