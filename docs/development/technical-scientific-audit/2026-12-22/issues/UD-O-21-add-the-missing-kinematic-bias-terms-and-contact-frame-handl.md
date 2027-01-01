# UD-O-21: Add the Missing Kinematic Bias Terms and Contact-Frame Handling to the Whole-Body Controller

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-21`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | scientific-accuracy                                                                          |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-03`, `UD-O-10`                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-04`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/control/whole_body/task.py` (lines 194, 364-369)
- `src/robotics/control/whole_body/wbc_controller.py` (lines 646-648, 709-711)

## Problem

1. Every task target is `kp·e + kd·ė` in task space and is imposed as `J q̈ = target`. The task acceleration
   is `ẍ = J q̈ + J̇ q̇`, so the term `−J̇ q̇` is missing from all Cartesian tasks (centre of mass, end effector,
   contact). The contact task says so itself.
2. With no contacts registered, the dynamics constraint is skipped entirely — including for a floating-base
   model in flight, where the six unactuated rows `(M q̈ + h)_{base} = 0` are exactly the physics that
   constrains the motion.
3. The friction pyramid is written on components 0, 1, 2 of each contact force, i.e. it assumes the contact
   normal is world +z for every contact, without any configuration or check.

## Evidence

`task.py:364-369`:

```python
    # Contact constraint: J @ ddq = -J_dot @ v ≈ 0 for stationary contact
    # We want the contact point to maintain zero velocity
    # ddx = J @ ddq + J_dot @ v = 0
    # So J @ ddq = -J_dot @ v
    # For simplicity, target zero acceleration (assumes J_dot @ v ≈ 0)
    target = np.zeros(task_dim)
```

`wbc_controller.py:646-648`:

```python
        if not self._contact_jacobians:
            # No contacts - no dynamics constraint in QP
            return None, None
```

`wbc_controller.py:709-711`: `# Normal force non-negative: f_z >= 0 => -f_z <= 0` /
`A_row[0, n_v + 3 * i + 2] = -1.0`.

Not executed: needs an engine exposing `J̇q̇`; the omission is explicit in the code.

## Why It Is Wrong

`ẍ_des = J q̈ + J̇ q̇` ⇒ `J q̈ = ẍ_des − J̇ q̇` (Khatib 1987; Featherstone, _Rigid Body Dynamics Algorithms_,
§3). `J̇ q̇` is the centripetal/Coriolis acceleration of the task point; for a foot on a leg swinging at a few
rad/s it is of order `ω² l` ≈ several m/s². The floating-base rows hold with or without contact
(`S̄ (M q̈ + h) = S̄ J_cᵀ f`, with the right side zero in flight). Coulomb's cone is defined about the contact
normal: `‖f − (nᵀf)n‖ ≤ μ nᵀf`.

## Impact

During fast motion (a golf downswing is the repository's target use) Cartesian tasks and stance constraints
are biased by the neglected velocity-product accelerations; flight-phase solutions may violate momentum
conservation; contacts on slopes or walls get the wrong friction constraint.

## Fix Specification

1. Add an optional `bias_acceleration: NDArray | None` (`J̇ q̇`, shape `task_dim`) argument to
   `create_com_task`, `create_ee_task` and `create_contact_constraint`; subtract it from the target. Add an
   optional `compute_jacobian_dot_times_v(frame)` capability to the `RoboticsCapable` usage in the controller
   and a helper `WholeBodyController.task_bias(frame)` that calls it (Pinocchio:
   `getFrameClassicalAcceleration` after `forwardKinematics(q, v, 0)`; MuJoCo: `mj_objectAcceleration` with
   zero `qacc`, or `mj_jacDot` on ≥ 3.1). When the bias is not supplied, log once per task name at WARNING.
2. `_build_dynamics_constraint`: when there are no contacts and `n_unactuated > 0`, return the equality rows
   `M[:n_unactuated, :] q̈ = −nle[:n_unactuated]`.
3. Contact frames: let `set_contact_jacobians` accept optional `contact_normals` (unit vectors, world frame,
   default `+z` with an INFO log). Build a rotation `R_i = [t1 t2 n]` per contact and write the pyramid rows on
   `R_iᵀ f_i` (i.e. replace the unit rows by rows of `R_iᵀ`). Validate unit norm.
4. Document all three in the class docstring.

## Tests to Add

`tests/robotics/test_wbc_bias_and_frames.py`:

- `test_contact_constraint_includes_bias`: stub engine with known `J`, `J̇q̇ = [0, 0, 2]` → solution satisfies
  `J q̈ = [0, 0, −2]` (1e-8).
- `test_flight_phase_base_rows_enforced`: floating stub, no contacts, task asks base to accelerate upward →
  solution has `q̈_base,z = −g` (1e-6) and `success=True`.
- `test_friction_pyramid_follows_contact_normal`: contact normal `+x`; a solution force must satisfy
  `|f_y| + |f_z| ≤ μ f_x`.
- Pinocchio-backed check (skip if unavailable): two-link arm, compare `J q̈ + J̇q̇` with the frame's classical
  acceleration to 1e-9.

## Acceptance Criteria

- [ ] The comment "assumes J_dot @ v ≈ 0" is gone or the assumption is an explicit, logged opt-out.
- [ ] Flight-phase test passes.

## Size and Dependencies

M. After UD-O-03 and UD-O-10 (same builders).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
