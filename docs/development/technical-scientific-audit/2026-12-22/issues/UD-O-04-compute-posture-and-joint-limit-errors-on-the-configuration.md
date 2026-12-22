# UD-O-04: Compute Posture and Joint-Limit Errors on the Configuration Manifold for Floating-Base Models

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-04`                                                                                    |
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
| Depends On               | None                                                                                         |
| Related                  | `UD-O-03`, `UD-O-10`                                                                         |
| Shares Files With        | `UD-O-21`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compared `create_posture_task` with `pinocchio.difference` on a free-flyer plus two-joint model. A 0.2 rad error on the first joint lands on the second joint's row; the same error on the last joint gives an all-zero task. A 90° base yaw gives 0.707 instead of 1.571 on the yaw row and −0.293 on the first joint. Flipping the quaternion sign, which is the same pose, commands −2 on the first joint. `create_joint_limit_task` has the same shift: with the first joint near its limit it acts on the second, and with the last joint near its limit it returns no task. Fixed-base models, where `n_q = n_v`, are unaffected. Lowered to Medium: outside tests and package exports nothing in `src` calls these two functions.

## Locations

- `src/robotics/control/whole_body/task.py` (lines 249-254, 409)

## Problem

For a floating-base model the configuration has one more entry than the velocity (`n_q = n_v + 1`, unit
quaternion). `create_posture_task` handles this by truncating both configurations to the first `n_v` entries
and subtracting them component-wise. That (1) subtracts raw quaternion components as if they were angles,
(2) shifts every joint by one index (configuration entry 7 is the first joint, velocity entry 6 is the first
joint), and (3) drops the last joint entirely. `create_joint_limit_task` uses the same `[:n_v]` truncation.

## Evidence

`src/robotics/control/whole_body/task.py:249-254`:

```python
    # Handle quaternion joints (n_q > n_v case)
    q_error = (
        q_target[:n_v] - q_current[:n_v]
        if len(q_current) > n_v
        else q_target - q_current
    )
```

`task.py:409`: `q_current = np.asarray(q_current, dtype=np.float64)[:n_v]`.

Reproduction `../evidence/UD-O/wbc_repro.py.txt` part (c), `q = [xyz, quat(x,y,z,w), joint]`, `n_v = 7`, `kp = 50`:

```
(c2) joint target +0.2 rad -> task accel: [0. 0. 0. 0. 0. 0. 0.]  (expected last entry 50*0.2 = 10, others 0)
(c3) base yaw target 180 deg -> task accel: [  0.   0.   0.   0.   0.  50. -50.]  (expected rotational rows = 50*[0,0,pi]=[0,0,157.08]; joint row 0)
```

The joint target is ignored, and a pure base-yaw target produces a −50 rad/s² command on the joint.

## Why It Is Wrong

The configuration space of a free-flyer is `SE(3) × ℝⁿ`. The posture error must be the tangent-space
difference `e = q_target ⊖ q_current ∈ ℝ^{n_v}`: translation difference, rotation log map
`log(R_curᵀ R_tgt)` (in the convention of the engine's velocity vector), then joint differences taken from the
joint block of `q` (Pinocchio `pinocchio.difference`, MuJoCo `mj_differentiatePos`). Manual chapter 25 of this
repository makes exactly this point: "This prevents a Euclidean q/v shortcut."

## Impact

Every floating-base use of the posture task (the WBC's stated purpose is humanoid control) regulates the wrong
joints toward the wrong targets; the last joint is uncontrolled. Joint-limit avoidance compares base
quaternion components against joint limits of other joints.

## Fix Specification

1. Add to `task.py` a small protocol `ConfigurationDifference = Callable[[ndarray, ndarray], ndarray]`
   returning an `(n_v,)` tangent vector for `(q_target, q_current)`.
2. Give `create_posture_task` a keyword `difference: ConfigurationDifference | None = None`. Logic:
   if `len(q_current) == n_v` and `difference is None` → Euclidean difference; if `len(q_current) != n_v` and
   `difference is None` → raise `ValueError("non-Euclidean configuration: pass difference=")`; otherwise use
   `difference(q_target, q_current)` and validate shape `(n_v,)` and finiteness. Delete the `[:n_v]` branch.
3. Provide two ready-made adapters in a new `src/robotics/control/whole_body/manifold.py`:
   `pinocchio_difference(model)` → `lambda qt, qc: pinocchio.difference(model, qc, qt)` and
   `mujoco_difference(model)` → wrapper around `mujoco.mj_differentiatePos(model, out, 1.0, qc, qt)`. Import
   the libraries lazily inside the factory.
4. `create_joint_limit_task`: add keyword `joint_q_indices` and `joint_v_indices` (index arrays of equal
   length selecting the limited scalar joints in `q` and in `v`); default (both `None`) is allowed only when
   `len(q_current) == n_v`; otherwise raise `ValueError`. Build the Jacobian rows on `joint_v_indices`.
5. Document in both docstrings which conventions the adapters assume.

## Tests to Add

`tests/robotics/test_wbc_posture_manifold.py`:

- `test_floating_base_without_difference_raises`.
- `test_joint_error_lands_on_joint_row` (reproduction c2 with a hand-written difference): target accel
  `[0,0,0,0,0,0,10]`.
- `test_base_yaw_180deg`: with `pinocchio_difference` on a free-flyer + 1 revolute model built in the test
  (`pinocchio.JointModelFreeFlyer`), rotational block norm `= kp·π` within 1e-9, joint row 0. Skip cleanly if
  Pinocchio is missing.
- `test_quaternion_sign_invariance`: `q` and `−q` quaternions give the same task target.
- `test_joint_limit_task_floating_base_indices`.

## Acceptance Criteria

- [ ] `wbc_repro.py` (c2) yields 10 on the joint row; (c3) yields no joint-row command.
- [ ] No `[:n_v]` slicing of configuration vectors remains in `task.py`.

## Size and Dependencies

M. Independent of UD-O-03 and UD-O-10.

## Reproduction Scripts

- [`wbc_repro.py.txt`](../evidence/UD-O/wbc_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
