# UD-O-10: Honour `TaskType` — Equality Tasks Must Be Constraints, and Contacts Need a No-Slip Row

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-10`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-03`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-O-03`                                                                                    |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/control/whole_body/task.py` (lines 445-450)
- `src/robotics/control/whole_body/wbc_controller.py` (lines 513-540)

## Problem

`Task.task_type` (`EQUALITY`, `INEQUALITY`, `SOFT`) is never read by the controller (no occurrence of
`task_type` in `wbc_controller.py`). Every task is added to the least-squares cost. A contact created with
`create_contact_constraint` ("Task configured as equality constraint for contact") is therefore a soft
objective that other tasks at the same priority can override; `create_joint_limit_task` produces an
`INEQUALITY` task whose bounds are `±inf` and whose target is used as a soft pull. The QP itself contains no
contact-consistency constraint `J_c q̈ + J̇_c q̇ = 0`, so contact forces and accelerations are only coupled
through the floating-base rows.

## Evidence

Reproduction `../evidence/UD-O/wbc_repro.py.txt` part (b): fixed-base 2-DoF, contact "equality" `J_c q̈ = 0` with
`J_c = [1 0]` and a soft task asking `q̈ = [10, 0]` (weight 100), both at priority 0:

```
(b) hierarchical=False: contact task_type=EQUALITY; J_c qdd = 9.9010 (equality demands 0.0); success=True
(b) hierarchical=True: contact task_type=EQUALITY; J_c qdd = 9.9010 (equality demands 0.0); success=True
```

`src/robotics/control/whole_body/task.py:445-450`:

```python
        task_type=TaskType.INEQUALITY,
        priority=priority,
        jacobian=jacobian,
        target=target,
        lower_bound=-np.inf * np.ones(n_active),
        upper_bound=np.inf * np.ones(n_active),
```

Refutation attempt: in hierarchical mode a contact task that is _alone_ at the top priority is enforced
lexicographically (its achieved value is frozen for lower levels), so the default
`create_contact_constraint(priority=0)` with all other tasks at priority ≥ 1 behaves as a hard constraint when
feasible. The defect bites in weighted mode (`use_hierarchical=False`) and whenever another task shares the
contact's priority.

## Why It Is Wrong

A rigid, non-sliding contact imposes `J_c q̈ = −J̇_c q̇` exactly; it is a constraint of the dynamics, not a
preference (Righetti et al., IJRR 2013). Declaring a type that the solver ignores makes the API promise
something the numerics do not deliver.

## Impact

Weighted-mode WBC, or hierarchical WBC with a priority-0 task next to the contact, returns accelerations that
move the stance foot (9.9 m/s² in the example) together with contact forces computed as if it were fixed.

## Fix Specification

1. In `_solve_weighted` and `_build_level_qp`, partition the level's tasks by `task.task_type`:
   - `EQUALITY` → append `task.jacobian` (padded with zero columns for the contact-force variables) and
     `task.target` to the equality rows via `_append_equality_rows`;
   - `INEQUALITY` → append to the inequality rows with `task.lower_bound`/`task.upper_bound` (treat missing
     bound as ±inf); if both bounds are infinite raise `ValueError` at `Task.__post_init__`;
   - `SOFT` → existing cost path.
2. In hierarchical mode, equality tasks at level _p_ are hard at level _p_ and at all lower levels.
3. Change `create_joint_limit_task` to return a real inequality on `q̈`:
   `q̈_min ≤ q̈ ≤ q̈_max` with `q̈_max = 2(q_max − q − v·dt)/dt²`, `q̈_min = 2(q_min − q − v·dt)/dt²`
   (constant-acceleration look-ahead over `dt`, add `dt` as a required keyword argument), target zeros.
   Keep the old soft-repulsion behaviour available as `create_joint_limit_avoidance_task` (type `SOFT`) so
   existing callers can migrate; emit `DeprecationWarning` from the old signature for one release.
4. Add an optional `contact_bias` argument (`J̇_c q̇`, shape task_dim) to `create_contact_constraint`; target
   becomes `−contact_bias` (see UD-O-21). Default `None` keeps zeros but logs once at WARNING that the bias is
   neglected.
5. If the equality set is infeasible, return `success=False` with the solver's status — do not silently relax.

## Tests to Add

`tests/robotics/test_wbc_task_types.py`:

- `test_equality_task_is_exact_in_weighted_mode` and `..._in_hierarchical_mode_same_priority`:
  fixture from the reproduction; assert `|J_c q̈| < 1e-8`.
- `test_inequality_task_bounds_acceleration`: bound `q̈_0 ≤ 2`, soft task asks 10 → result 2 ± 1e-6.
- `test_joint_limit_task_prevents_crossing`: q = q_max − 0.001, v = +1, dt = 0.01 → `q̈_0 ≤ q̈_max` closed form.
- `test_inequality_task_with_infinite_bounds_rejected`.

## Acceptance Criteria

- [ ] `grep -n "task_type" src/robotics/control/whole_body/wbc_controller.py` shows it being dispatched on.
- [ ] `wbc_repro.py` (b) prints `J_c qdd = 0.0000` in both modes.
- [ ] Deprecation path documented in the docstrings; a change fragment is added.

## Size and Dependencies

M. After UD-O-03 (same functions).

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
