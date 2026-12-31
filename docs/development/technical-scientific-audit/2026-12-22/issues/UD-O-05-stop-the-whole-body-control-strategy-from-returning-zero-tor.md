# UD-O-05: Stop the `WHOLE_BODY` Control Strategy From Returning Zero Torques

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-05`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | S                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-04`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Executed what the finding established only by reading. `ControlInterface` was built on the repository's real MuJoCo engine (two-hinge pendulum at 1.0 and 0.5 rad) and on its pendulum engine. In that posture `gravity_compensation` returned 8.64 and 2.45 N·m on MuJoCo and 21.0 and 2.12 N·m on the pendulum engine; `whole_body` returned `[0, 0]` on both, without an exception. Both engines satisfy `RoboticsCapable`, so the `TypeError` path was not hit. Lowered to Medium because the stated impact is not reached today: `whole_body` can be selected and is listed through the API, but `ControlInterface.compute_control` has no caller in `src` beyond its own documentation, so choosing the strategy changes stored state and does not drive a simulation. The minimal fix, raising an error and marking the strategy unavailable, is reasonable.

## Locations

- `src/robotics/control/whole_body/wbc_controller.py` (lines 150, 324-328, 84, 91-96)
- `src/shared/python/control_interface.py` (lines 456, 576-594, 584-591)

## Problem

`ControlStrategy.WHOLE_BODY` is offered as a selectable strategy. Its implementation builds a
`WholeBodyController` with no tasks, calls `solve()` and reads `solution.torques`. `WBCSolution` has no
attribute `torques` (the field is `joint_torques`), and `solve()` with no tasks returns
`success=False, status="No tasks defined"`. The `hasattr` guard therefore always selects the fallback
`np.zeros(self._n_v)`. The strategy silently commands zero torque. The docstring ("Falls back to computed
torque if WBC module not available") describes a fallback that is not taken in this case. (The file is outside
this slice's path list; it is reported here because it is the only production caller of the slice's WBC.)

## Evidence

`src/shared/python/control_interface.py:584-591`:

```python
            wbc = WholeBodyController(self.engine)
            # Use custom params for task configuration
            solution = wbc.solve()
            return (
                solution.torques
                if hasattr(solution, "torques")
                else np.zeros(self._n_v)
            )
```

`src/robotics/control/whole_body/wbc_controller.py:84`: `joint_torques: NDArray[np.float64] | None = None`;
`wbc_controller.py:324-328`: `if not self._tasks: return WBCSolution(success=False, status="No tasks defined")`.
Additionally `WholeBodyController.__init__` raises `TypeError` for engines that do not satisfy
`RoboticsCapable` (`wbc_controller.py:150`), which this method does not catch (only `ImportError`).

Not executed: constructing `ControlInterface` needs a full engine; the conclusion follows from the three quoted
statements. Refutation attempt: searched for a `torques` property on `WBCSolution` — only `solver_status` and
`final_cost` properties exist (`wbc_controller.py:91-96`).

## Why It Is Wrong

A control mode named whole-body control must either produce whole-body-control torques or fail loudly. Zero
torque on a gravity-loaded mechanism is a collapse command presented as a controller output.

## Impact

Any simulation run with the `whole_body` strategy is an unactuated (passive) simulation, or raises `TypeError`,
with no log message explaining that the controller did nothing.

## Fix Specification

1. In `_compute_whole_body` build the task set explicitly: a posture task toward the interface's current
   position target (`create_posture_task`, using the manifold difference from UD-O-04) and, if the interface
   holds contact Jacobians, `set_contact_jacobians` + `create_contact_constraint` for each.
2. Read `solution.joint_torques`. If `not solution.success` or `joint_torques is None`: log at WARNING with
   `solution.status` and return `self._compute_computed_torque(q, v)` (the documented fallback).
3. Catch `TypeError` from the constructor the same way (engine lacks `compute_mass_matrix` etc.), with a
   WARNING naming the missing capability. Do not return zeros on any path.
4. Remove the `hasattr(solution, "torques")` guard.
5. If the owner prefers not to ship this mode yet, the alternative minimal fix is to raise
   `NotImplementedError("whole_body strategy is not wired")` and mark the strategy unavailable in the
   strategy listing at `control_interface.py:456`.

## Tests to Add

`tests/unit/shared/test_control_interface_whole_body.py`:

- `test_whole_body_returns_nonzero_gravity_compensation`: mock engine with `M = I`, `nle = [0, 9.81]`,
  target = current state → returned torque `≈ [0, 9.81]` (tolerance 1e-3).
- `test_whole_body_falls_back_with_warning_when_wbc_unavailable` (engine without `compute_mass_matrix`): result
  equals `_compute_computed_torque`, and a WARNING is logged (`caplog`).

## Acceptance Criteria

- [ ] No `np.zeros(self._n_v)` return remains in `_compute_whole_body`.
- [ ] Both tests pass; `ruff`/`mypy` clean on the touched file.

## Size and Dependencies

S–M. Needs UD-O-04 for floating-base models; the fixed-base path can land first.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
