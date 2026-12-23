# UD-C-10: Repair `compute_induced_accelerations` (Non-Existent `qfrc_actuation`, Stale Gravity Kinematics)

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-10`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | `UD-C-01`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-01`, `UD-C-15`, `UD-C-16`, `UD-C-21`                             |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_core.py` (lines 129-152, 134, 152)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py` (lines 123-156)

## Problem

`_compute_control_force` reads `MjData.qfrc_actuation`, a field that does not exist (the field is
`qfrc_actuator`), so `compute_induced_accelerations` raises `AttributeError` on every call. Separately,
`_compute_gravity_force` writes `qpos` and calls `mj_rne` without first refreshing kinematics, so the
gravity vector it would return belongs to the previous configuration.

## Evidence

`_id_core.py:152`: `return self._perturb_data.qfrc_actuation.copy()`
`_id_core.py:134`: `mujoco.mj_rne(self.model, self._perturb_data, 0, g_force)`
`../evidence/UD-C/r01_inverse_dynamics.py.txt`: `compute_induced_accelerations` →
`AttributeError 'mujoco._structs.MjData' object has no attribute 'qfrc_actuation'`.
`grep -rn qfrc_actuation` over `src/engines/physics_engines/mujoco` finds only this line.

## Why It Is Wrong

MuJoCo `mjData` exposes `qfrc_actuator`, `qfrc_passive`, `qfrc_bias`, `qfrc_constraint`,
`qfrc_inverse`, `qfrc_applied`. `mj_rne` consumes `xipos/cinert/cvel/cdof_dot`, which are only updated
by `mj_kinematics`/`mj_comPos`/`mj_comVel` (or `mj_forward`). Refutation attempt: looked for a
`try/except AttributeError` wrapper or a test — there is none; the method has no test.

## Impact

A public, documented method cannot run. It is a crash rather than a silent wrong number, hence Medium.

## Fix Specification

1. `_compute_control_force`: set `qpos`, `qvel`, `ctrl` on scratch data, `mj_forward`, return `qfrc_actuator.copy()`.
2. `_compute_gravity_force`: set `qpos`, `qvel = 0`, call `mj_forward` (or `mj_kinematics` + `mj_comPos` +
   `mj_comVel`) and return `qfrc_bias.copy()` (at zero velocity `qfrc_bias = g(q)`), or reuse
   `MuJoCoPhysicsEngine.compute_gravity_forces`.
3. Include `qfrc_passive` as its own component so the components sum to `qacc` (same rule as UD-C-09).

## Tests to Add

- `test_inverse_dynamics.py::test_induced_accelerations_sum_to_forward_qacc` — damped double pendulum
  with gear ≠ 1; assert `gravity + velocity + passive + control == mj_forward qacc` (1e-8).
- `::test_gravity_force_matches_bias_at_zero_velocity` after changing `qpos` twice in a row.

## Acceptance Criteria

- [ ] Method runs and its components sum to `qacc`.
- [ ] Gravity component is independent of the previously evaluated configuration.

## Size and Dependencies

S. After UD-C-01.

## Reproduction Scripts

- [`r01_inverse_dynamics.py.txt`](../evidence/UD-C/r01_inverse_dynamics.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
