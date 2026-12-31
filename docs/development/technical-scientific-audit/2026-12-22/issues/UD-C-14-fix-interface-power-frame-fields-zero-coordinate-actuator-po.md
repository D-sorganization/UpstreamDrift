# UD-C-14: Fix Interface-Power Frame Fields (Zero Coordinate/Actuator Power, `nq ≠ nv` Crash, Multi-Joint Double Count)

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-14`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | `UD-C-01`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | None                                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/interface_power.py` (lines 43-55, 50-53)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/mujoco_rw_joint.py` (lines 84)

## Problem

Four defects in the Robertson–Winter interface-power provider:

1. `_prepare` calls `mj_forward` then `mj_inverse` before re-writing `qacc`, so `qfrc_inverse` is ≈ 0 (same
   mechanism as UD-C-01) and `joint_coordinate_power_w` is always ≈ 0.
2. `_body_actuator_power` reads `scratch.qfrc_actuator`, but `scratch.ctrl` is never set, so
   `actuator_power_w` is always 0.
3. `_finite_difference_me_rate` does `qpos + dt*qvel + …`, which raises for any model with a free or
   ball joint (`nq ≠ nv`).
4. The joint loop adds `cfrc_int[child]` power once per _joint_; a body with two joints is counted twice.

## Evidence

`interface_power.py:50-53`: `mujoco.mj_forward(model, scratch)` / `mujoco.mj_inverse(model, scratch)` /
(re-write of `qacc`) / `mujoco.mj_rnePostConstraint(model, scratch)`; `:104`:
`qpos1 = qpos + dt * qvel + 0.5 * (dt**2) * qacc`; `:124`: `power += float(scratch.qfrc_actuator[dof] * qvel[dof])`;
`mujoco_rw_joint.py:84`: `coord_power = float(scratch.qfrc_inverse[dofadr] * qvel[dofadr])`.
`../evidence/UD-C/r03_batch.py.txt`: J — true `τ·q̇` = `[6. 6.]`, `joint_coordinate_power_w` = `[-3.3e-15, 1.8e-15]`,
`actuator_power_w` = `[0.0, 0.0]` (child + parent interface power `[6.0, 6.0]` is correct);
K — free-joint model: `ValueError operands could not be broadcast together with shapes (9,) (8,)`;
L — body with two hinges: `upper iface=-2.64531 me_rate=-1.32178 residual=1.32353`.

## Why It Is Wrong

Items 1–2: see UD-C-01 for `qacc`; `qfrc_actuator` is a function of `ctrl`/`act`. Item 3: configuration
integration on SO(3)/SE(3) needs `mj_integratePos`. Item 4: `cfrc_int[b]` is the total wrench across the
parent interface of body `b` regardless of how many joints connect them. Refutation attempt: the
single-joint, hinge-only case gives the correct interface power, confirming the defects are confined to
the listed fields/topologies.

## Impact

The per-segment energy-balance residual this provider exists to report is wrong for multi-joint bodies
(shoulders, hips, universal joints — most of the golf models), and the provider cannot run on any
floating-base model. Two reported fields are constant zero.

## Fix Specification

1. `_prepare`: set `qpos`, `qvel`, `ctrl` (new parameter) → `mj_forward` → set `qacc` → `mj_inverse` →
   `mj_rnePostConstraint`. Pass `ctrl` through `frame_at`.
2. `_finite_difference_me_rate`: `qpos1 = qpos.copy(); mujoco.mj_integratePos(model, qpos1, qvel + 0.5*dt*qacc, dt)`.
3. Iterate over **bodies** (each body's parent interface once), not joints; attribute the coordinate power
   as the sum over that body's DOFs.
4. Guard: if `model.nmocap`, welds or contacts are active, report `residual_valid=False`.

## Tests to Add

- `test_robertson_winter_interface_power.py::test_coordinate_power_equals_tau_dot_qvel`.
- `::test_actuator_power_field_nonzero_with_ctrl`.
- `::test_free_joint_model_runs_and_balances` (floating two-link body in zero gravity).
- `::test_two_joint_body_balance_residual_small` (universal joint; residual < 1e-3 of `|iface|`).

## Acceptance Criteria

- [ ] All four tests pass; residual on the two-hinge fixture drops from 1.32 W to < 1e-2 W.

## Size and Dependencies

M. After UD-C-01 (same pattern).

## Reproduction Scripts

- [`r03_batch.py.txt`](../evidence/UD-C/r03_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
