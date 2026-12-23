# UD-C-24: Small Certain Inaccuracies (Batch)

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-24`                                                              |
| Severity                 | Low                                                                    |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 3                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-02`, `UD-C-07`, `UD-C-17`, `UD-C-18`, `UD-C-23`                  |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/head_models.py` (lines 45)
- `src/engines/physics_engines/mujoco/myo_sim/body/myobody.xml` (lines 3)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_advanced_controller.py` (lines 402, 404-419, 417-419)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/control_system.py` (lines 284-291, 289)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py` (lines 221-227)

## Problem

1. `_compute_gravity_compensation` returns the full `qfrc_bias` (gravity **plus** Coriolis/centrifugal)
   under the name gravity compensation ("For now, use a simple approximation").
2. The actuator control system takes the damping velocity for actuator `i` as `velocities[i]`
   ("simplified: assume 1-to-1 for now"); for any model with a free joint or `nu ≠ nv` this is the wrong DOF.
   Likewise `_advanced_controller.py:402` returns `tau[: self.model.nu]`, i.e. the first `nu` joint-space
   torques as actuator commands, which is right only when actuators map 1:1 onto the first `nu` DOFs with unit gear.
3. Gravity is inconsistent across shipped models: `head_models.py` formats it with `:.4f` → `9.8066`; the
   `myo_sim` placeholders hard-code `9.81`; everything else uses `9.80665` (r04).
4. `set_model_data` does not set the base-class initialised flag, so a subsequent
   `get_contact_forces()` raises `StateError` (r03).
5. `get_imu_data` returns `sensordata[:6]` whatever the first sensors are, else `qvel[:6]`, with no check
   that these are an accelerometer + gyro or a free-joint twist.

## Evidence

`_advanced_controller.py:417-419`: `# In quasi-static case: g(q) ≈ qfrc_bias` / `return np.asarray(qfrc_bias.copy())`;
`control_system.py:289`: `# Map actuator index to joint DOF (simplified: assume 1-to-1 for now)`;
`head_models.py:45`: `gravity="0 0 -{_GRAVITY:.4f}"`; `myobody.xml:3`: `gravity="0 0 -9.81"`.

## Why It Is Wrong

Each is a certain, small deviation from the stated quantity (item 1 is exact only at `q̇ = 0`).

## Impact

Low individually; item 3 gives a 0.03 % cross-model gravity difference that will show up in
cross-engine parity tolerances.

## Fix Specification

1. Compute `g(q)` from a zero-velocity scratch evaluation (reuse `MuJoCoPhysicsEngine.compute_gravity_forces`).
2. Map actuator → DOF through `actuator_trnid` and `jnt_dofadr`, and convert joint torque to `ctrl` by
   dividing by the actuator gear (both in `control_system.py` and at `_advanced_controller.py:402`).
3. Use `float(GRAVITY_M_S2)` with full `repr` precision in every MJCF string and file.
4. Set the initialised flag in `set_model_data` (or delete the method — it has no callers in `src/`).
5. Resolve IMU sensors by type (`mjSENS_ACCELEROMETER`, `mjSENS_GYRO`) and raise if absent.

## Tests to Add

- `test_advanced_control.py::test_gravity_compensation_excludes_coriolis` (non-zero velocity).
- `test_control_system.py::test_damping_uses_actuator_dof_with_free_joint`.
- `test_models.py::test_all_models_use_canonical_gravity`.

## Acceptance Criteria

- [ ] Each item has a failing-then-passing test.

## Size and Dependencies

S each.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
