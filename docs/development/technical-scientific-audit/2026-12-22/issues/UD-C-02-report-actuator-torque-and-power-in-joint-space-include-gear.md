# UD-C-02: Report Actuator Torque and Power in Joint Space (Include Gear)

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-02`                                                              |
| Severity                 | High                                                                   |
| Category                 | units                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 1                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-03`                                                              |
| Shares Files With        | `UD-C-08`, `UD-C-09`, `UD-C-17`, `UD-C-23`, `UD-C-24`, `UD-Q-02`       |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Reproduced on mujoco 3.6.0 and 3.17.0 with gears 50 and 20: reported power `[0.3 -0.1]` W against a true `[15 -2]` W. On the shipped upper-body model, 0.25 s into a driven swing (3.6.0), reported powers sum to +19 W while the true total is -595 W, so the sign is wrong too. Reachable from the GUI Joint Torques and Actuator Powers plots. **Impact correction:** the REST `"power"` claim is wrong. `get_actuator_powers` is not on the MuJoCo engine, so the `hasattr` guard leaves that list empty. The API kinetics path does return `ctrl` as `joint_torques`. **Fix hazard:** `plotting_tab` feeds the recorded `joint_torques` back in as `ctrl`, and the RL environments and digital twin also read `get_joint_torques()`. Changing it from length nu to nv breaks these unless a separate `controls` field is added first.

## Locations

- `src/api/services/analysis_service.py` (lines 383-386)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py` (lines 378)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py` (lines 352)

## Problem

"Actuator power" is computed as `actuator_force × qvel`, and "joint torques" are recorded as `data.ctrl`.
Both ignore the transmission gear. `actuator_force` is the scalar force in actuator space; joint-space
torque is `gear × actuator_force` and joint velocity maps to actuator velocity by the same gear.

## Evidence

`biomechanics.py:378`: `powers[i] = self.data.actuator_force[i] * self.data.qvel[dof_index]`
`biomechanics.py:470-471`: `joint_torques=self.data.ctrl.copy(),` / `joint_forces=self.data.qfrc_constraint.copy(),`
`physics_engine.py:352` (`get_joint_torques`): `return self.data.ctrl.copy()`
`../evidence/UD-C/r02_batch.py.txt` D (double pendulum, motors with `gear="50"`): `get_actuator_powers` = `[0.45 0.4]` W, true
`qfrc_actuator·qvel` = `[22.5 20.]` W; recorded `joint_torques` = `[0.3 -0.2]`, actual `qfrc_actuator` = `[15 -10]` N·m.

## Why It Is Wrong

MuJoCo: `qfrc_actuator = actuator_momentᵀ · actuator_force`, with `actuator_moment = gear` for joint
transmissions, and `actuator_velocity = gear · qvel`; mechanical power is
`actuator_force · actuator_velocity` (MuJoCo computation docs, "Actuation model"). Refutation attempt:
checked whether the shipped models use `gear=1` (then the error would vanish) — they use 15–150 (UD-C-03).

## Impact

For every shipped geared golf model the reported torques and powers are low by the gear factor (15× to 150×),
per actuator, so relative joint contributions are also distorted. The REST analysis service returns
this as `"power"` (`analysis_service.py:383-386`); the GUI plots it (`advanced_gui_methods.py:356`).
`joint_forces` is additionally mislabelled: it is the generalized constraint force.

## Fix Specification

1. `get_actuator_powers`: return `data.actuator_force * data.actuator_velocity` (length `nu`), after
   ensuring `mj_forward`/`mj_step` has populated `actuator_velocity`. Delete the per-actuator DOF lookup.
2. `extract_full_state`: set `joint_torques=self.data.qfrc_actuator.copy()` (length `nv`); keep the raw
   command in a separate, correctly named field `controls=self.data.ctrl.copy()`; rename `joint_forces`
   to `constraint_generalized_forces` (keep a deprecated alias for one release).
3. `MuJoCoPhysicsEngine.get_joint_torques`: return `data.qfrc_actuator` (nv). If any caller needs `ctrl`,
   add `get_controls()`.
4. Update units in docstrings: `[W]`, `[N·m or N in generalized coordinates]`.

## Tests to Add

- `tests/unit/engines/mujoco/test_biomechanics.py::test_actuator_power_includes_gear` — gear 50 fixture,
  assert power equals `qfrc_actuator[dof]*qvel[dof]` to 1e-12.
- `::test_joint_torques_equal_qfrc_actuator` — same fixture, non-unit gear.
- `tests/unit/engines/mujoco/test_physics_equivalence_15259.py` (or new file)
  `::test_get_joint_torques_gear_invariance` — two models differing only by `gear=g`, `ctrl=u/g` must report equal torque.

## Acceptance Criteria

- [ ] Gear-invariance test passes: same physical torque ⇒ same reported torque/power for gear 1 and 50.
- [ ] `/analysis` `"power"` for a gear-50 fixture equals `τ·q̇`.

## Size and Dependencies

S. Coordinate with UD-C-03 (same models); check Pinocchio/other engines' recorder fields keep the same meaning.

## Reproduction Scripts

- [`r02_batch.py.txt`](../evidence/UD-C/r02_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
