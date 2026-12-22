# UD-D-05: Drake `set_control` Is Actuator-Space and Actuator-Ordered; the Shipped Golfer URDF Has No Actuators

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-05`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | implementation-bug                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | M                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | `UD-D-04`                                                                                                    |
| Shares Files With        | `UD-D-01`, `UD-D-02`, `UD-E-01`, `UD-G-07`                                                                   |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/api/services/simulation_service.py` (lines 568-569)
- `src/engines/physics_engines/drake/python/drake_physics_engine.py` (lines 292-300)
- `src/shared/python/engine_core/_simulation_interface.py` (lines 194-212)
- `src/sim_run/worker.py`

## Problem

Drake `set_control(u)` writes `u` to the plant's actuation input port, whose size is the number of actuators and
whose ordering is actuator index. The Pinocchio adapter's `set_control` takes one torque per velocity DOF in joint
order. Three consequences:

1. A URDF without `<transmission>` has zero actuators in Drake, so any joint-torque vector raises. The shipped
   golfer URDF is such a model.
2. With actuators present, actuator order is not joint order: on the 2-joint fixture the actuation matrix is a
   permutation, so a joint-ordered torque vector is silently applied to the wrong joints.
3. Within the Drake adapter, `compute_control_acceleration(tau)` is generalized-space (`M⁻¹ τ`) while `set_control`
   and `compute_zvcf_v2` are actuator-space, so `drift + compute_control_acceleration(u)` does not describe what
   `set_control(u)` does.

## Evidence

```python
300:         self.plant.get_actuation_input_port().FixValue(self.plant_context, u)
```

`../evidence/UD-D/t02_drake_step_control.py.txt`:

```
== C. set_control on a URDF without <transmission> (no actuators)
  nv, nu = 2 0
  set_control( [1. 2.] ) -> RuntimeError System::FixInputPortTypeCheck(): expected value of type drake::systems::BasicVector<double> with size=0 for input port 'actuation' ...
  set_control( [] ) accepted
  pinocchio set_control([1,2]) accepted; tau = [1. 2.]
== D. set_control ordering: actuator order vs velocity order
  B = MakeActuationMatrix(): [[0. 1.] [1. 0.]]
  plant vdot with set_control([3,0])             [-15.49098816  44.52036005]
  drift + compute_control_acceleration([3,0])    [-6.78843786 11.94768725]
  drift + compute_zvcf_v2(q,v,[3,0])             [-15.49098816  44.52036005]
```

`grep -c "<transmission" golfer.urdf` → 0 (and 43 revolute joints). The API forwards request torques unchanged:
`simulation_service.py:568-569` `if torques is not None: engine.set_control(torques)`.

Refutation attempt: the protocol (`_simulation_interface.py:194-212`) does say `set_control` takes `(n_u,)`, and
MuJoCo also requires `len(u) == model.nu`. So actuator-space is defensible by the letter; the defect is that
`n_u`, the ordering and the map `B` are not exposed through the protocol, Pinocchio silently uses `n_u = n_v`, and
nothing validates or documents the difference.

## Why It Is Wrong

Cross-engine comparison needs the same physical input on each engine. With one adapter in joint order and another
in actuator order, an identical control vector is a different physical input (case D differs by ~9 rad/s² and
~33 rad/s² per DOF from the generalized-space prediction).

## Impact

Controlled Drake rollouts through the API fail loudly on the shipped golfer (case C) and are silently permuted on
models that do declare transmissions (case D). `compute_zvcf_v2` on an actuator-less model accepts an empty `tau`
and returns zeros, which reads as "control contributes nothing".

## Fix Specification

1. Add to the engine protocol (`_simulation_interface.py`) and all three adapters:
   `get_actuation_matrix() -> np.ndarray` of shape `(n_v, n_u)` (Pinocchio: identity; Drake:
   `plant.MakeActuationMatrix()`; MuJoCo: the dense transpose of `data.actuator_moment`) and
   `get_actuator_names() -> list[str]`.
2. Add `set_generalized_forces(tau)` taking `(n_v,)` in velocity order. Drake:
   `plant.get_applied_generalized_force_input_port().FixValue(self.plant_context, tau)` (validated in
   `../evidence/UD-D/t11_fix_validation2.py.txt`: plant `v̇` equals `drift + M⁻¹τ` to printed precision on an actuator-less model).
   Pinocchio: assign `self.tau`. MuJoCo: `data.qfrc_applied[:] = tau`.
3. In `DrakePhysicsEngine.set_control`, validate `u.shape == (plant.num_actuators(),)` and raise `ValueError` that
   names `n_u`, `n_v` and points to `set_generalized_forces`; do not let the pydrake `RuntimeError` surface.
4. In `DrakePhysicsEngine.compute_zvcf_v2`, raise the unsupported-capability error when `plant.num_actuators() == 0`
   instead of returning zeros.
5. In `simulation_service.py` (and `sim_run/worker.py` where controls are applied), accept a control vector only
   with an explicit space: `{"torques": ...}` → `set_generalized_forces`, `{"control"|"u": ...}` → `set_control`;
   reject length mismatches with a 4xx-style error that states the expected length and ordering names.
6. Document in the protocol docstring that `compute_control_acceleration(tau)` is generalized-space and that
   `tau = B u` for actuator inputs.

## Tests to Add

- `tests/engines/drake/test_drake_control_spaces.py` (`unit`, `requires_drake`):
  - actuator-less fixture: `set_control([1, 2])` raises `ValueError` (not `RuntimeError`);
    `set_generalized_forces([1.5, -0.7])` gives plant `v̇ = [-7.507284, 13.389264]` (undamped fixture, state above).
  - fixture with transmissions: `drift + M⁻¹ B u` equals plant `v̇` under `set_control(u)` at 1e-10;
    `get_actuation_matrix()` equals `MakeActuationMatrix()`.
  - `compute_zvcf_v2` with `n_u = 0` raises.
- Cross-engine (`requires_drake`, `requires_pinocchio`): same generalized force through
  `set_generalized_forces` gives the same instantaneous acceleration on both adapters at 1e-8.

## Acceptance Criteria

- [ ] Same joint-ordered generalized force produces the same acceleration on Drake and Pinocchio (1e-8).
- [ ] A wrong-length or wrong-space control is rejected with a message naming the expected length.
- [ ] `compute_zvcf_v2` never returns an all-zero vector for a non-empty torque request on an actuator-less model.

## Size and Dependencies

M. Independent; shares the scratch-context helper with UD-D-04.

## Reproduction Scripts

- [`t02_drake_step_control.py.txt`](../evidence/UD-D/t02_drake_step_control.py.txt)
- [`t11_fix_validation2.py.txt`](../evidence/UD-D/t11_fix_validation2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
