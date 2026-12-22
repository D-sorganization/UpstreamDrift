# UD-E-01: Make `OpenSimPhysicsEngine.step` Apply the Controls Set by `set_control`

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-01`                                                           |
| Severity                 | High                                                                |
| Category                 | implementation-bug                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Confirmed by independent verifier                                   |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Bug                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                               |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 1                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-03`                                                           |
| Shares Files With        | `UD-D-05`, `UD-E-02`, `UD-E-03`, `UD-G-07`                          |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Own one-joint pendulum in OpenSim 4.6 (I = 0.27 kg·m²). The instantaneous acceleration honours the control, but after 0.1 s of `step`, controls of 0, +10 and −10 N·m all give q = 0.178735, v = −0.417684; an RK4 reference for +10 N·m gives 0.36067 and 3.1569. Calling `set_control` before every step, as the API service does, changes nothing, and muscle excitation 0 or 1 gives the same result. The limitation appears only in the `set_control` docstring, while runs still record the control as applied. The engine is marked experimental, which keeps this at High rather than Critical. **Fix caveat:** a `PrescribedController` does reproduce the reference, but a non-empty controller set makes `verified_force_elements` false, so `compute_zvcf_v2` refuses to run and `test_capability_is_same_branch_for_pure_coordinate_actuators` fails. Exempt the engine's own controller.

## Locations

- `src/api/services/simulation_service.py` (lines 568-572)
- `src/engines/physics_engines/opensim/python/opensim_physics_engine.py` (lines 126-131, 264-282, 367-371)

## Problem

`set_control(u)` followed by `step(dt)` integrates exactly as if no control had been set. The generic
simulation service calls those two methods in that order every frame and records the control as applied, so
an OpenSim run driven through the API is an unactuated free fall whose log says it was actuated. The engine
advertises `forward_sim=FULL` and `control_mode="muscle_or_torque"`.

## Evidence

`opensim_physics_engine.py:367-371` (docstring of `set_control`, the only place the behaviour is mentioned):

```
        Limitation:
            ``step`` integrates
            through the Manager, which recomputes controls from the model's
            controllers, so a control set here does not persist across steps
            unless the model carries a controller that reproduces it.
```

`opensim_physics_engine.py:126-131`:

```
            forward_sim=CapabilityLevel.FULL,
            muscles=CapabilityLevel.FULL,
            extra={
                "jacobian_method": "simbody_calcStationJacobian",
                "spatial_jacobian_order": "angular_linear",
                "control_mode": "muscle_or_torque",
```

`src/api/services/simulation_service.py:568-572`:

```
                if torques is not None:
                    engine.set_control(torques)

            engine.step(dt_step)
            recorder.record_step(control_input=torques)
```

Reproduction (`../evidence/UD-E/repro_step.py.txt`; pendulum: mass 2 kg, COM 0.25 m below a pin joint, `I + m d^2 = 0.175 kg m^2`, one `CoordinateActuator` with optimal force 1):

```python
p = build(f"{W}/pend_act.osim", muscle=False, with_actuator=True)
for u in (0.0, 50.0):
    eng = OpenSimPhysicsEngine(); eng.load_from_path(p)
    eng.set_state(np.array([0.3]), np.array([0.0]))
    eng.set_control(np.array([u]))
    for _ in range(10):
        eng.step(0.01)
    print(f"u={u:5.1f}: after 0.1 s q,v =", *eng.get_state(), " t=", eng.get_time())
```

Output:

```
u=  0.0: after 0.1 s q,v = [0.25950312] [-0.79169495]  t= 0.09999999999999999
u= 50.0: after 0.1 s q,v = [0.25950312] [-0.79169495]  t= 0.09999999999999999
```

## Why It Is Wrong

With 50 N m on 0.175 kg m^2 the initial acceleration is `(50 - 1.4495) / 0.175 = 277 rad/s^2`; after 0.1 s
the speed must be about +27 rad/s, not -0.79 rad/s. `Model::setControls(state, ...)` only marks the control
cache valid for that state; the integrator's sub-steps invalidate it and re-evaluate the model's
controllers, which are absent, so the controls are zero. I checked the alternatives: the engine installs no
controller of its own (the only mentions of a `ControllerSet` in the file are in `compute_zvcf`, lines
1036-1045), and `step` does not re-apply `self._controls`.

## Impact

Every forward simulation of an OpenSim model through the shared engine interface (API simulation service,
cross-engine comparisons, any controller loop) ignores torque and muscle-excitation inputs, silently. Recorded
trajectories carry `control_input` values that had no effect. Cross-engine "equivalence" of an actuated
trajectory cannot hold, and an unactuated one passes for the wrong reason.

## Fix Specification

1. In `opensim_physics_engine.py`, add a private helper `_install_control_player(model)` that is called in
   `_load_from_path_impl` (line 147) **before** `self._model.initSystem()` (line 157):
   - create `opensim.PrescribedController()`, name it `"engine_control_player"`;
   - for every actuator `a` in `model.getActuators()` (in control order): `player.addActuator(a)` and
     `player.prescribeControlForActuator(a.getName(), opensim.Constant(0.0))`;
   - `model.addController(player)`; `model.finalizeConnections()`;
   - store `self._control_player = player`.
     Skip the helper when the model has no actuators.
2. In `set_control` / `_apply_controls`, after validating the length, also write each value into the player:
   `opensim.Constant.safeDownCast(self._control_player.get_ControlFunctions().get(i)).setValue(float(u[i]))`.
   Keep the existing `setControls` call so that instantaneous queries at the current state stay consistent.
   (Verified on 4.6: with this mechanism a 50 N m constant gives `v = 26.8 rad/s` after 0.1 s and
   `model.getControls(state)` reads back the value; `setValue(0.0)` returns the control to zero without
   re-initialising the system.)
3. In `reset` (the block at lines 255-259 that sets `self._controls = None`), set every constant back to 0.0.
4. If the model already owns controllers, the player adds to them (OpenSim sums controller outputs). Document
   this in the `set_control` docstring and replace the "Limitation" paragraph with the new behaviour.
5. Scalar controls of multi-control actuators: if any actuator has `numControls() != 1`, raise
   `NotImplementedError` from `_install_control_player` with the actuator name; do not guess.
6. Do **not** change `CapabilityLevel` values to hide the problem, and do not re-initialise the `Manager`
   with a fresh `initSystem()` per step (that would reset muscle states).

## Tests to Add

- `tests/unit/engines/opensim/test_opensim_engine_controls.py` (marker `requires_opensim`):
  - `test_step_applies_torque_control`: build the pendulum above in `tmp_path`; `set_state(q=0.3, v=0)`,
    `set_control([50.0])`, ten `step(0.01)`; assert `v > 25.0` and `v < 29.0` (closed-form initial
    acceleration 277.4 rad/s^2, gravity changes it by < 3 % over 0.1 s).
  - `test_zero_control_matches_free_fall`: same with `u = 0`; assert `v == pytest.approx(-0.79169495, abs=1e-6)`.
  - `test_control_change_between_steps`: 5 steps at `u = 50`, then `set_control([0.0])`, one `step(0.01)`;
    assert the acceleration from `realizeAcceleration` equals `-m g d sin(q) / 0.175` to 1e-8.
  - `test_reset_clears_player`: after `reset()`, ten steps reproduce the free-fall numbers.

## Acceptance Criteria

- [ ] `repro_step.py` prints different states for `u = 0` and `u = 50`, with `v` within [25, 29] rad/s for `u = 50`.
- [ ] The four tests above pass in the OpenSim CI lane and are not skipped there.
- [ ] `set_control` docstring no longer contains the "does not persist across steps" limitation.
- [ ] `tests/integration/cross_engine/test_opensim_engine_dynamics_parity.py` still passes.

## Size and Dependencies

S–M (about 120 lines with tests). Independent; UD-E-03 should land after it because both touch the control cache.

## Reproduction Scripts

- [`repro_step.py.txt`](../evidence/UD-E/repro_step.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
