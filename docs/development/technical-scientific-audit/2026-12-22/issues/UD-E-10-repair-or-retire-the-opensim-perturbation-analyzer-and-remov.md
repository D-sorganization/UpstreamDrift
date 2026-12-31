# UD-E-10: Repair or Retire the OpenSim Perturbation Analyzer and Remove Its Non-Physical Fallbacks

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-10`                                                           |
| Severity                 | Medium                                                              |
| Category                 | implementation-bug                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Bug                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                               |
| Size                     | M                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-01`                                                           |
| Shares Files With        | `UD-J-02`, `UD-J-10`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/perturbation/analyzer.py` (lines 63-131)
- `src/shared/python/perturbation/cross_engine_runner.py` (lines 247-250)
- `tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py` (lines 199-214)

## Problem

On the pinned OpenSim 4.6 the analyzer cannot simulate at all: its built-in model fails `initSystem()`, and
with a valid model it raises `AttributeError` because `opensim.RungeKuttaMersonIntegrator` does not exist in
the 4.6 Python bindings (that exception type is not in the suppressed set). Where its `try/except` blocks do
catch, they substitute fabricated physics: an "Euler" step that holds every speed constant, an end-effector
position from a hard-coded two-link 0.5 m planar chain, and zero energies. The test module defines an
`analyzer` fixture but no test uses it, so `_simulate` has never been executed by the suite.

## Evidence

`analyzer.py:375-381`:

```
    def _build_reusable_manager(self, osim: Any, model: Any) -> Any | None:
        """Build the hoisted OpenSim Manager, or ``None`` for Euler fallback."""
        with contextlib.suppress(ValueError, RuntimeError, TypeError):
            integrator = osim.RungeKuttaMersonIntegrator(model.getSystem())
            integrator.setAccuracy(1e-4)
            return osim.Manager(model, integrator)
        return None
```

`analyzer.py:489-495` (the fallback integrator; speeds are never updated from accelerations):

```
        for k in range(len(q)):
            coord = coord_set.get(k)
            try:
                coord.setValue(state, q[k] + qdot[k] * dt)
                coord.setSpeedValue(state, qdot[k])
            except (ValueError, RuntimeError, TypeError):  # noqa: BLE001
                pass
```

`analyzer.py:436-447` (fallback end effector): `link_len = 0.5` … `x_pos = link_len * np.sin(q[0]) + link_len * np.sin(angle_sum)`.

Reproduction (`../evidence/UD-E/repro_perturb.py.txt`, default constructor):

```
constructed: nq, nu = 2 2
RuntimeError: std::exception in 'SimTK::State & OpenSim::Model::initSystem()': Failed to connect Socket 'child_frame' of type PhysicalFrame (details: Connectee for Socket 'child_frame' of type PhysicalFrame in PinJoint at /jointset/j1 is unspecified. ...
```

`../evidence/UD-E/repro_perturb2.py.txt` (valid one-DOF model passed as `model_path`):

```
constructed with a valid 1-DOF model: nq, nu = 1 1
AttributeError: module 'opensim' has no attribute 'RungeKuttaMersonIntegrator'
```

`tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py` ends at line 214 with the two fixtures; `grep -n "(analyzer" <file>` matches only the fixture definition at line 212.

## Why It Is Wrong

The embedded XML (lines 63-131) uses pre-4.0 joint syntax (`<parent_frame>`, `<child_frame>` as element text,
`<location>`), which the 4.x socket-based reader does not connect. The integrator class must be selected
through `Manager.setIntegratorMethod(Manager.IntegratorMethod_RungeKuttaMerson)` on 4.6 (as
`tour_matching/native_scalar_replay.py:58` does). A step that sets `q += qdot dt` and leaves `qdot` unchanged
is not a dynamics integrator: with zero initial speed nothing moves, whatever the torques. Controls are
written to `model.updDefaultControls()` after `initSystem()`, which does not drive a `Manager` integration
(see UD-E-01). Results produced by these fallbacks would be labelled as OpenSim simulations.

## Impact

The `opensim` entry of the cross-engine perturbation runner fails on the supported OpenSim version. On a
binding where the integrator class exists but integration raises, robustness scores would be computed from
constant-velocity kinematics and a fictitious end effector with no indication. The constructor also writes
`minimal_pendulum.osim` into the current working directory.

## Fix Specification

1. Replace `_MINIMAL_OSIM_XML` with a model built through the API in a helper `_build_minimal_model(osim)`:
   two `Body` objects (1.0 kg and 0.5 kg, COM `(0, -0.25, 0)`, inertias as in the XML), two `PinJoint`s
   (`PinJoint("j1", ground, Vec3(0), Vec3(0), link1, Vec3(0, 0.5, 0), Vec3(0))`, likewise `j2` with parent
   offset `(0, -0.5, 0)`), coordinates `q1`, `q2`, gravity `(0, -9.80665, 0)`, two `CoordinateActuator`s with
   optimal force 100, then `finalizeConnections()`. Do not write any file to the working directory.
2. Drive controls with a `PrescribedController` whose functions are the polynomials: for actuator `j` create
   `opensim.PolynomialFunction(opensim.Vector(coeffs_highest_power_first))` and
   `prescribeControlForActuator(name, fn)`; add the controller **before** `initSystem()` and rebuild the
   system when the coefficient set changes. Delete `_apply_polynomial_controls`.
3. Integrate with one `Manager(model)`; `manager.setIntegratorMethod(osim.Manager.IntegratorMethod_RungeKuttaMerson)`;
   `manager.setIntegratorAccuracy(1e-6)`; `manager.initialize(state)`; then `state = manager.integrate(t + dt)`
   per output sample (no re-initialisation per step).
4. Delete `_integrate_step_euler`, `_fallback_end_effector_position`, the `contextlib.suppress` around
   `realizeAcceleration`, and the `return 0.0, 0.0` energy fallback. Let OpenSim errors propagate (wrap
   them once in a `RuntimeError` naming the step time).
5. Compute the end-effector position with `body.findStationLocationInGround(state, Vec3(0))` on the body
   named by `self._ee_body_name` (the constructor argument is currently ignored in favour of "last body").
6. If the owner prefers retirement, remove the `"opensim"` entry from `cross_engine_runner.py:247-250` and
   mark the engine unsupported there instead; do not leave the current code registered.

## Tests to Add

- Extend `tests/unit/engines/opensim/test_opensim_perturbation_analyzer.py` (`requires_opensim`):
  - `test_default_model_initialises`: constructor then `_simulate([[0.0], [0.0]])` returns finite arrays.
  - `test_zero_torque_conserves_energy`: start from `q1 = 0.5 rad` (add an `initial_q` argument), `KE + PE` constant to 1e-5 relative over 0.5 s.
  - `test_torque_changes_trajectory`: coefficients `[[5.0], [0.0]]` vs zero differ in `q1(t_end)` by more than 0.1 rad; and the acceleration at `t = 0` from rest at `q = 0` (links hanging, zero gravity torque) equals `M^-1 [5, 0]` with `M` from `model.getMatterSubsystem().calcM` to 1e-6.
  - `test_integration_error_propagates`: monkeypatch `Manager.integrate` to raise; `_simulate` raises.

## Acceptance Criteria

- [ ] `OpenSimPerturbationAnalyzer().run_batch(...)` completes on OpenSim 4.6 in the OpenSim CI lane.
- [ ] `grep -n "_integrate_step_euler\|_fallback_end_effector_position\|link_len = 0.5" analyzer.py` returns nothing.
- [ ] No file is created in the working directory by constructing the analyzer.

## Size and Dependencies

M (about 250 lines changed). Uses the same controller mechanism as UD-E-01.

## Reproduction Scripts

- [`repro_perturb.py.txt`](../evidence/UD-E/repro_perturb.py.txt)
- [`repro_perturb2.py.txt`](../evidence/UD-E/repro_perturb2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
