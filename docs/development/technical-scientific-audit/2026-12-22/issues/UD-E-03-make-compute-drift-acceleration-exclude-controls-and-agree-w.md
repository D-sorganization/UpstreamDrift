# UD-E-03: Make `compute_drift_acceleration` Exclude Controls and Agree With `compute_ztcf`

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-03`                                                           |
| Severity                 | Medium                                                              |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Confirmed by independent verifier                                   |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | S                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | `UD-E-01`, `UD-E-02`                                                |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-01`, `UD-E-02`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Own pendulum in OpenSim 4.6 with a control of 7 N·m held: `compute_drift_acceleration` returns 16.447 rad/s², the full acceleration, while `compute_ztcf` returns the correct −9.479. Drift plus control then gives 42.37 against a true 16.45. At zero control the result is right, which is the only case the existing parity test covers. **Severity lowered to Medium:** the engine is marked experimental, and drift recorded live after a `step` is correct because the control has been dropped by then. The affected paths are the dashboard's post-hoc analysis, which sets state and control and then asks for drift, and direct callers. The fix, delegating to the zero-control path that `compute_ztcf` already uses, is sound.

## Locations

- `src/engines/physics_engines/opensim/python/opensim_physics_engine.py` (lines 110-111, 775-790, 775-792)

## Problem

The drift acceleration is documented as the acceleration "with all muscle activations and control forces set
to zero". It is computed from an inverse-dynamics bias that includes every model force at the current
controls and activations, so it equals the **full** acceleration. Adding the control acceleration to it, as
the drift/control decomposition does, counts the control twice. The engine's own `compute_ztcf` returns a
different (correct) value for the same state.

## Evidence

`opensim_physics_engine.py:775-790`:

```
    def compute_drift_acceleration(self) -> np.ndarray:
        """Compute passive (drift) acceleration with zero control inputs.

        Section F Implementation: Computes acceleration with all muscle activations
        and control forces set to zero.
        ...
        M = self.compute_mass_matrix()
        bias = self.compute_bias_forces()

        # Drift acceleration = -M^-1 * bias
        # (bias includes Coriolis + gravity with zero muscle forces)
        a_drift = -np.linalg.solve(M, bias)
```

`opensim_physics_engine.py:110-111` (capability note): "Drift is `PARTIAL`: it removes controls but keeps the model's forces at the state's muscle activations."

Reproduction (`../evidence/UD-E/repro_drift.py.txt`, torque-actuated pendulum, `q = 0.3`, `v = 0.5`):

```python
eng.set_control(np.array([0.0])); d0 = eng.compute_drift_acceleration()[0]
eng.set_control(np.array([5.0])); d5 = eng.compute_drift_acceleration()[0]
print(eng.compute_ztcf(q, v)[0], d5 + eng.compute_control_acceleration(np.array([5.0]))[0])
```

Output:

```
M = 0.175
drift (u=0)            = -8.283009220993547
drift (u=5)            = 20.288419350435028   (differs from u=0 by 28.571428571428577 ; tau/M = 28.571428571428573 )
ztcf  (u=5)            = -8.283009220993545
drift + control(5)     = 48.859847921863604
true udot at u=5       = 20.288419350435028
```

With the muscle model of UD-E-02 at activation 0.8, `compute_drift_acceleration` returned -2.553082, identical to the full `realizeAcceleration` value.

## Why It Is Wrong

SPEC section 4 (quoted in `AGENTS.md`: "ZTCF is the drift component and ZVCF is the control component at a
fixed state") defines drift as the zero-control acceleration; drift plus control must reproduce the full
acceleration. Here `drift(u=5) = full`, so `drift + control = full + M^-1 tau` (48.86 instead of 20.29).
The method contradicts its docstring (muscles and controls are not zeroed) and the capability note (controls
are not removed). It also ignores constraints, which `_zero_control_udot` (through `realizeAcceleration`)
handles.

## Impact

Drift/control attribution for any OpenSim model with non-zero controls is wrong by exactly the control
acceleration; for muscle models the "drift" silently includes active muscle force. Consumers that compare
`compute_drift_acceleration` across engines will see OpenSim disagree whenever a control is set.

## Fix Specification

1. Replace the body of `compute_drift_acceleration` with a call to the existing zero-control path:
   `q, v = self.get_state(); return self._zero_control_udot(q, v)`. This removes controls, respects
   constraints, and restores the caller's controls in `finally` (already implemented and verified).
2. Decide and document the muscle convention in one place (docstring of `compute_drift_acceleration` and the
   capability docstring at lines 110-111): drift zeroes **controls** (excitations and actuator controls);
   muscle activation and fibre-length **states** are part of the fixed state and are kept. Delete the
   sentence "Computes acceleration with all muscle activations and control forces set to zero" and the
   comment "(bias includes Coriolis + gravity with zero muscle forces)".
3. Add an optional keyword `zero_muscle_activation: bool = False`; when true, evaluate inside the
   `_forces_disabled()` context from UD-E-02 restricted to muscles, so callers who want the rigid-body drift
   can ask for it explicitly. Do not make it the default (it would change the meaning of the fixed state).
4. `compute_control_acceleration(tau)` stays `M^-1 tau`; add to its docstring that `tau` is a generalised
   force, and that for constrained models the identity `drift + control = full` holds only for the
   unconstrained mass matrix.
5. Update `tests/integration/cross_engine/` expectations only if they encoded the old behaviour; do not widen tolerances.

## Tests to Add

- `tests/unit/engines/opensim/test_opensim_drift.py` (`requires_opensim`):
  - `test_drift_independent_of_control`: drift at `u = 0` and `u = 5` equal to 1e-10, both -8.283009 (closed form).
  - `test_drift_plus_control_is_full`: `drift + M^-1 * [5]` equals `realizeAcceleration` udot at `u = 5` (20.288419) to 1e-8.
  - `test_drift_equals_ztcf`: equality to 1e-12 on the muscle pendulum at activation 0.8.
  - `test_drift_restores_controls`: after the call `model.getControls(state)` still reads 5.0.

## Acceptance Criteria

- [ ] `repro_drift.py` prints the same drift for `u = 0` and `u = 5`, and `drift + control(5)` equal to `true udot at u=5`.
- [ ] Docstring and capability note describe the same convention.
- [ ] The four tests pass in the OpenSim lane.

## Size and Dependencies

S (under 100 lines). After UD-E-01 (shared control cache); the optional keyword depends on `_forces_disabled` from UD-E-02.

## Reproduction Scripts

- [`repro_drift.py.txt`](../evidence/UD-E/repro_drift.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
