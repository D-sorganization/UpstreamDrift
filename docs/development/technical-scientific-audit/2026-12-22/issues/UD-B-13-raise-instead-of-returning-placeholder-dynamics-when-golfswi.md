# UD-B-13: Raise Instead of Returning Placeholder Dynamics When `GolfSwingPendulumEngine` Is Not Initialised

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-13`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | implementation-bug                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Bug                                                                                                      |
| Suggested Labels         | `bug`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | None                                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/engines/loaders.py` (lines 467-471)
- `src/engines/physics_engines/pendulum/python/golf_swing_physics_engine.py` (lines 213-226, 370-371)
- `src/engines/physics_engines/pendulum/python/pendulum_physics_engine.py`

## Problem

When the Tools pendulum package cannot be imported, `GolfSwingPendulumEngine()` still constructs, reports `FULL` capability for mass matrix, inverse dynamics and forward simulation, and answers every dynamics query with a placeholder: identity mass matrix, zero bias and gravity, zero inverse-dynamics torque, zero accelerations, a `step` that does nothing, zero clubhead speed and zero energy. Only `compute_ztcf` and `compute_zvbl` raise. The engine registry's loader checks availability first, so the registered path is protected; direct construction is not.

## Evidence

`golf_swing_physics_engine.py:370-371` and `:383-384`:

```python
        if not self._is_initialized:
            return np.eye(2)
```

```python
        if not self._is_initialized:
            return np.zeros(2)
```

Reproduction (`../evidence/UD-B/repro_uninitialised_engine.py.txt`; in this checkout `vendor/ud-tools` is empty, so the import the engine relies on fails):

```python
eng = g.GolfSwingPendulumEngine()
eng.set_state(np.array([1.0, 0.5]), np.array([3.0, -2.0]))
print(eng.compute_mass_matrix(), eng.compute_inverse_dynamics(np.array([10.0, 5.0])))
t0 = eng.get_time(); eng.step(0.01)
```

Output:

```text
_TOOLS_PACKAGE_ROOT: <checkouts>/UpstreamDrift/vendor/ud-tools/src/pendulum_simulator/src exists: False
is_available(): False  _is_initialized: False
capabilities: mass_matrix=CapabilityLevel.FULL inverse_dynamics=CapabilityLevel.FULL forward_sim=CapabilityLevel.FULL
compute_mass_matrix():
 [[1. 0.]
 [0. 1.]]
compute_bias_forces(): [0. 0.]  compute_gravity_forces(): [0. 0.]
compute_inverse_dynamics([10, 5]): [0. 0.]
compute_drift_acceleration(): [0. 0.]  compute_control_acceleration([10,5]): [0. 0.]
step(0.01): time 0.0 -> 0.0, state (array([1. , 0.5]), array([ 3., -2.]))
clubhead_speed(): 0.0  total_energy(): 0.0  forward_kinematics(): {'shoulder': (0.0, 0.0), 'wrist': (0.0, 0.0), 'tip': (0.0, 0.0)}
```

Refutation attempt: `src/engines/loaders.py:467-471` raises `GolfModelingError` when `is_available()` is false, so engines obtained through the loader never reach this state; the finding concerns direct construction (tests, scripts, notebooks, conformance harnesses).

## Why It Is Wrong

The engine protocol states the contract for exactly this situation (`src/shared/python/engine_core/_dynamics_interface.py:62-73`): "Preconditions: Engine must be in INITIALIZED state ... Raises: StateError: If engine is not initialized". An identity mass matrix and zero forces are valid-looking numbers; a consumer cannot tell them from a real answer, and an inverse-dynamics torque of zero for a 10 rad/s^2 demand is simply false.

## Impact

A missing submodule turns into plausible zeros and ones rather than an error wherever the class is constructed directly. A cross-engine comparison or a conformance test that iterates over engine classes would record a "result" for this engine.

## Fix Specification

1. Add a private `_require_initialized(self, op: str)` that raises `StateError` (from `core.contracts.exceptions`, as the file already does for `compute_ztcf`) and call it at the top of `step`, `compute_mass_matrix`, `compute_bias_forces`, `compute_gravity_forces`, `compute_inverse_dynamics`, `compute_drift_acceleration`, `compute_control_acceleration`, `compute_jacobian`, `forward_kinematics`, `clubhead_speed` and `total_energy`; delete the placeholder returns.
2. Separately, `compute_inverse_dynamics` and `compute_control_acceleration` return zeros when the argument has fewer than two elements (`:420-421`, `:454-455`); raise `ValueError` instead.
3. Make `get_capabilities()` report `CapabilityLevel.NONE` for every capability when the engine is not initialised.
4. Check `pendulum_physics_engine.py` for the same pattern (`set_state` silently ignoring short inputs was noted by reading) and apply the same rule.
5. Do not replace the placeholders with a bundled fallback model.

## Tests to Add

- `tests/unit/engines/pendulum/test_golf_swing_engine_uninitialised.py::test_dynamics_queries_raise_when_tools_missing` — patch `_check_tools_pendulum` to return `False`; each method in step 1 raises `StateError`.
- `::test_capabilities_none_when_uninitialised` — every capability level is `NONE`.
- `::test_short_argument_rejected` — on an initialised engine (skip if Tools is unavailable) `compute_inverse_dynamics(np.array([1.0]))` raises `ValueError`.

## Acceptance Criteria

- [ ] No dynamics query returns a value from an uninitialised engine.
- [ ] Capabilities reflect availability.
- [ ] Wrong-length arguments raise.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`repro_uninitialised_engine.py.txt`](../evidence/UD-B/repro_uninitialised_engine.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
