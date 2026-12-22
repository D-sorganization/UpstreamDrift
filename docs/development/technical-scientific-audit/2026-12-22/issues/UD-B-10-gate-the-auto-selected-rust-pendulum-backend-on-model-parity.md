# UD-B-10: Gate the Auto-Selected Rust Pendulum Backend on Model Parity With the Python Kernels

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-10`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | architecture                                                                                             |
| Auditor Confidence       | Confirmed-By-Reading                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Bug                                                                                                      |
| Suggested Labels         | `bug`, `needs-triage`                                                                                    |
| Size                     | M                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | `UD-B-01`                                                                                                |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-B-01`, `UD-B-03`, `UD-B-04`                                                                          |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/pendulum_simulator/native_backend.py` (lines 160-169, 461-466, 79-89, 86-89, 94-102)
- `src/shared/python/pendulum_simulator/physics.py` (lines 263-264)
- `src/shared/python/pendulum_simulator/physics_triple.py` (lines 489-491, 489-511)
- `src/shared/python/pendulum_simulator/simulation.py` (lines 203-230)
- `tests/unit/test_native_backend.py`

## Problem

When the optional `pendulum_core` extension is importable, the pendulum simulator switches to it automatically ("auto" is the default mode). The native and Python kernels are not the same model in at least four respects, and the selection logic does not check for them, so installing the extension changes results without any indication in the output.

## Evidence

Default selection (`native_backend.py:86-89`):

```python
    mode = os.getenv(env_name, "auto").strip().lower()
    if mode == "auto":
        return "rust" if _pendulum_core is not None else "python"
    return mode if mode in {"python", "rust"} else "python"
```

1. **Coulomb friction is dropped in the native double-pendulum integration.** Python friction (`physics.py:263-264`): `tau_f1 = -params.b1 * dtheta1 - params.mu1 * np.sign(dtheta1)`. The parameter bridge passes `b1`, `b2` but no `mu1`, `mu2` (`native_backend.py:160-169`), the Rust model is viscous only (Tools `double.rs:80-81`: `SVector::<f64, 2>::new(-params.friction1 * qdot[0], -params.friction2 * qdot[1])`), and the gate that chooses the native integrator does not look at friction (`simulation.py:203-209`):

```python
    if (
        double_native_enabled()
        and coeffs is not None
        and n_coeffs_per_joint is not None
        and limits is None
        and clamp is None
    ):
```

2. **Different error control and output sampling.** Native: `rtol: 1e-6, atol: 1e-9, h_max: 0.01` (Tools `bindings/integrator.rs:44-51`), then linear interpolation of the adaptive steps onto the uniform grid with `fill_value="extrapolate"` (`simulation.py:224-230`). Python: `rtol=1e-8, atol=1e-10, max_step=dt` with solver output on the grid (`simulation.py:244-247`).

3. **Triple-pendulum forward kinematics differ.** The native wrapper returns only `shoulder`, `wrist1`, `wrist2`, `tip` with the shoulder fixed at the origin (`native_backend.py:461-466`), while the Python function documents `hub` among its keys and displaces the chain by `scapula_offset_rad` (`physics_triple.py:489-491`, `:502-511`).

4. **Golfer.** The native-support predicate checks seven damping coefficients only (`native_backend.py:94-102`) and the parameter bridge carries no upper-body fields (`:191-216`); see UD-B-01.

The test file dedicated to the bridge, `tests/unit/test_native_backend.py`, contains three tests that check the shape of the info dictionary and a boolean; none compares native with Python results.

## Why It Is Wrong

Two implementations may stand behind one function only if they agree to a stated tolerance for every input the dispatcher sends to either. Here the dispatcher sends inputs (non-zero Coulomb friction, non-zero scapula offset, upper-body parameters) that one implementation does not model, and the integration accuracy differs by two orders of magnitude in the requested relative tolerance. Linear interpolation of a fourth/fifth-order solution limits accuracy to `h^2 q''/8` between steps, and extrapolation beyond the last accepted step has no error control.

## Impact

Results depend on whether an optional wheel happens to be installed: a double-pendulum run with Coulomb friction and polynomial torque input is integrated without that friction on machines with the extension. Reproducibility across machines and CI lanes is not guaranteed, and nothing in the result records which backend produced it.

## Fix Specification

1. Add an explicit capability predicate per native entry point and call it before dispatch: double simulation requires `mu1 == mu2 == 0`; triple FK requires `scapula_offset_rad == 0`; golfer entry points require all upper-body parameters to be zero (UD-B-01 step 5). Log at INFO once when a native path is declined for capability reasons.
2. Pass the Python tolerances to the native integrator (extend `py_simulate_double` with `rtol`, `atol`, `h_max`, in a coordinated Tools change) or decline the native path until that parameter exists.
3. Replace the linear interpolation with the solver's own dense output, or request the native integrator to step exactly to the grid; remove `fill_value="extrapolate"` and instead assert that the native time span covers the requested grid.
4. Make `native_backend.triple_forward_kinematics` return the same keys as the Python function (`hub` included).
5. Record the backend used (`"python"`/`"rust"` and the extension version) in the simulation result metadata.
6. Add parity tests that run whenever `pendulum_core` imports (skip otherwise) and make one CI lane install the wheel so the tests execute.
7. Consider making the default mode `"python"` until the parity suite passes in CI; the environment variable still allows opting in.
8. Rust changes belong in Tools; do not edit `vendor/ud-tools/`.

## Tests to Add

- `tests/unit/pendulum_simulator/test_native_parity.py::test_double_terms_parity` — 100 random states and parameter sets: native and Python mass matrix, Coriolis and gravity vectors agree to 1e-12 (skipped without the extension).
- `::test_double_simulation_parity_viscous` — 2 s run with polynomial torque, `mu = 0`: states agree to 1e-6 on the output grid.
- `::test_native_declined_with_coulomb_friction` — with `mu1 = 0.2`, monkeypatch `simulate_double` to raise if called; `run_simulation` must not call it.
- `::test_triple_fk_keys_and_scapula_offset_parity` — key sets equal; with `scapula_offset_rad = 0.3` the returned positions equal the Python ones to 1e-12 or the native path is declined.
- `::test_result_records_backend` — result metadata contains the backend name.

## Acceptance Criteria

- [ ] No input that the native kernel does not model is dispatched to it.
- [ ] Native and Python simulations agree to a stated tolerance on a shared test set, executed in at least one CI lane.
- [ ] No extrapolation of native integrator output.
- [ ] Simulation results record which backend ran.

## Size and Dependencies

M (100–400 lines) in this repository plus a coordinated Tools change for integrator tolerances. Do after UD-B-01 step 5.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
