# UD-D-04: Shared Superposition Conformance Helper Passes the Wrong Adapter and Fails the Right One

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-04`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | `UD-D-01`                                                                                                    |
| Related                  | None                                                                                                         |
| Shares Files With        | None                                                                                                         |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/shared/python/engine_core/counterfactual_conformance.py` (lines 23-39)

## Problem

`assert_drift_control_superposition` builds its reference "full" acceleration as `M⁻¹(τ − bias)` from the engine's
own `compute_mass_matrix()` and `compute_bias_forces()`. `bias` is rigid-body only, so the reference is the
acceleration of the model with passive forces removed. An adapter whose drift correctly includes damping fails; an
adapter that wrongly drops damping passes.

## Evidence

```python
30:     full = np.linalg.solve(
31:         engine.compute_mass_matrix(),
32:         np.asarray(tau, float).reshape(-1) - engine.compute_bias_forces(),
33:     )
34:     np.testing.assert_allclose(
35:         engine.compute_drift_acceleration() + engine.compute_control_acceleration(tau),
36:         full,
```

`../evidence/UD-D/t03_superposition_helper.py.txt` on `dp_damped.urdf`:

```
pinocchio (damping in drift, matches plant) -> helper FAILS: ['Mismatched elements: 2 / 2 (100%)', 'Mismatch at indices:', ' [0]: -11.943453608547529 (ACTUAL), -7.507284233414425 (DESIRED)']
drake (damping omitted, does NOT match plant) -> helper PASSES
```

`-11.943` is the true damped plant acceleration (t01); `-7.507` is the undamped value.

## Why It Is Wrong

The contract being tested is "a_drift + a_control = a_full" where `a_full` is the engine's forward dynamics
(`_dynamics_interface.py:163`). The helper substitutes a second, different model for `a_full`.

## Impact

Today the helper is only applied to an undamped pendulum, where both definitions coincide, so nothing is currently
mis-reported. The hazard is forward-looking and concrete: applying this "conformance" helper to the real adapters
on the shipped golfer would certify UD-D-01 and flag the correct Pinocchio implementation as broken.

## Fix Specification

1. Extend the `_SuperpositionEngine` protocol in `counterfactual_conformance.py` with
   `compute_forward_acceleration(tau) -> np.ndarray` — "instantaneous acceleration of the declared plant at the
   current state under applied generalized force `tau`".
2. Implement it on the adapters: Pinocchio `pin.aba(model, data, q, v, tau + self._joint_damping_torque(v))`;
   Drake (continuous plant) fix `get_applied_generalized_force_input_port()` to `tau` on a scratch context with
   zero actuation and read the velocity part of `EvalTimeDerivatives` (validated in `../evidence/UD-D/t11_fix_validation2.py.txt`);
   MuJoCo `mj_forward` with `qfrc_applied = tau` on a scratch `MjData`.
3. In `assert_drift_control_superposition` replace lines 30–33 with `full = engine.compute_forward_acceleration(tau)`.
4. Keep a second helper `assert_rigid_body_identity` with the old formula for engines that declare no passive
   forces, and make it raise if the engine exposes non-zero passive forces (use `compute_passive_forces()` from
   UD-D-03 when available).

## Tests to Add

- `tests/unit/engine_core/test_superposition_helper_damped.py`:
  - A tiny in-test fake engine with `M = I`, bias `b`, damping `D`: a correct fake (drift = `-b - D v`) passes; a
    fake that omits `D v` from drift **fails**. This runs on every PR with no engine installed.
  - `requires_pinocchio`: helper passes on the damped fixture.
  - `requires_drake`: helper passes on the damped fixture after UD-D-01 (and fails if `_passive_acceleration` is
    reverted — assert via monkeypatch of the helper to the gravity-only forces).

## Acceptance Criteria

- [ ] Helper fails for a drift that omits damping and passes for one that includes it (engine-free unit test).
- [ ] Helper passes on Pinocchio and (post UD-D-01) Drake with the damped fixture.

## Size and Dependencies

S. Depends on UD-D-01 for the Drake case; the engine-free tests are independent.

## Reproduction Scripts

- [`t03_superposition_helper.py.txt`](../evidence/UD-D/t03_superposition_helper.py.txt)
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
