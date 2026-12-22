# UD-D-06: Pinocchio "Rk4" Integrator Is Second Order on Free-Flyer and Spherical Joints

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-06`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | numerical-method                                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-03`, `UD-D-13`, `UD-D-15`                                                                              |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (lines 265-297)

## Problem

`_step_rk4` evaluates stage configurations as `pin.integrate(q0, c·dt·v_stage)` and the final configuration as
`pin.integrate(q0, dt·weighted_velocity)`. On a vector space this is classical RK4. On a Lie group (free-flyer
SE(3), spherical SO(3)) the stage velocities live in different tangent frames and must be pulled back to the
tangent space at `q0` with the inverse differential of the exponential (Runge–Kutta–Munthe-Kaas). Without it the
scheme is second order.

## Evidence

```python
279:         v2 = v0 + 0.5 * dt * a1
280:         q2 = pin.integrate(self.model, q0, 0.5 * dt * v0)
...
292:         weighted_velocity = (v0 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
...
295:         self.q = pin.integrate(self.model, q0, dt * weighted_velocity)
296:         self.v = v0 + dt * weighted_acceleration
297:         self.a = a4.copy()
```

`../evidence/UD-D/t05_rk4_order.py.txt` (error vs a 3200-step reference over 0.4 s; step counts 25/50/100/200):

```
double pendulum (vector space)           errs=['3.32e-06', '2.23e-07', '1.44e-08', '9.15e-10'] observed order=['3.90', '3.95', '3.98']
free-flyer tumbling body (SE(3))         errs=['9.00e-03', '2.24e-03', '5.60e-04', '1.40e-04'] observed order=['2.01', '2.00', '2.00']
```

At 4 ms steps the free-flyer error is 5.6e-4 against 1.4e-8 for the revolute chain.

Refutation attempt: the shipped `golfer.urdf` has only revolute and fixed joints and the adapter loads URDFs with a
fixed base (`pin.buildModelFromUrdf(path)`, line 178), so the shipped model integrates at fourth order. The defect
affects URDFs with `floating` joints and any caller that installs a free-flyer model on the engine.

Secondary observation, same lines: after an RK4 step `self.a` holds the stage-4 acceleration (`a4`, evaluated at
the predictor state), not the acceleration at the accepted state; the semi-implicit path stores the pre-step
acceleration. Anything reading `engine.a` after `step()` gets a different quantity per integrator.

## Why It Is Wrong

Hairer, Lubich, Wanner, _Geometric Numerical Integration_, §IV.8 (Munthe-Kaas methods): order ≥ 3 on a Lie group
requires the `dexp⁻¹` correction of the stage increments. The method is named and documented as "fourth-order
Runge-Kutta" (line 266).

## Impact

Floating-base Pinocchio rollouts converge quadratically while labelled RK4; cross-engine trajectory comparisons
against an engine with a genuinely higher-order or smaller-step integrator show a discretisation offset
(combined state error 5.6e-4 after 0.4 s at 4 ms steps in the test above) that looks like engine disagreement.

## Fix Specification

Replace the body of `_step_rk4` with an RKMK4 step in the tangent space at `q0` (validated in
`../evidence/UD-D/t11_fix_validation2.py.txt`, observed order 4.00 / 4.00 / 4.00 on the same free-flyer):

1. Define `f(u, v)`: `q = pin.integrate(model, q0, u)`; `a = acceleration(q, v)` (existing closure, keeps damping);
   `du = np.linalg.solve(pin.dIntegrate(model, q0, u, pin.ArgumentPosition.ARG1), v)`; return `(du, a)`.
2. `k1u, k1v = f(0, v0)`; `k2u, k2v = f(0.5·dt·k1u, v0 + 0.5·dt·k1v)`; `k3u, k3v = f(0.5·dt·k2u, v0 + 0.5·dt·k2v)`;
   `k4u, k4v = f(dt·k3u, v0 + dt·k3v)`.
3. `self.q = pin.integrate(model, q0, dt·(k1u + 2k2u + 2k3u + k4u)/6)`; `self.v = v0 + dt·(k1v + 2k2v + 2k3v + k4v)/6`.
4. Set `self.a = acceleration(self.q, self.v)` at the accepted state, and do the same at the end of
   `_step_semi_implicit`, so `engine.a` means the same thing for both integrators. (One extra ABA call per step.)
5. For models with `model.nq == model.nv` `dIntegrate` is the identity; optionally skip the solve in that case.

## Tests to Add

- `tests/unit/engines/pinocchio/test_rk4_order.py` (`unit`, `requires_pinocchio`): build the single-body free-flyer
  model used in `../evidence/UD-D/t05_rk4_order.py.txt` (mass 1.3 kg, off-diagonal inertia, initial `v = [0.3, -0.2, 0.5, 6, -4, 9]`),
  integrate 0.4 s with 25/50/100/200 steps against a 3200-step reference, assert every observed order ≥ 3.7.
- Same file: torque-free tumbling body conserves kinetic energy to 1e-8 relative over 0.4 s at 200 steps.
- Regression: revolute double pendulum order stays ≥ 3.7.

## Acceptance Criteria

- [ ] Observed order ≥ 3.7 on the free-flyer test and on the revolute test.
- [ ] `engine.a` after `step()` equals `aba(q, v, tau + damping)` at the post-step state for both integrators.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`t05_rk4_order.py.txt`](../evidence/UD-D/t05_rk4_order.py.txt)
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
