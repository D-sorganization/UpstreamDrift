# UD-E-07: Replace the Finite-Difference "Fibre Velocity" With the Force-Balance Velocity and Stop Returning Zero on Failure

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-07`                                                           |
| Severity                 | Medium                                                              |
| Category                 | numerical-method                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Not independently re-verified                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | M                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | `UD-E-05`                                                           |
| Related                  | None                                                                |
| Shares Files With        | `UD-E-05`, `UD-E-14`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Locations

- `rust_core/upstream-muscle/src/muscle_equilibrium.rs` (lines 124-128, 84-102)
- `src/shared/python/biomechanics/mtu_joint_actuator.py` (lines 100-109)
- `src/shared/python/biomechanics/muscle_equilibrium.py` (lines 251-273, 255-261)

## Problem

`solve_fiber_velocity` does not compute the contraction velocity of a Hill muscle. It solves the **static**
equilibrium (`v_CE = 0`) at `l_MT + v_MT dt` and returns `(l_eq_next - l_CE) / dt` with `dt = 1 ms`. If the
supplied fibre length is not already the static equilibrium, the result is a relaxation toward it with a
1 ms time constant; the force-velocity relation never enters. When the inner solve fails, Python logs a
warning and returns `0.0`; the Rust binding returns `0.0` with no message. The joint actuator built on it
produces a torque that does not depend on joint velocity in either tendon mode.

## Evidence

`muscle_equilibrium.py:255-261` and `:267-273`:

```
        try:
            l_CE_next = self.solve_fiber_length(
                l_MT_next, activation, v_CE=0.0, initial_guess=l_CE
            )

            # Finite difference velocity
            v_CE = (l_CE_next - l_CE) / dt
...
        except RuntimeError:
            logger.warning(
                f"Failed to solve fiber velocity via finite difference.\\n"
                f"  Returning zero velocity as fallback.\\n"
                f"  l_MT = {l_MT:.6f} m, v_MT = {v_MT:.6f} m/s"
            )
            return 0.0
```

`muscle_equilibrium.rs:124-128`:

```
    let v_ce = if v_mt.abs() > 1e-10 {
        solver
            .solve_fiber_velocity(l_mt, v_mt, activation, l_ce, 0.001)
            .unwrap_or(0.0)
```

Reproduction (`../evidence/UD-E/repro_equilibrium.py.txt`, muscle of UD-E-05, `l_MT = 0.385`, `a = 0.7`, `v_MT = 0`):

```
solve_fiber_velocity(l_CE=l_eq+0.000, v_MT=0)   = 0.0000 m/s
solve_fiber_velocity(l_CE=l_eq+0.002, v_MT=0)   = -2.0000 m/s   (=-offset/dt with dt=1e-3: -2.0000)
solve_fiber_velocity(l_CE=l_eq-0.002, v_MT=0)   = 2.0000 m/s
rigid torque at qdot = 0, +5, -5 rad/s: [28.0, 28.0, 28.0]
compliant torque at qdot = 0, +5, -5 rad/s: [0.0, 0.0, 0.0]
```

The Rust probe gives `solve_fiber_velocity(... l_eq + 0.002 ...) = Ok(-1.9999998771430827)`.

## Why It Is Wrong

For a compliant tendon the fibre velocity follows from force balance at the **current** lengths:
`f_v = (f_T(l_T) / cos(alpha) - f_PE(l)) / (a f_L(l))` and `v_CE = v_max l_opt f_v^{-1}(...)` (Zajac 1989;
Thelen 2003, eq. 6–7; Millard et al. 2013, eq. 8–9). A 2 mm offset on this muscle returns -2.0 m/s, which is
1.67 `v_max l_opt` — faster than the muscle's maximum shortening velocity, at which it can produce no force.
The value depends on the arbitrary `dt`, not on muscle properties. A velocity of exactly zero after a solver
failure is a plausible-looking number that hides the failure.

## Impact

`MTUJointActuator` with `TendonMode.COMPLIANT` integrates fibre length with this derivative: the muscle
behaves as a quasi-static spring with no force-velocity damping, and its linearised damping `D_q` is zero.
In `TendonMode.RIGID` the actuator passes `v_ce = 0` and keeps the fibre length as a free state with zero
derivative, so neither force-length change with joint angle nor force-velocity is represented. Any stability
or impedance conclusion drawn from these actuators lacks the dominant intrinsic damping of muscle.
(`mtu_joint_actuator.py` is outside this slice's path list; I read it only as the consumer of the solver.)

## Fix Specification

1. Add `inverse_force_velocity(f_v)` to `HillMuscleModel` (Python and Rust): the exact inverse of the
   existing `force_velocity` on each branch. Concentric (`0 <= f_v <= 1`): `v = (f_v - 1) / (1 + f_v / A_f)`
   with `A_f = 0.25`. Eccentric (`1 < f_v < F_ecc`): solve the existing eccentric expression for `v` (it
   evaluates to `1 + 0.4 v / (v + 0.1)` at the points I sampled; use the constants as named in the code).
   Clamp `f_v` to `[0, F_ecc - 1e-6]` and document the clamp.
2. Rewrite `solve_fiber_velocity(l_MT, activation, l_CE)` (drop `v_MT` and `dt` from the physics; keep them
   as ignored keyword arguments for one release with a `DeprecationWarning`):
   `l_T = l_MT - l_CE cos(alpha)`; `f_T = tendon_force(l_T / l_slack)`;
   `f_v = (f_T / cos(alpha) - force_length_passive(l)) / max(a * force_length_active(l), 1e-6)`;
   `v_CE = v_max * l_opt * inverse_force_velocity(f_v)`.
3. Remove the `except RuntimeError: return 0.0` branch; let the error propagate. In Rust replace
   `.unwrap_or(0.0)` with `.map_err(pyo3::exceptions::PyRuntimeError::new_err)?`.
4. In `mtu_joint_actuator.py` RIGID mode compute `l_m = (l_mt - l_slack) / cos(alpha)` and
   `v_ce = -r * qdot / cos(alpha)` from the joint state instead of the stored `l_m` and `0.0`. Coordinate
   this step with the owner of that module's slice.
5. Do not keep the finite-difference routine under the old name.

## Tests to Add

- `tests/unit/biomechanics/test_fiber_velocity_force_balance.py`:
  - `test_zero_velocity_at_static_equilibrium`: at `l_eq` from `solve_fiber_length`, `|v_CE| < 1e-6 m/s`.
  - `test_velocity_bounded_by_vmax`: for offsets of +/-2 mm, `|v_CE| <= v_max * l_opt` (1.2 m/s).
  - `test_force_velocity_round_trip`: `force_velocity(inverse_force_velocity(f)) == f` for `f` in `{0.1, 0.5, 1.0, 1.2, 1.35}` to 1e-12.
  - `test_solver_failure_raises`: inputs with no solution raise `RuntimeError`, never return 0.0.
  - `test_rigid_tendon_torque_depends_on_velocity`: `MTUJointActuator` torque at `qdot = +5` differs from `qdot = -5`.

## Acceptance Criteria

- [ ] `repro_equilibrium.py` no longer prints +/-2.0 m/s for a 2 mm offset.
- [ ] No `return 0.0` / `unwrap_or(0.0)` remains on a solver-failure path in either language.
- [ ] Rust and Python agree on `solve_fiber_velocity` to 1e-9 on the regenerated fixture.

## Size and Dependencies

M. After UD-E-05 (shared normalisation helper).

## Reproduction Scripts

- [`repro_equilibrium.py.txt`](../evidence/UD-E/repro_equilibrium.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
