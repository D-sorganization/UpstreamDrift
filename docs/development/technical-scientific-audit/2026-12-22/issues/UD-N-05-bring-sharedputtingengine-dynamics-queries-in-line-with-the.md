# UD-N-05: Bring SharedPuttingEngine Dynamics Queries in Line With the Engine Contract

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-05`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | scientific-accuracy                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Physics                                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | `UD-N-01`                                                                                                        |
| Related                  | `UD-N-03`                                                                                                        |
| Shares Files With        | `UD-B-06`, `UD-D-03`, `UD-N-03`                                                                                  |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `src/engines/physics_engines/putting_green/python/shared_engine.py` (lines 187-193, 207-211, 350-366, 98-111)
- `src/shared/python/engine_core/_dynamics_interface.py` (lines 152, 40-41, 41, 88)
- `tests/unit/engines/putting_green/test_shared_engine.py` (lines 139-145, 160-170)

## Problem

Three separate inconsistencies in the same adapter, all on queries it advertises as `FULL` capability:

1. The drift/gravity queries are documented as "the steady rolling branch" but use the full `g ∇h` slope
   term; the rolling branch of the solver uses `(5/7) g ∇h`. On a slope the reported drift acceleration
   does not match the trajectory the same engine produces, even while the ball is rolling.
2. `compute_bias_forces` returns `+m·a_drift` and `compute_gravity_forces` returns `−m g ∇h`. The interface
   defines bias as `C(q,v)v + g(q)` in `tau = M q̈ + C v + g`, so `b = −M a_drift` and `g(q) = +m g ∇h`:
   both have the wrong sign.
3. `compute_inverse_dynamics(qacc)` returns `M qacc`, omitting the bias; the force needed to coast is
   reported as non-zero and the force needed to hold speed is reported as zero.

## Evidence

`shared_engine.py:187-193, 207-211, 350-353`:

```python
    def compute_bias_forces(self) -> np.ndarray:
        """Mass-scaled drift acceleration (friction + slope) at the current state."""
        return self.ball_mass * self.compute_drift_acceleration()

    def compute_gravity_forces(self) -> np.ndarray:
        """Mass-scaled slope acceleration at the current position."""
        return self.ball_mass * self._slope_accel(float(self._q[0]), float(self._q[1]))
...
    def compute_inverse_dynamics(self, qacc: np.ndarray) -> np.ndarray:
        """Force required for ``qacc`` on a point mass: ``M @ qacc``."""
...
    def _slope_accel(self, x: float, y: float) -> np.ndarray:
        """``-g * grad(height)`` at ``(x, y)`` (shared ``HeightField``)."""
        grad = self._height.gradient(x, y)
        return np.array([-_G * grad[0], -_G * grad[1]])
```

Interface (`_dynamics_interface.py:41, 88, 152`): "Compute bias forces C(q,v) + g(q)"; "tau = M(q) @ qacc + C(q,v) @ v + g(q)"; "q̈_drift = M(q)⁻¹ · (-C(q,v)v - g(q))".
Reproduction 1 (`../evidence/UD-N/t2_stimp_engine.py.txt`, 2 % slope, ball in the rolling phase):

```
in roll at t=0.346: engine drift a_x -0.3532; trajectory dv/dt -0.4093; slope term engine 0.1961 vs solver (5/7)g*s 0.1401
```

Reproduction 2 (`../evidence/UD-N/t4_engine_contract.py.txt`, 2 % slope falling toward +x, v = (1.5, 0)):

```
a_drift [m/s^2]: [-0.35322724 -0.        ]
bias returned       : [-0.01622373 -0.        ]
bias per contract   : [0.01622373 0.        ]  (= -M a_drift)
height gradient dh/dx, dh/dy: (-0.02, 0.0)
gravity returned    : [ 0.00900839 -0.        ]  (contract g(q) = dV/dq = +m g grad(h) = [-0.00900839  0.        ] )
ID(a_drift) returned: [-0.01622373 -0.        ]  (contract: 0 -- no applied force needed to coast)
ID(0) returned      : [0. 0.]  (contract: b = force needed to hold v constant = [0.01622373 0.        ] )
capabilities: {... 'inverse_dynamics': 'CapabilityLevel.FULL', 'drift_acceleration': 'CapabilityLevel.FULL', ...}
```

Refutation attempts: the module docstring acknowledges that queries ignore the slide phase, which explains
the mismatch at t = 0 (engine −0.549 vs skid −3.92 m/s²) but not the 5/7 factor nor the signs.
`test_zvcf_matches_gravity_forces_over_mass` (`test_shared_engine.py:139-145`) runs on a flat green where
both sides are zero, so it cannot see a sign or factor error; no test calls `compute_inverse_dynamics` or
`compute_bias_forces` on a slope.

## Why It Is Wrong

With `tau = M q̈ + b`, zero applied force gives `q̈ = −M⁻¹ b`; the engine's own `compute_drift_acceleration`
is that `q̈`, so `b` must equal `−M a_drift`. Generic consumers (inverse dynamics checks, drift/control
decomposition `a_full = a_drift + M⁻¹ τ`, energy audits that use `g(q)`) rely on the sign. For the rolling
ball the generalized gravity term consistent with the trajectory is `(5/7) m g ∇h` (the rolling constraint
is already eliminated), see UD-N-01 for the derivation.

## Impact

Any cross-engine tool that queries the putting engine through the `PhysicsEngine` interface gets
gravity/bias with inverted sign and an inverse dynamics that violates `ID(FD(τ)) = τ`. The drift
acceleration is 14 % off the trajectory on a 2 % slope (0.353 vs 0.409 m/s²) and the slope part is 40 %
too large. Direct trajectory users (`step`) are unaffected.

## Fix Specification

1. `_slope_accel`: multiply by `ROLLING_SLOPE_FACTOR` (constant from UD-N-01); update its docstring to "rolling-branch slope acceleration `-(5/7) g grad(h)`".
2. `compute_bias_forces`: `return -self.ball_mass * self.compute_drift_acceleration()`; docstring: "`C v + g` in `tau = M qacc + C v + g`: the force that must be applied to cancel friction and slope".
3. `compute_gravity_forces`: `return -self.ball_mass * self._slope_accel(...)` (i.e. `+(5/7) m g grad h`), docstring accordingly.
4. `compute_inverse_dynamics(qacc)`: `return self.ball_mass * np.asarray(qacc, float) + self.compute_bias_forces()`.
5. `compute_contact_forces` (`:195-205`): the tangential green reaction is `m·a_drift` minus the _full_ tangential weight, i.e. `m (a_drift + g grad h)`. Keep a separate helper for the full-gravity term (`_weight_tangential_accel = -g grad h`) and use it here; do **not** reuse the 5/7-scaled `_slope_accel`, or the reported friction loses the static part `(2/7) m g grad h` that enforces rolling. On a flat green the result is unchanged (existing tests at `test_shared_engine.py:160-170` must still pass); add a sloped-green test (below).
6. Check `compute_gravity_only_acceleration`/`compute_zvcf` shims for this engine still equal `M⁻¹(−g(q))` with the new sign (fix `test_zvcf_matches_gravity_forces_over_mass` to assert `zvcf == −gravity / m` on a **sloped** surface).
7. If the team prefers not to offer these queries, set `inverse_dynamics` and `drift_acceleration` to `PARTIAL` in `get_capabilities` and say why — but do not leave `FULL` with the current behaviour.

## Tests to Add

`tests/unit/engines/putting_green/test_shared_engine.py` (2 % planar surface, v = (1.5, 0)):

- `test_bias_is_minus_mass_times_drift` — `b == −M a_drift` (1e-12).
- `test_inverse_dynamics_of_drift_is_zero` and `test_inverse_dynamics_round_trip` — `ID(a_drift) == 0`; for random `τ`, `ID(a_drift + M⁻¹τ) == τ`.
- `test_drift_matches_trajectory_in_roll_on_slope` — finite-difference `dv/dt` of the sampled trajectory in ROLL mode equals `compute_drift_acceleration()` within 1e-3 m/s².
- `test_gravity_force_sign_on_slope` — for a green falling toward +x, `compute_gravity_forces()[0] < 0` (it is `+∂V/∂x`), and `compute_gravity_only_acceleration(q)[0] > 0`.
- `test_contact_friction_on_slope_includes_rolling_constraint_force` — ball rolling along +x on a green with gradient `s` along x: tangential contact force x-component equals `m (−mu g + (2/7) g s)` within 1e-9 N.

## Acceptance Criteria

- [ ] `../evidence/UD-N/t4_engine_contract.py.txt` prints equal "returned" and "per contract" values for bias and both inverse-dynamics lines; the gravity line has the contract's sign and magnitude `(5/7) m g |grad h|` (the script's reference value uses the unreduced `m g grad h`; the reduced rolling model carries the 5/7).
- [ ] `t2` roll-phase line shows engine drift = trajectory `dv/dt` (difference < 1e-3).
- [ ] Capability levels match what is implemented.

## Size and Dependencies

S–M (≈100 lines with tests). Depends on the constant introduced in UD-N-01; same file as UD-N-03.

## Reproduction Scripts

- [`t2_stimp_engine.py.txt`](../evidence/UD-N/t2_stimp_engine.py.txt)
- [`t4_engine_contract.py.txt`](../evidence/UD-N/t4_engine_contract.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
