# UD-E-02: Remove the Double Counting of Muscle Forces in `compute_iaa_decomposition`

| Field                    | Value                                                               |
| ------------------------ | ------------------------------------------------------------------- |
| Audit ID                 | `UD-E-02`                                                           |
| Severity                 | Medium                                                              |
| Category                 | scientific-accuracy                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                |
| Independent Verification | Confirmed by independent verifier                                   |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models |
| Suggested Issue Template | Physics                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                           |
| Size                     | M                                                                   |
| Suggested Assignee       | Low-level agent                                                     |
| Wave                     | 2                                                                   |
| Depends On               | None                                                                |
| Related                  | `UD-E-04`                                                           |
| Shares Files With        | `UD-E-01`, `UD-E-03`                                                |
| Owner Decision Needed    | No                                                                  |
| Prior Coverage           | none                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                      |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Own muscle-driven pendulum in OpenSim 4.6 at activation 0.7. Millard muscle: true acceleration 31.75 rad/s² (matches gravity plus moment arm × force), but the induced-acceleration components sum to 75.72 and "gravity" reads 58.67 instead of −9.48. Thelen muscle: true 61.26, sum 137.57. Muscle force is counted once inside "gravity" and again as a muscle term, as claimed. **Severity lowered to Medium:** the method has no production caller, only two tests that use mocks, and the OpenSim engine is explicitly marked experimental. It must be fixed before anything is wired to it, and the tests should use a real model with a closed-form answer.

## Locations

- `src/engines/physics_engines/opensim/python/opensim_physics_engine.py` (lines 507-510, 907-970, 926-933)
- `tests/unit/engines/test_engine_adapter_correctness_15009.py` (lines 71-98, 83-85)

## Problem

The induced-acceleration decomposition adds the muscle terms to a "bias" that already contains them. Its
`total` is not the model's acceleration, its `gravity` term is not the gravity-induced acceleration, and its
`velocity` term contains the velocity dependence of muscle force. The only test replaces the mass matrix,
bias, gravity and analyzer with mocks, so it checks arithmetic on invented numbers and cannot detect this.

## Evidence

`opensim_physics_engine.py:926-933`:

```
        gravity = self.compute_gravity_forces()
        bias = self.compute_bias_forces()
        velocity_forces = bias - gravity

        gravity_accel = -np.linalg.solve(M_solve, gravity)
        velocity_accel = -np.linalg.solve(
            M_solve, velocity_forces
        )  # Since bias = C*v + G
```

`opensim_physics_engine.py:507-510` (the bias comes from this method):

```
    def compute_inverse_dynamics(self, qacc: np.ndarray) -> np.ndarray:
        ...
        Uses ``InverseDynamicsSolver``, which includes the model's own forces.
```

`tests/unit/engines/test_engine_adapter_correctness_15009.py:83-85`:

```
    engine.compute_mass_matrix = MagicMock(return_value=m)
    engine.compute_gravity_forces = MagicMock(return_value=gravity)
    engine.compute_bias_forces = MagicMock(return_value=bias)
```

Reproduction (`../evidence/UD-E/repro_iaa.py.txt`; the same pendulum with one `Millard2012EquilibriumMuscle`, F_max 500 N,
pennation 0.35 rad at optimal length, rigid tendon, activation a state; `q = 0.3`, `v = 0.5`, activation 0.8):

```python
eng.set_state(np.array([0.3]), np.array([0.5])); mus.setActivation(state, 0.8)
model.realizeAcceleration(state); udot_true = state.getUDot().get(0)
iaa = eng.compute_iaa_decomposition()
```

Output (relevant lines):

```
tendon force (actuation)   = 17.476024907734576
moment arm                 = 0.05737787837375322
true muscle gen. force r*F = 1.0027372316126764
IAA total                  = 5.440372190835736
true udot (realizeAcceleration) = -2.553082183206824
IAA 'gravity' accel        = -1.6380360699977803
gravity-only udot (no-muscle model, v=0) = -8.283009220993545
```

## Why It Is Wrong

`InverseDynamicsSolver.solve(s, udot)` returns `M udot + C - G_applied - tau_model`, where `tau_model` is the
generalised force of every force element in the model at the state (muscles at their current activation,
actuators at their current controls). Therefore `bias = C + G - tau_muscle` and
`-M^-1 bias = udot_true` already. Adding `M^-1 (active_tau + passive_tau)` counts the muscles twice:
`-2.553 + (1.458 - 0.059) / 0.175 = +5.44`, the printed total. The gravity-only acceleration of this
pendulum is `-m g d sin(q) / (I + m d^2) = -8.283`; the method reports -1.638 because its "gravity" still
contains the muscle force at zero velocity. `verify_fix_ideas.py` confirms the bookkeeping: with the muscle
disabled the bias is 1.449527 N m (= `m g d sin q`), with it enabled 0.446789 N m, and the difference
1.002737 N m equals `r * F_tendon`.

## Impact

Any muscle-driven induced-acceleration result from the OpenSim engine is wrong in sign and magnitude for
every term (here the total has the wrong sign and is off by 8 rad/s^2 on a 2.5 rad/s^2 signal). The method
returns a dictionary labelled `gravity`, `velocity`, `active_muscle`, `passive_muscle`, `total` with no
warning. A second error compounds it: the muscle terms use fibre force instead of tendon force (UD-E-04).

## Fix Specification

1. Add a private context manager `_forces_disabled(self)` in `opensim_physics_engine.py` that, for every
   `i` in `model.getForceSet()`, records `force.appliesForce(state)`, calls `force.setAppliesForce(state, False)`,
   yields, and restores the recorded flags in `finally` (then `realizeVelocity`). Gravity is not in the
   force set and stays on. (`appliesForce` and `setAppliesForce` both exist on `opensim.Force` in 4.6.)
2. Add `compute_rigid_bias(self)` = `compute_inverse_dynamics(zeros)` evaluated inside `_forces_disabled()`
   (this is `C(q,u) + G(q)` with no model forces) and `compute_rigid_gravity(self)` = the same at zero speed
   (restore speeds in `finally`, as `compute_gravity_forces` does today).
3. Rewrite `compute_iaa_decomposition`:
   - `gravity_accel = -M^-1 * rigid_gravity`
   - `velocity_accel = -M^-1 * (rigid_bias - rigid_gravity)`
   - muscle terms from tendon force along the path (see UD-E-04): `active_tau[j] += r_ij * getActiveFiberForceAlongTendon`, `passive_tau[j] += r_ij * getPassiveFiberForceAlongTendon`
   - `tau_all_forces = rigid_bias - compute_bias_forces()` (exact generalised force of all model forces)
   - `other_tau = tau_all_forces - active_tau - passive_tau`; report `M^-1 other_tau` under the existing key `"external"` (non-muscle actuators, springs, contact, tendon/fibre damping)
   - `total = gravity_accel + velocity_accel + active + passive + external`
4. Add a postcondition inside the method: compute `udot_true` with `realizeAcceleration` on a copy of the
   state and raise `StateError` if `max|total - udot_true| > 1e-8 * max(1, max|udot_true|)`. Skip the check
   (and say so in the result under `"closure_checked": False`) only when the model has constraints.
5. Keep the conditioning guard but log at warning level when the regularised matrix is used and include
   `"regularised": True` in the result; today it changes the answer silently.
6. Update the docstrings of `compute_bias_forces` and `compute_gravity_forces` to state exactly what they
   contain ("less all model forces at the current activations and controls").
7. Do not delete the mocked test; rename it to make clear it only checks summation, and add the real-engine
   tests below.

## Tests to Add

- `tests/unit/engines/opensim/test_opensim_iaa_closure.py` (`requires_opensim`), model built in `tmp_path` exactly as `scripts/build_model.py`:
  - `test_iaa_total_equals_forward_dynamics`: state above; `total == udot_true` to 1e-8 (reference: `realizeAcceleration`).
  - `test_iaa_gravity_is_rigid_body_gravity`: `gravity == -m g d sin(q) / (I + m d^2)` = -8.283009 at `q = 0.3` to 1e-6 (closed form).
  - `test_iaa_terms_with_zero_activation_and_no_passive`: activation at minimum, short fibre; `active + passive` < 2 % of `|gravity|`.
  - `test_iaa_with_coordinate_actuator`: add a `CoordinateActuator`, set control 5; `external == 5 / 0.175` to 1e-8.

## Acceptance Criteria

- [ ] `repro_iaa.py` prints `IAA total` equal to `true udot` to 1e-8 and `IAA 'gravity' accel` equal to -8.283009.
- [ ] The closure postcondition is active for unconstrained models.
- [ ] No test of `compute_iaa_decomposition` mocks `compute_bias_forces` or `compute_gravity_forces` without a companion real-engine test.

## Size and Dependencies

M (about 250 lines with tests). Do UD-E-04 in the same PR or immediately before (the muscle term must use tendon force for closure to hold).

## Reproduction Scripts

- [`repro_iaa.py.txt`](../evidence/UD-E/repro_iaa.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
