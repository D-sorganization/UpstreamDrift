# UD-B-06: Correct the Gravity Sign in the Indexed-Acceleration Decomposition

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-06`                                                                                                |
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
| Shares Files With        | `UD-D-03`, `UD-N-05`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/engine_core/_dynamics_interface.py` (lines 59-70)
- `src/shared/python/engine_core/counterfactual_defaults.py` (lines 120-121)
- `src/shared/python/spatial_algebra/indexed_acceleration.py` (lines 197-201)
- `tests/unit/shared_python/spatial_algebra/test_indexed_acceleration.py` (lines 67-84)

## Problem

`compute_indexed_acceleration_from_engine` splits the drift acceleration into "gravity" and "Coriolis" parts. It computes the gravity part as `M^-1 g`, but every engine in the repository returns `g(q)` on the bias side of `M qdd + C + g = tau`, so the gravity-induced acceleration is `-M^-1 g`. The gravity component is returned with the wrong sign, and the Coriolis component, defined as drift minus gravity, absorbs twice the true gravity acceleration. The closure check cannot detect this because the two errors cancel in the sum, and the only unit test drives the function with a `MagicMock` and asserts the wrong convention.

## Evidence

`indexed_acceleration.py:197-201`:

```python
    g_forces = engine.compute_gravity_forces()
    a_gravity = M_inv @ g_forces

    # Coriolis/centrifugal = drift - gravity
    a_coriolis = a_drift - a_gravity
```

The repository's own convention (`counterfactual_defaults.py:120-121`):

```python
        gravity = engine.compute_gravity_forces()
        return np.linalg.solve(mass, -gravity)
```

Unit test (`test_indexed_acceleration.py:74-81`):

```python
        # gravity acc = M_inv @ g_forces = 0.5 * 6.0 = 3.0
        # coriolis acc = drift - gravity = 5.0 - 3.0 = 2.0
        ...
        np.testing.assert_array_equal(ia.gravity, np.array([3.0]))
        np.testing.assert_array_equal(ia.coriolis, np.array([2.0]))
```

Reproduction on a real engine at rest, where the Coriolis/centrifugal part must be exactly zero (`../evidence/UD-B/repro_indexed_accel.py.txt`):

```python
eng = PendulumPhysicsEngine()
eng.set_state(np.array([0.6, -0.4]), np.zeros(2)); tau = np.zeros(2); eng.set_control(tau)
ia = compute_indexed_acceleration_from_engine(eng, tau)
```

Output:

```text
engine total accel drift+control (v=0,tau=0): [-9.773148 15.449172]
true gravity acceleration  -M^-1 g(q)      : [-9.773148 15.449172]
engine gravity-only accel (its own method) : [-9.773148 15.449172]
IndexedAcceleration.gravity                : [  9.773148 -15.449172]
IndexedAcceleration.coriolis (v = 0!)      : [-19.546295  30.898344]
sum of components                          : [-9.773148 15.449172]
assert_closure: PASSED (errors cancel in the sum)
contribution %: {'gravity': 100.0, 'coriolis': 200.0, 'applied_torque': 0.0, 'constraint': 0.0, 'external': 0.0}
```

Refutation attempt: a search of `src/` finds no production caller of `compute_indexed_acceleration_from_engine` (tests only), so no current result is known to be affected; the function is public and exported.

## Why It Is Wrong

With `M qdd + c(q, v) + g(q) = tau`, the acceleration attributable to gravity is `-M^-1 g(q)` and the Coriolis/centrifugal part is `-M^-1 c(q, v)`, which vanishes at `v = 0`. The function returns `+M^-1 g` and a non-zero Coriolis term at rest equal to `-2 M^-1 g`.

## Impact

Any use of this public helper reports gravity pushing the wrong way and a velocity-independent "Coriolis" contribution twice the size of gravity; contribution percentages (100 % / 200 %) are meaningless. The closure test gives false assurance.

## Fix Specification

1. Replace lines 194-201 with `a_gravity = -np.linalg.solve(M, g_forces)` and keep `a_coriolis = a_drift - a_gravity`; drop the explicit `np.linalg.inv`.
2. State in the docstring that `compute_gravity_forces()` follows the bias-side convention of `_dynamics_interface.py`, and that the "coriolis" field also contains any other autonomous, velocity-dependent bias the engine includes in drift (damping, friction); if that is not acceptable, add a separate `passive` field rather than hiding it.
3. Add the bias-side sign convention to the `compute_gravity_forces` docstring in `_dynamics_interface.py` ("returns g(q) such that M qdd + c + g = tau; the gravity acceleration is -M^-1 g").
4. Rewrite the mock test to the correct expected values (below) and add a test on a real engine.

## Tests to Add

- `tests/unit/shared_python/spatial_algebra/test_indexed_acceleration.py::test_compute_indexed_acceleration_from_engine` — same mock inputs (drift 5, M 2, g 6, control 2): expect `gravity == [-3.0]`, `coriolis == [8.0]`, `applied_torque == [2.0]`.
- `::test_coriolis_vanishes_at_rest_on_pendulum_engine` — `PendulumPhysicsEngine`, `q = [0.6, -0.4]`, `v = 0`, `tau = 0`: `np.allclose(ia.coriolis, 0, atol=1e-12)` and `np.allclose(ia.gravity, eng.compute_gravity_only_acceleration(q), atol=1e-12)`.
- `::test_gravity_component_independent_of_velocity` — same `q`, two different `v`: gravity component identical to 1e-12.

## Acceptance Criteria

- [ ] Gravity component equals the engine's gravity-only acceleration.
- [ ] Coriolis component is zero at zero velocity for an undamped engine.
- [ ] The mock test no longer encodes `+M^-1 g`.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`repro_indexed_accel.py.txt`](../evidence/UD-B/repro_indexed_accel.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
