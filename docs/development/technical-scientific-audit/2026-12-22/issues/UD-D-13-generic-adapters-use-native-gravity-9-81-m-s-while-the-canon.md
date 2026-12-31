# UD-D-13: Generic Adapters Use Native Gravity 9.81 m/S² While the Canonical Constant Is 9.80665 m/S²

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-13`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | scientific-accuracy                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Owner decision first, then low-level agent                                                                   |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-03`, `UD-D-06`, `UD-D-15`                                                                              |
| Owner Decision Needed    | Yes — see Fix Specification                                                                                  |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/engines/physics_engines/drake/python/drake_physics_engine.py`
- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (lines 178)
- `src/shared/python/optimization/model_provider.py` (lines 458)

## Problem

Neither generic adapter sets gravity, so both run at the library default 9.81 m/s². The repository's canonical
constant, its canonical floating-base convention, the analytic 4-bar oracle in the Pinocchio closed-loop module and
at least one other Pinocchio model builder use 9.80665 m/s².

## Evidence

Inline run (work directory, `dp_undamped.urdf`):

```
pin adapter gravity [ 0.    0.   -9.81]  raw pin default [ 0.    0.   -9.81]
drake adapter gravity [ 0.    0.   -9.81]
mujoco default [ 0.    0.   -9.81]
```

```python
# physics_constants.py
52: GRAVITY_M_S2 = PhysicalConstant(
53:     9.80665, "m/s^2", "NIST CODATA 2018", "Standard gravity"
```

`velocity_conventions.py:24`: `CANONICAL_GRAVITY_INERTIAL: tuple[float, float, float] = (0.0, 0.0, -9.80665)`;
`model_provider.py:458`: `model.gravity.linear = np.array([0.0, 0.0, -float(GRAVITY_M_S2)])`.

`grep` finds no `model.gravity` assignment in `pinocchio_physics_engine.py` and no `mutable_gravity_field` call in
`drake_physics_engine.py`.

## Why It Is Wrong

The relative difference is 3.4e-4. The three engines agree with each other (all 9.81), but an adapter result
compared against the in-repo analytic references or against a model built through `model_provider` differs by
0.034 % in every gravity term — four orders of magnitude above the 1e-8 parity tolerances used elsewhere.

## Impact

Small and systematic: gravity torques, drift accelerations and potential energy from the generic adapters are
0.034 % larger than the same quantities computed with the canonical constant. It will read as a parity failure the
first time a generic-adapter result is checked against a canonical-gravity oracle at tight tolerance.

## Fix Specification

1. Add `get_gravity() -> np.ndarray` (3,) to the engine protocol and implement it on all adapters.
2. Pinocchio: after `buildModelFromUrdf` / `buildModelFromXML`, set
   `self.model.gravity.linear = np.array([0.0, 0.0, -float(GRAVITY_M_S2)])` (URDF carries no gravity field).
3. Drake: after plant creation, `plant.mutable_gravity_field().set_gravity_vector([0, 0, -float(GRAVITY_M_S2)])`
   before `Finalize`, unless the loaded SDF declares gravity.
4. MuJoCo: leave MJCF `<option gravity>` authoritative when present; when absent, set
   `model.opt.gravity[:] = (0, 0, -GRAVITY_M_S2)`. Expose which source was used.
5. Record `gravity_m_s2` in `sim_run` manifests.
6. This changes numerical outputs by 3.4e-4: regenerate any golden files produced through the generic adapters and
   state the cause in the PR; do not touch tolerances.

## Tests to Add

- Per adapter (`requires_*`): `get_gravity()` equals `(0, 0, -9.80665)` after loading a URDF.
- Cross-engine: `compute_gravity_forces()` on the pendulum equals the closed form with `GRAVITY_M_S2` at 1e-12.

## Acceptance Criteria

- [ ] All adapters report the same gravity vector for a URDF model, equal to the canonical constant.
- [ ] Manifests record the gravity used.

## Size and Dependencies

S, but it shifts golden outputs — schedule deliberately. Owner decision required on which value is canonical (Open
Questions).

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
