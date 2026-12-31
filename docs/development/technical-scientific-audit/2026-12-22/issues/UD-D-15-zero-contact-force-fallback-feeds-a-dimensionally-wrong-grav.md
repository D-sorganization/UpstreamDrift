# UD-D-15: Zero Contact-Force Fallback Feeds a Dimensionally Wrong "Gravity Approximation" of Ground Reaction

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-15`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | scientific-accuracy                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Physics                                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | `UD-D-13`                                                                                                    |
| Shares Files With        | `UD-D-03`, `UD-D-06`, `UD-D-13`                                                                              |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | The code comment cites #6894 (double counting); the unit problem is not mentioned.                           |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (lines 449-474)

## Problem

The Pinocchio adapter returns `[0, 0, 0]` for contact force when it has no contact samples ("callers check norm and
fall back to gravity"). `extract_grf_from_contacts` treats a near-zero norm as "no contact data" and sets the
vertical force to the Euclidean norm of the **generalized** gravity vector `g(q)`. For revolute coordinates `g(q)`
is in N·m and depends on posture; its norm is not the body weight. The function's `except NotImplementedError`
branch is unreachable for Pinocchio because the adapter returns zeros instead of raising.

## Evidence

```python
# ground_reaction_forces.py
551:         g = np.asarray(engine.compute_gravity_forces(), dtype=float).reshape(-1)
...
557:         if g.size > 0 and contact_body_names:
558:             total_force[2] = float(
559:                 math.sqrt(np.dot(g, g))
```

`../evidence/UD-D/t07_grf_fallback.py.txt` (formula replicated verbatim on the Pinocchio adapter, 3 kg double pendulum):

```
q=[0. 0.]: fallback Fz=   0.000 'N'   true weight m*g=29.420 N   g(q)=[0. 0.] N*m
q=[ 0.7 -0.4]: fallback Fz=  13.848 'N'   true weight m*g=29.420 N   g(q)=[13.799  1.16 ] N*m
q=[1.571 0.   ]: fallback Fz=  23.869 'N'   true weight m*g=29.420 N   g(q)=[23.544  3.924] N*m
```

Refutation attempts: the result is flagged `estimated=True`; the docstring says "New features must not use this
function"; `grep` found no caller of `extract_grf_from_contacts` under `src/`. Hence Low.

## Why It Is Wrong

Weight is `m_total · |g|`. `‖g(q)‖` mixes joint torques (N·m) and, for a floating base, forces (N), and varies from
0 to its maximum with posture.

## Impact

Any consumer of this public function with a Pinocchio (or other contact-less) engine receives a posture-dependent
number in the wrong unit as vertical GRF. No in-repo consumer was found.

## Fix Specification

1. In `extract_grf_from_contacts`, replace lines 551–560 with `total_force[2] = total_mass * gravity_magnitude`,
   where `total_mass` comes from the engine (add `compute_total_mass()` to the protocol if no equivalent exists;
   Pinocchio: `pin.computeTotalMass(model)`; Drake: `plant.CalcTotalMass(context)`; MuJoCo: `mj_getTotalmass`) and
   `gravity_magnitude` from `get_gravity()` (UD-D-13). If total mass is unavailable, return NaN force with
   `estimated=True`; do not invent a number.
2. Make the absence of contact data explicit: add `has_contact_model() -> bool` to the adapters (Pinocchio: `bool(self._contact_samples)`)
   and branch on it instead of on the force norm, so a genuine zero contact force (airborne) is not replaced by
   body weight.
3. If the function is confirmed unused, deprecate it with a `DeprecationWarning` pointing to
   `biomechanics.ground_reaction`.

## Tests to Add

- Engine-free fake with `compute_contact_forces() = 0`, known total mass, posture-dependent `compute_gravity_forces`:
  fallback `Fz` equals `m·g` at three postures.
- Fake with a contact model reporting exactly zero force: result is zero force with `estimated=False`.

## Acceptance Criteria

- [ ] Fallback `Fz` is posture-independent and equals `m_total · |g|` to 1e-12.
- [ ] A real zero contact force is not overwritten by the estimate.

## Size and Dependencies

S. Uses `get_gravity()` from UD-D-13 if landed. File belongs to another slice — coordinate with its auditor.

## Reproduction Scripts

- [`t07_grf_fallback.py.txt`](../evidence/UD-D/t07_grf_fallback.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
