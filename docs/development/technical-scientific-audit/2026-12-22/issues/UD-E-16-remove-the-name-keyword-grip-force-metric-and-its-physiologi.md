# UD-E-16: Remove the Name-Keyword "Grip Force" Metric and Its Physiological-Range Flag

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-E-16`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | scientific-accuracy                                                                                 |
| Auditor Confidence       | Confirmed-By-Reading                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models                                 |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-E-04`, `UD-E-11`                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | referenced in code as issues #11161 and #10286 (grip placeholder, per `opensim_force_torque.py:22`) |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/muscle_analysis.py` (lines 38-39)
- `src/engines/physics_engines/opensim/python/opensim_force_torque.py`

## Problem

`OpenSimGripModel.analyze_grip_forces` defines "total grip force" as the sum of the active fibre forces of
every muscle whose name contains `flexor`, `extensor`, `grip` or `hand`, and reports whether that sum lies in
a "physiological range" of 50–200 N. Summing flexor and extensor fibre forces is not a grip force by any
mechanical definition (antagonists add instead of cancelling; no moment arms, no contact). The sibling
method `compute_grip_constraint_forces` is a placeholder that returns `{}`.

## Evidence

`muscle_analysis.py:495-511`:

```
            if any(
                keyword in name.lower()
                for keyword in ["flexor", "extensor", "grip", "hand"]
            )
        ]

        total_grip_force = sum(
            muscle_forces.get(name, 0.0) for name in grip_muscle_names
        )
        ...
            "within_physiological_range": MIN_PHYSIOLOGICAL_GRIP_N
            <= total_grip_force
            <= MAX_PHYSIOLOGICAL_GRIP_N,  # Per hand
```

`muscle_analysis.py:468-469`: `# Placeholder implementation - full implementation needs SimTK API` / `logger.warning("Grip constraint force computation: Placeholder implementation")`.

`grep -rn analyze_grip_forces src tests` finds no caller, so no run was needed; `opensim_force_torque.py` already declares grip "unavailable, not zero".

## Why It Is Wrong

Grip force is the normal contact force between hand and handle; it follows from constraint or contact
reactions, not from a sum of muscle fibre tensions. The docstring presents the output as "Section J1
Validation: Grip force magnitude [N] within physiological range".

## Impact

No current consumer; the hazard is that a future report picks up `within_physiological_range` as validation.

## Fix Specification

1. Delete `analyze_grip_forces`, `MIN_PHYSIOLOGICAL_GRIP_N` and `MAX_PHYSIOLOGICAL_GRIP_N`.
2. Make `compute_grip_constraint_forces` raise `NotImplementedError("OpenSim grip constraint forces are not implemented (#11161, #10286)")` instead of returning `{}`.
3. If a muscle-effort summary is wanted, add a separately named function (`forearm_muscle_force_sum`) that
   returns only the sum and the muscle list, with a docstring stating it is not a grip force.

## Tests to Add

- `tests/unit/engines/opensim/test_grip_model_contract.py`: `compute_grip_constraint_forces` raises `NotImplementedError`; the module has no attribute `analyze_grip_forces`.

## Acceptance Criteria

- [ ] `grep -n "within_physiological_range" src/engines/physics_engines/opensim/python/muscle_analysis.py` returns nothing.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
