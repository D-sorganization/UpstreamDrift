# UD-K-18: Remove the Potential-Energy Datum Dependence From the Energy Efficiency Figure

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-18`                                                                                           |
| Severity                 | Low                                                                                                 |
| Category                 | scientific-accuracy                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 3                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | None                                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/advanced_gui_methods.py` (lines 267-268)
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/ui/analysis_mixin.py` (lines 166-167)
- `src/shared/python/analysis/energy_metrics.py` (lines 63-72)
- `src/shared/python/optimization/_swing_models.py`

## Problem

`energy_efficiency` is kinetic energy at impact divided by the maximum of kinetic plus potential energy. Potential energy is defined only up to an additive constant (the choice of zero height), so the percentage changes with the height datum of the model, and it is silently set to 0 when the total is negative.

## Evidence

`energy_metrics.py:63-72`:

```python
        total_energy = kinetic_energy + potential_energy

        # Energy efficiency: ratio of kinetic energy at impact to max total energy
        # Note: self.club_head_speed is expected to be available from the main class
        club_head_speed = getattr(self, "club_head_speed", None)
        if club_head_speed is not None:
            impact_idx = np.argmax(club_head_speed)
            ke_at_impact = kinetic_energy[impact_idx]
            max_total = np.max(total_energy)
            efficiency = (ke_at_impact / max_total * 100) if max_total > 0 else 0.0
```

Reproduction (`../evidence/UD-K/small_checks.py.txt`; identical motion, only the potential-energy zero moved):

```
PE datum offset     0.0 J -> energy_efficiency = 95.2
PE datum offset   700.0 J -> energy_efficiency = 35.7
PE datum offset  -700.0 J -> energy_efficiency = 0.0
```

## Why It Is Wrong

A physical ratio must not change when the reference height changes. A 75 kg golfer whose centre of mass is 1 m above the chosen zero has about 735 J of potential energy, more than the kinetic energy of the whole swing, so the figure is dominated by where the model's origin sits. Different engines place the origin differently (ground plane, pelvis, world frame), so the same swing shows different "efficiency" in the MuJoCo and Pinocchio panels.

## Impact

The "Efficiency" value shown in the MuJoCo and Pinocchio analysis panels and any optimisation objective that reads `energy_efficiency`.

## Fix Specification

1. Define the metric with datum-free quantities: `efficiency = 100 * ke_at_impact / max(kinetic_energy)` (share of the peak kinetic energy that is present at impact), or `100 * ke_at_impact / (max(total_energy) - min(potential_energy))`. Choose the first; it needs no further input.
2. Rename the key to `kinetic_energy_at_impact_pct_of_peak` and keep `energy_efficiency` as an alias with the new value for one release, with a docstring note that it is not a thermodynamic efficiency.
3. Return `float("nan")`, not 0.0, when `club_head_speed` is unavailable or peak kinetic energy is 0, and make the two GUI call sites print "n/a" for NaN.
4. Update `optimization/_swing_models.py` documentation of `ENERGY_EFFICIENCY` to the new definition.

## Tests to Add

- `tests/unit/analysis/test_energy_metrics.py::test_efficiency_independent_of_pe_datum` — offsets of 0, +700 and −700 J give identical values within 1e-12.
- `::test_efficiency_nan_without_club_head_speed`.

## Acceptance Criteria

- [ ] `../evidence/UD-K/small_checks.py.txt` prints the same efficiency for all three datum offsets.
- [ ] Missing input yields NaN and "n/a" in the GUIs, not 0.

## Size and Dependencies

S (about 50 lines). Independent.

## Reproduction Scripts

- [`small_checks.py.txt`](../evidence/UD-K/small_checks.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
